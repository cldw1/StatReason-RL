"""Experimental symbolic checker; keep it separate from frozen V1/V2 rewards.

Only an explicit, complete final box is parsed. The symbolic library runs
in a dedicated CPU worker with a wall-clock limit supplied by the parent.
This avoids the Windows spawn issue in Math-Verify 0.9.0's internal timeout.
"""
from dataclasses import asdict, dataclass
import multiprocessing as mp
import re
import unicodedata

from src.data.reference_competition_math import BOX, _escaped
from src.evaluation.answer_diagnostics_v2 import ALLOWED_ENDINGS
from src.rewards.numeric import MAX_COMPLETION_CHARS


MAX_EXPRESSION_CHARS = 2048


@dataclass(frozen=True)
class SymbolicVerdict:
    status: str
    correct: bool = False
    gold_parsed: bool = False
    prediction_parsed: bool = False
    detail: str | None = None


def final_box(completion, *, truncated=False):
    """Return one terminal mathematical expression; never search for other numbers."""
    if truncated or not isinstance(completion, str) or len(completion) > MAX_COMPLETION_CHARS:
        return None
    if any(unicodedata.category(c) in ("Cc", "Cf") and c not in "\n\r\t" for c in completion):
        return None
    if re.search(r"FINAL_ANSWER|</?think>|<\|(?:im_start|im_end)\|>", completion, re.I):
        return None
    boxes = list(BOX.finditer(completion))
    if len(boxes) != 1 or boxes[0].group() != r"\boxed":
        return None
    match = re.match(r"\s*\{", completion[boxes[0].end():])
    if not match:
        return None
    start = boxes[0].end() + match.end()
    depth, end = 1, start
    while end < len(completion) and depth:
        if not _escaped(completion, end):
            depth += int(completion[end] == "{") - int(completion[end] == "}")
        end += 1
    if depth or completion[end:].strip() not in ALLOWED_ENDINGS:
        return None
    raw = completion[start:end - 1].strip()
    return raw if 0 < len(raw) <= MAX_EXPRESSION_CHARS else None


def _worker(conn):
    try:
        from math_verify import LatexExtractionConfig, parse, verify
        config = [LatexExtractionConfig(boxed_match_priority=0)]
    except Exception as exc:
        conn.send({"ready": False, "detail": type(exc).__name__})
        return
    conn.send({"ready": True})

    def parsed(raw):
        result = parse(r"\boxed{" + raw + "}", extraction_config=config,
                       fallback_mode="no_fallback", extraction_mode="first_match",
                       parsing_timeout=None, raise_on_error=True)
        # Do not accept fallback strings or more than one parsed candidate.
        return result if len(result) == 1 and not isinstance(result[0], str) else None

    while True:
        try:
            task = conn.recv()
        except EOFError:
            return
        if task is None:
            return
        gold, candidate = task
        stage = "gold"
        gp, cp = False, False
        try:
            expected = parsed(gold)
            if not expected:
                result = SymbolicVerdict("gold_unparsed")
            else:
                gp = True
                stage = "prediction"
                actual = expected if candidate == gold else parsed(candidate)
                cp = actual is not None
                if not actual:
                    result = SymbolicVerdict("prediction_unparsed", gold_parsed=True)
                else:
                    stage = "comparison"
                    matched = bool(verify(expected, actual, strict=True, timeout_seconds=None, raise_on_error=True))
                    result = SymbolicVerdict("correct" if matched else "wrong", matched, True, True)
        except Exception as exc:
            result = SymbolicVerdict(f"{stage}_error", gold_parsed=gp, prediction_parsed=cp,
                                     detail=type(exc).__name__)
        conn.send(asdict(result))


class SymbolicWorker:
    """Persistent worker; terminate only this owned process on timeout."""
    def __init__(self, timeout=5.0):
        if timeout <= 0:
            raise ValueError("A positive external timeout is required")
        self.timeout = float(timeout)
        self.conn = self.proc = None

    def _start(self):
        ctx = mp.get_context("spawn")
        self.conn, child = ctx.Pipe()
        self.proc = ctx.Process(target=_worker, args=(child,), daemon=True)
        self.proc.start()
        child.close()
        try:
            ready = self.conn.recv() if self.conn.poll(30) else {"ready": False, "detail": "startup_timeout"}
        except (EOFError, OSError):
            ready = {"ready": False, "detail": "worker_start_failed"}
        if not ready["ready"]:
            self.close()
            raise RuntimeError(f"Math-Verify worker unavailable: {ready.get('detail')}")

    def close(self):
        if self.conn is not None:
            try:
                self.conn.send(None)
            except (BrokenPipeError, EOFError, OSError):
                pass
            self.conn.close()
        if self.proc is not None:
            self.proc.join(0.5)
            if self.proc.is_alive():
                self.proc.terminate()
                self.proc.join(2)
            if self.proc.is_alive():
                self.proc.kill()
                self.proc.join(2)
        self.conn = self.proc = None

    def check(self, gold, completion, *, truncated=False):
        candidate = final_box(completion, truncated=truncated)
        if candidate is None:
            return SymbolicVerdict("format_rejected")
        if not isinstance(gold, str) or not 0 < len(gold) <= MAX_EXPRESSION_CHARS or BOX.search(gold):
            return SymbolicVerdict("gold_ineligible")
        if self.proc is None:
            self._start()
        try:
            self.conn.send((gold, candidate))
            if not self.conn.poll(self.timeout):
                self.close()
                return SymbolicVerdict("timeout")
            return SymbolicVerdict(**self.conn.recv())
        except (EOFError, OSError):
            self.close()
            return SymbolicVerdict("worker_error")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
