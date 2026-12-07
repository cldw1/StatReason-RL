"""Audit the official MATH train split without treating gold LaTeX as a scalar.

This is a new source-audit schema. It never changes the historical GSM8K
schema or makes every extracted box a training-ready answer.
"""
from collections import Counter, defaultdict
from pathlib import Path
import re

from src.data.schema import question_key
from src.evaluation.answer_diagnostics import _latex_scalar
from src.rewards.numeric import NumericParseError, parse_numeric
from src.utils.artifacts import file_sha256


REPOSITORY = "EleutherAI/hendrycks_math"
REVISION = "21a5633873b6a120296cce3e2df9d5550074f4a3"
TRAIN_COUNTS = {
    "algebra": 1744,
    "counting_and_probability": 771,
    "geometry": 870,
    "intermediate_algebra": 1295,
    "number_theory": 869,
    "prealgebra": 1205,
    "precalculus": 746,
}
BOX = re.compile(r"\\(?:boxed|fbox)\b")


def train_filename(subject):
    if subject not in TRAIN_COUNTS:
        raise ValueError(f"Unknown MATH subject: {subject}")
    return f"{subject}/train-00000-of-00001.parquet"


def _escaped(text, index):
    previous = index - 1
    while previous >= 0 and text[previous] == "\\":
        previous -= 1
    return (index - previous - 1) % 2 == 1


def inspect_gold(solution):
    """Extract the last explicit box for audit, retaining ambiguity flags.

    Don't fall back to an earlier box when the final marker is incomplete.
    Non-scalar and unresolved forms require a separately validated verifier.
    """
    markers = list(BOX.finditer(solution))
    result = dict(box_count=len(markers), gold_latex=None, gold_status="missing_box",
                  answer_kind="unresolved", numeric_value=None)
    if not markers:
        return result
    match = re.match(r"\s*\{", solution[markers[-1].end():])
    if not match:
        return {**result, "gold_status": "incomplete_box"}
    start = markers[-1].end() + match.end()
    depth, end = 1, start
    while end < len(solution) and depth:
        if not _escaped(solution, end):
            depth += int(solution[end] == "{") - int(solution[end] == "}")
        end += 1
    if depth or not solution[start:end - 1].strip():
        return {**result, "gold_status": "incomplete_box"}
    raw = solution[start:end - 1].strip()
    result.update(gold_latex=raw, gold_status="unique_box" if len(markers) == 1 else "multiple_boxes",
                  answer_kind="requires_math_verifier")
    try:
        value = parse_numeric(_latex_scalar(raw), allow_percentage=False)
    except NumericParseError:
        return result
    result.update(answer_kind="scalar_parseable", numeric_value=str(value))
    return result


def audit_rows(subject, rows, gsm_keys, seen):
    """Keep all official rows, including duplicates and ambiguous golds."""
    result = []
    for index, row in enumerate(rows):
        for field in ("problem", "solution", "level", "type"):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f"Invalid field {field}: {subject}/{index}")
        rid = f"math-train-{subject}-{index:04d}"
        key = question_key(row["problem"])
        previous = seen.get(key)
        record = dict(id=rid, source=REPOSITORY, source_revision=REVISION, source_split="train",
                      source_row=index, subject=subject, level=row["level"], original_type=row["type"],
                      question=row["problem"].strip(), original_solution=row["solution"],
                      duplicate_of=previous, gsm8k_overlap=key in gsm_keys,
                      purpose="source_audit_only", **inspect_gold(row["solution"]))
        seen.setdefault(key, rid)
        result.append(record)
    return result


def summarize(records):
    by_subject = defaultdict(Counter)
    for r in records:
        by_subject[r["subject"]][r["level"]] += 1
    return dict(rows=len(records), by_subject=dict(Counter(r["subject"] for r in records)),
                by_level=dict(Counter(r["level"] for r in records)),
                by_subject_level={k: dict(v) for k, v in by_subject.items()},
                gold_status=dict(Counter(r["gold_status"] for r in records)),
                answer_kind=dict(Counter(r["answer_kind"] for r in records)),
                duplicate_questions=sum(r["duplicate_of"] is not None for r in records),
                gsm8k_overlap=sum(r["gsm8k_overlap"] for r in records))


def acquire_training_subject(subject, cache_dir, *, local_root=None):
    """Only request one explicitly pinned official train parquet per subject."""
    filename = train_filename(subject)
    if local_root is not None:
        path = Path(local_root) / filename
        if not path.is_file():
            raise FileNotFoundError(path)
        provenance = "user_supplied_train_file"
    else:
        from huggingface_hub import hf_hub_download
        path = Path(hf_hub_download(REPOSITORY, filename, repo_type="dataset", revision=REVISION,
                                    cache_dir=cache_dir, token=False, etag_timeout=15))
        provenance = "huggingface_commit_pinned"
    import pyarrow.parquet as pq
    rows = pq.read_table(path, columns=["problem", "level", "type", "solution"]).to_pylist()
    if len(rows) != TRAIN_COUNTS[subject]:
        raise ValueError(f"Unexpected official train count {subject}: {len(rows)}")
    return rows, dict(filename=filename, rows=len(rows), sha256=file_sha256(path), provenance=provenance)
