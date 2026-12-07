"""Frozen Base probe: paired length limits and group-size replay, no training."""
import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import PROJECT_ROOT
from src.data.schema import question_key
from src.rewards.math_verify_candidate import SymbolicWorker
from src.rewards.reference_math_v2 import assess_boxed_completion_v2
from src.evaluation.storage import append_prediction, read_predictions
from src.utils.artifacts import file_sha256, write_json


ROOT = PROJECT_ROOT / "outputs/mixed_rollout_probe_v1"
CALIBRATION = PROJECT_ROOT / "outputs/math_verify_reference_v1/audit.json"
GSM = PROJECT_ROOT / "data/processed/statreason-v1/gsm8k/rl.jsonl"
LIMITS = (512, 1024)
DRAWS = 8
BATCH = 4
GSM_COUNT = 12
SEED = 42
MODEL_SHA = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"


def stable(path, value):
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode()
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        if file_sha256(path) != digest:
            raise ValueError(f"Frozen probe identity changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_bytes(payload)
        temp.replace(path)
    return digest


def select_questions(gsm, math, excluded):
    """Select one MATH question per subject/level, alternating answer types."""
    key = lambda r: hashlib.sha256(("mixed-probe-v1:" + r["id"]).encode()).hexdigest()
    seen = set()
    selected = []
    for r in sorted(gsm, key=key):
        q = question_key(r["question"])
        if q not in seen:
            selected.append(dict(r, probe_source="gsm8k", probe_level="GSM8K"))
            seen.add(q)
        if len(selected) == GSM_COUNT:
            break
    if len(selected) != GSM_COUNT:
        raise ValueError("Not enough GSM8K train questions")
    subjects = sorted({r["subject"] for r in math})
    for i, subject in enumerate(subjects):
        for j in range(1, 4):
            kind = "scalar_parseable" if (i+j) % 2 == 0 else "requires_math_verifier"
            rows = sorted((r for r in math if r["subject"] == subject and r["level"] == f"Level {j}"
                           and r["gold_status"] == "unique_box"
                           and not r["duplicate_of"] and not r["gsm8k_overlap"] and r["id"] not in excluded),
                          key=lambda r: (r["answer_kind"] != kind, key(r)))
            row = next((r for r in rows if question_key(r["question"]) not in seen), None)
            if row is None:
                raise ValueError(f"Empty MATH stratum: {subject}/{j}/{kind}")
            selected.append(dict(row, probe_source="math", probe_level=row["level"]))
            seen.add(question_key(row["question"]))
    return selected


def prepare():
    audit = import_module("54_audit_math_verify")
    math, manifest = audit.load_candidates()
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if (calibration["source_candidate_sha256"] != manifest["candidate_sha256"] or
            calibration["known_cases_passed"] != len(audit.CASES) or
            calibration["status_counts"] != {"correct": len(audit.sample_records(math))}):
        raise ValueError("Symbolic calibration is incomplete")
    if any(file_sha256(PROJECT_ROOT / f) != h for f, h in calibration["code_sha256"].items()):
        raise ValueError("Symbolic calibration code changed")
    cfg = json.loads((PROJECT_ROOT / "configs/gsm8k_reproduction.json").read_text(encoding="utf-8"))
    if file_sha256(GSM) != cfg["train_sha256"]:
        raise ValueError("GSM8K frozen training data changed")
    gsm = read_predictions(GSM)
    if len(gsm) != 4000 or any(r["split"] != "rl" for r in gsm):
        raise ValueError("Unexpected GSM8K RL split")
    selected = select_questions(gsm, math, set(calibration["selected_ids"]))
    if len(selected) != 33:
        raise ValueError("Expected 12 GSM8K and 21 MATH questions")
    identity = dict(model=cfg["profiles"]["pilot"]["model"], revision=cfg["profiles"]["pilot"]["revision"],
                    model_sha256=MODEL_SHA, seed=SEED, draws=DRAWS, batch=BATCH, limits=LIMITS,
                    temperature=cfg["temperature"], calibration_sha256=file_sha256(CALIBRATION),
                    math_source_sha256=manifest["candidate_sha256"], gsm_source_sha256=cfg["train_sha256"],
                    questions=selected, source_hashes={f: file_sha256(PROJECT_ROOT / f) for f in (
                        "scripts/55_probe_mixed_rollouts.py", "src/rewards/math_verify_candidate.py",
                        "src/rewards/reference_math_v2.py", "src/training/gsm8k_reproduction.py")})
    stable(ROOT / "design.json", identity)
    return identity


def preflight(design):
    audit = import_module("54_audit_math_verify")
    packages = audit.require_environment()
    calibration = json.loads(CALIBRATION.read_text(encoding="utf-8"))
    if packages != calibration["packages"]:
        raise ValueError("Verifier environment changed after calibration")
    golds = {}
    with SymbolicWorker() as worker:
        for row in design["questions"]:
            if row["probe_source"] == "math":
                gold = row["gold_latex"]
                golds[row["id"]] = asdict(worker.check(gold, r"\boxed{" + gold + "}"))
    if any(not v["correct"] for v in golds.values()):
        raise ValueError(f"Probe golds failed calibration: {[k for k,v in golds.items() if not v['correct']]}")
    stable(ROOT / "preflight.json", dict(design_sha256=file_sha256(ROOT / "design.json"),
                                       packages=packages, golds=golds))
    print(f"Preflight: {len(golds)} MATH golds parsed", flush=True)


def prefix_view(token_ids, limit, eos, decode):
    ids = token_ids[:limit]
    if eos in ids:
        ids = ids[:ids.index(eos)+1]
    return dict(tokens=len(ids), truncated=eos not in ids, completion=decode(ids))


def generate(design):
    import torch
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base, prompt, snapshot
    from importlib.metadata import version
    model_path = snapshot(design).resolve()
    if file_sha256(model_path / "model.safetensors") != MODEL_SHA:
        raise ValueError("Unexpected base weights")
    stable(ROOT / "generation_identity.json", dict(design_sha256=file_sha256(ROOT / "design.json"),
           packages={k: version(k) for k in ("torch", "transformers", "trl", "peft")},
           model_files={f: file_sha256(model_path / f) for f in ("config.json", "tokenizer.json", "tokenizer_config.json")}))
    path = ROOT / "predictions.jsonl"
    done = read_predictions(path, repair_partial_last_line=True)
    questions = design["questions"]
    if [r["id"] for r in done] != [r["id"] for r in questions[:len(done)]] or any(len(r["samples"]) != DRAWS for r in done):
        raise ValueError("Saved probe question order or draw count changed")
    if len(done) == len(questions):
        return
    model, tok = load_base(model_path)
    model.eval()
    eos = tok.eos_token_id
    torch.cuda.reset_peak_memory_stats()
    # Preflight all prompt lengths before generation. Keep the original prompt.
    inputs = [tok.encode(prompt(tok, r, 1024), add_special_tokens=False) for r in questions]
    with torch.inference_mode():
        for row, tokens in zip(questions[len(done):], inputs[len(done):], strict=True):
            start = time.perf_counter()
            samples = []
            for first in range(0, DRAWS, BATCH):
                seed = int(hashlib.sha256(f"{SEED}:{row['id']}:{first}".encode()).hexdigest()[:8], 16)
                set_seed(seed)
                ids = torch.tensor([tokens], device="cuda").repeat(BATCH, 1)
                generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                    temperature=design["temperature"], top_k=0, top_p=1., min_p=0., repetition_penalty=1.,
                    max_new_tokens=max(LIMITS), eos_token_id=eos, pad_token_id=tok.pad_token_id,
                    use_cache=True)[:, ids.shape[1]:]
                for sequence in generated.tolist():
                    if eos in sequence:
                        sequence = sequence[:sequence.index(eos)+1]
                    samples.append(dict(token_ids=sequence, eos_token_id=eos, batch_seed=seed,
                        views={str(L): prefix_view(sequence, L, eos, lambda x: tok.decode(x, skip_special_tokens=True))
                               for L in LIMITS}))
            append_prediction(path, dict(id=row["id"], samples=samples, seconds=time.perf_counter()-start,
                                         peak_allocated=torch.cuda.max_memory_allocated()))
            print(f"{row['id']}: 8 draws, {len(done)+1}/{len(questions)}", flush=True)
            done.append(row)


def summarize(rows, limit):
    grouped = []
    for r in rows:
        samples = [s[str(limit)] for s in r["samples"]]
        correct = [s["correct"] for s in samples]
        grouped.append((correct, samples))
    all_samples = [s for _, samples in grouped for s in samples]
    mixed = lambda c: any(c) and not all(c)
    counts = {name: dict(groups=len(groups), mixed=sum(mixed(c) for c in groups),
                         all_correct=sum(all(c) for c in groups), all_wrong=sum(not any(c) for c in groups))
              for name, groups in (("G4_first", [c[:4] for c, _ in grouped]),
                                  ("G4_two", [part for c, _ in grouped for part in (c[:4], c[4:])]),
                                  ("G8", [c for c, _ in grouped]))}
    first_tokens = sum(s["tokens"] for _, samples in grouped for s in samples[:4])
    full_tokens = sum(s["tokens"] for s in all_samples)
    for name, c in counts.items():
        c["generated_tokens"] = first_tokens if name == "G4_first" else full_tokens
        c["tokens_per_mixed_group"] = c["generated_tokens"]/c["mixed"] if c["mixed"] else None
    return dict(questions=len(rows), answers=len(all_samples), correct=sum(s["correct"] for s in all_samples),
                pass_at_1=sum(s["correct"] for s in all_samples)/len(all_samples),
                pass_at_8=sum(any(c) for c, _ in grouped)/len(grouped),
                truncated=sum(s["truncated"] for s in all_samples),
                format_rejected=sum(s["status"] == "format_rejected" for s in all_samples),
                verifier_errors=sum(s["status"] in ("timeout", "worker_error", "gold_ineligible", "gold_unparsed") or
                                    s["status"].endswith("_error") for s in all_samples),
                tokens=sum(s["tokens"] for s in all_samples), group_sizes=counts,
                statuses=dict(Counter(s["status"] for s in all_samples)))


def score(design):
    preflight(design)
    path = ROOT / "predictions.jsonl"
    rows = read_predictions(path)
    if [r["id"] for r in rows] != [r["id"] for r in design["questions"]]:
        raise ValueError("Incomplete GPU probe")
    scored = []
    with SymbolicWorker() as worker:
        for row, record in zip(rows, design["questions"], strict=True):
            if len(row["samples"]) != DRAWS:
                raise ValueError("Incomplete draws")
            converted = []
            for sample in row["samples"]:
                item = {}
                for L in LIMITS:
                    v = sample["views"][str(L)]
                    ids = sample["token_ids"][:L]
                    if v["tokens"] != len(ids) or v["truncated"] != (sample["eos_token_id"] not in ids):
                        raise ValueError("Saved length boundary differs")
                    if record["probe_source"] == "gsm8k":
                        assessment = assess_boxed_completion_v2(v["completion"], record, truncated=v["truncated"])
                        item[str(L)] = dict(**v, correct=assessment.relaxed.strict_correct,
                            v1_correct=assessment.original.strict_correct, status=assessment.relaxed.reason)
                    else:
                        result = worker.check(record["gold_latex"], v["completion"], truncated=v["truncated"])
                        item[str(L)] = dict(**v, **asdict(result))
                converted.append(item)
            scored.append(dict(id=row["id"], source=record["probe_source"], level=record["probe_level"], samples=converted))
    strata = defaultdict(list)
    for row in scored:
        strata[row["source"]].append(row)
        if row["source"] == "math":
            strata["math_" + row["level"]].append(row)
    summaries = {k: {str(L): summarize(v, L) for L in LIMITS} for k, v in strata.items()}
    result = dict(scope="train-only paired prefix probe; no optimizer updates; G replay not actual G8 training",
                  gate="review_verifier_errors" if any(s["verifier_errors"] for v in summaries.values() for s in v.values()) else "review_probe_results",
                  design_sha256=file_sha256(ROOT / "design.json"), predictions_sha256=file_sha256(path),
                  summaries=summaries, total_seconds=sum(r["seconds"] for r in rows),
                  peak_allocated_bytes=max(r["peak_allocated"] for r in rows), rows=scored)
    write_json(ROOT / "results.json", result)
    print(json.dumps(summaries, indent=2), flush=True)


def main():
    os.chdir(PROJECT_ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "run", "preflight", "score"))
    args = p.parse_args()
    design = prepare()
    if args.action == "plan":
        print(json.dumps(dict(questions=len(design["questions"]), by_source=dict(Counter(r["probe_source"] for r in design["questions"])),
                              by_level=dict(Counter(r["probe_level"] for r in design["questions"])), draws=DRAWS,
                              generated_answers=len(design["questions"])*DRAWS, limits=LIMITS, gpu_training=False), indent=2))
    elif args.action == "preflight":
        preflight(design)
    elif args.action == "score":
        score(design)
    else:
        from filelock import FileLock
        python = PROJECT_ROOT / "outputs/math_verify_env/Scripts/python.exe"
        if not python.is_file():
            raise FileNotFoundError(python)
        with FileLock(str(ROOT / ".run.lock"), timeout=0):
            subprocess.run([str(python), str(Path(__file__).resolve()), "preflight"], check=True)
            generate(design)
            subprocess.run([str(python), str(Path(__file__).resolve()), "score"], check=True)


if __name__ == "__main__":
    main()
