"""Audit MATH before mixing it with GSM8K. No model loading or GPU training."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from _bootstrap import PROJECT_ROOT
from filelock import FileLock

from src.data.reference_competition_math import (REPOSITORY, REVISION, TRAIN_COUNTS,
                                                  acquire_training_subject, audit_rows, summarize, train_filename)
from src.data.schema import question_key
from src.utils.artifacts import file_sha256


DEST = PROJECT_ROOT / "data/processed/statreason-reference-math-v1"
GSM = PROJECT_ROOT / "data/processed/statreason-v1/gsm8k"


def stable_file(path, payload):
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        if file_sha256(path) != digest:
            raise ValueError(f"Existing audit input/output differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(path)
    return digest


def gsm_reference():
    cfg = json.loads((PROJECT_ROOT / "configs/gsm8k_reproduction.json").read_text(encoding="utf-8"))
    keys, manifests = set(), {}
    for split, hash_key in (("rl", "train_sha256"), ("validation", "validation_sha256")):
        path = GSM / (split + ".jsonl")
        digest = file_sha256(path)
        if cfg[hash_key] != digest:
            raise ValueError(f"Historical GSM8K split changed: {path}")
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if any(r["source"] != "openai/gsm8k" or r["split"] != split for r in rows):
            raise ValueError(f"Unexpected split/source: {path}")
        keys.update(question_key(r["question"]) for r in rows)
        manifests[split] = dict(rows=len(rows), sha256=digest)
    return keys, manifests


def prepare(local_root):
    gsm_keys, gsm = gsm_reference()
    records, sources, seen = [], {}, {}
    for subject in TRAIN_COUNTS:
        rows, provenance = acquire_training_subject(subject, PROJECT_ROOT / "data/raw/huggingface", local_root=local_root)
        records.extend(audit_rows(subject, rows, gsm_keys, seen))
        sources[subject] = provenance
        print(f"{subject}: {len(rows)} official train rows inspected", flush=True)
    if len(records) != 7500:
        raise ValueError("Expected 7500 MATH train rows")
    candidate_sha = stable_file(DEST / "candidates.jsonl", ("\n".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) for r in records) + "\n").encode())
    result = dict(repository=REPOSITORY, revision=REVISION, license_declared="MIT",
                  source_split="train", official_test_read=False, purpose="source_audit_only_not_training_ready",
                  gsm8k=gsm, sources=sources, candidate_sha256=candidate_sha, summary=summarize(records),
                  verifier_gate="not_run: validate numeric and symbolic answer verification before RL",
                  source_sha256={f: file_sha256(PROJECT_ROOT / f) for f in (
                      "src/data/reference_competition_math.py", "scripts/53_prepare_reference_math.py")})
    stable_file(DEST / "manifest.json", json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2).encode())
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(DEST / "manifest.json")


def main():
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare"))
    parser.add_argument("--local-root", type=Path, help="Optional root containing seven train-only parquet files")
    args = parser.parse_args()
    _, gsm = gsm_reference()
    if args.action == "plan":
        print(json.dumps(dict(repository=REPOSITORY, revision=REVISION, expected_train_rows=sum(TRAIN_COUNTS.values()),
                              paths=[train_filename(s) for s in TRAIN_COUNTS], gsm8k=gsm,
                              output=str(DEST), test_download=False, gpu=False), indent=2))
        return
    DEST.mkdir(parents=True, exist_ok=True)
    with FileLock(str(DEST / ".prepare.lock"), timeout=0):
        prepare(args.local_root)


if __name__ == "__main__":
    main()
