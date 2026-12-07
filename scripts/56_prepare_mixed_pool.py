"""Freeze a GSM8K/MATH 2:1 pool after the train-only rollout probe."""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import time

from _bootstrap import PROJECT_ROOT
from src.data.schema import question_key
from src.evaluation.storage import read_predictions
from src.rewards.math_verify_candidate import SymbolicWorker
from src.utils.artifacts import file_sha256, write_json


ROOT = PROJECT_ROOT / "data/processed/statreason-mixed-v1"
GSM = PROJECT_ROOT / "data/processed/statreason-v1/gsm8k"
PROBE = PROJECT_ROOT / "outputs/mixed_rollout_probe_v1"
CAL = PROJECT_ROOT / "outputs/math_verify_reference_v1/audit.json"
GSM_TRAIN = 3600
GSM_DEV = 64
MATH_TRAIN = {"Level 1": 300, "Level 2": 700, "Level 3": 800}
MATH_DEV_PER_SUBJECT_LEVEL = 2
MAX_PROMPT = 1024
MODEL_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stable_file(path, value, *, jsonl=False):
    if jsonl:
        data = ("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in value) + "\n").encode()
    else:
        data = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode()
    digest = hashlib.sha256(data).hexdigest()
    if path.exists():
        require(file_sha256(path) == digest, f"Frozen data differs: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + ".tmp")
        temp.write_bytes(data)
        temp.replace(path)
    return digest


def rank(r, namespace):
    return hashlib.sha256(f"mixed-pool-v1:{namespace}:{r['id']}".encode()).hexdigest()


def select_unique(rows, count, namespace, excluded_keys=None):
    seen = set(excluded_keys or ())
    out = []
    for r in sorted(rows, key=lambda x: rank(x, namespace)):
        key = question_key(r["question"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
        if len(out) == count:
            return out
    raise ValueError(f"Insufficient unique records for {namespace}: {len(out)}/{count}")


def check_inputs():
    audit = import_module("54_audit_math_verify")
    math, source = audit.load_candidates()
    calibration = read(CAL)
    d, r = read(PROBE / "design.json"), read(PROBE / "results.json")
    require(calibration["source_candidate_sha256"] == source["candidate_sha256"] and
            calibration["known_cases_passed"] == calibration["known_cases_total"] and
            calibration["status_counts"] == {"correct": len(calibration["selected_ids"])}, "Calibration gate failed")
    require(r["design_sha256"] == file_sha256(PROBE / "design.json") and
            r["predictions_sha256"] == file_sha256(PROBE / "predictions.jsonl") and
            len(r["rows"]) == len(d["questions"]) == 33 and r["gate"] == "review_probe_results" and
            all(s["verifier_errors"] == 0 for group in r["summaries"].values() for s in group.values()),
            "Rollout probe incomplete or changed")
    cfg = read(PROJECT_ROOT / "configs/gsm8k_reproduction.json")
    require(file_sha256(GSM / "rl.jsonl") == cfg["train_sha256"] and
            file_sha256(GSM / "validation.jsonl") == cfg["validation_sha256"], "Frozen GSM8K inputs changed")
    return math, source, calibration, d, cfg


def historical_dev_ids():
    paths = [PROJECT_ROOT / "outputs/gsm8k_reproduction/pilot/evaluation/Base/predictions.jsonl",
             PROJECT_ROOT / "outputs/grpo_zero_example_v1/probe/original/evaluation/Base/predictions.jsonl",
             PROJECT_ROOT / "outputs/gsm8k_reward_v2_mid_v1/v1/evaluation/Base/predictions.jsonl"]
    ids = set()
    for p in paths:
        require(p.is_file(), f"Missing historical development panel: {p}")
        ids.update(r["id"] for r in read_predictions(p))
    return ids


def make_record(r, domain, prompt_tokens):
    item = dict(id=r["id"], domain=domain, source=r["source"], question=r["question"], prompt_tokens=prompt_tokens)
    if domain == "gsm8k":
        for key in ("answer", "absolute_tolerance", "relative_tolerance", "allow_percentage", "answer_type", "original_solution"):
            item[key] = r[key]
    else:
        for key in ("gold_latex", "answer_kind", "subject", "level", "original_solution"):
            item[key] = r[key]
    return item


def plan():
    from transformers import AutoTokenizer
    from src.third_party.datawhale_dapo import QUESTION_SUFFIX
    from src.training.gsm8k_reproduction import snapshot
    math, source, calibration, d, cfg = check_inputs()
    model_cfg = cfg["profiles"]["pilot"]
    require(model_cfg["revision"] == MODEL_REVISION, "Unexpected pilot model")
    path = snapshot(model_cfg).resolve()
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    probe_ids = {r["id"] for r in d["questions"]}
    probe_keys = {question_key(r["question"]) for r in d["questions"]}
    blocked_math = set(calibration["selected_ids"]) | probe_ids
    old_dev = historical_dev_ids()
    gsm_train = read_predictions(GSM / "rl.jsonl")
    gsm_dev = read_predictions(GSM / "validation.jsonl")
    require(len(gsm_train) == 4000 and len(gsm_dev) == 500, "Unexpected GSM8K split sizes")
    filtered = Counter()

    def tokenize_rows(rows, domain):
        result = []
        for r in rows:
            text = tok.apply_chat_template([{"role": "user", "content": r["question"].strip() + QUESTION_SUFFIX}],
                                          tokenize=False, add_generation_prompt=True, enable_thinking=False)
            n = len(tok.encode(text, add_special_tokens=False))
            if n > MAX_PROMPT:
                filtered[domain + "_long_prompt"] += 1
                continue
            result.append(make_record(r, domain, n))
        return result

    gt = tokenize_rows([r for r in gsm_train if r["id"] not in probe_ids and question_key(r["question"]) not in probe_keys], "gsm8k")
    gv = tokenize_rows([r for r in gsm_dev if r["id"] not in old_dev and question_key(r["question"]) not in probe_keys], "gsm8k")
    gsmt = select_unique(gt, GSM_TRAIN, "gsm-train")
    gsmv = select_unique(gv, GSM_DEV, "gsm-dev", {question_key(r["question"]) for r in gsmt})
    selected_keys = {question_key(r["question"]) for r in gsmt + gsmv}
    eligible = [r for r in math if r["level"] in MATH_TRAIN and r["gold_status"] == "unique_box" and
                not r["duplicate_of"] and not r["gsm8k_overlap"] and r["id"] not in blocked_math and
                question_key(r["question"]) not in probe_keys | selected_keys and
                0 < len(r["gold_latex"] or "") <= 2048]
    candidates = tokenize_rows(eligible, "math")
    design = dict(scope="development pool from official train only; no GPU or official test",
                  policy="GSM8K:MATH 2:1; prefer level 2-3; quota is a starting point, not an optimum",
                  source_hashes={"gsm_train": cfg["train_sha256"], "gsm_validation": cfg["validation_sha256"],
                                 "math": source["candidate_sha256"], "calibration": file_sha256(CAL),
                                 "probe": file_sha256(PROBE / "results.json")},
                  code_sha256={f: file_sha256(PROJECT_ROOT / f) for f in (
                      "scripts/56_prepare_mixed_pool.py", "src/rewards/math_verify_candidate.py")},
                  tokenizer_sha256={f: file_sha256(path / f) for f in ("tokenizer.json", "tokenizer_config.json")},
                  model=model_cfg["model"], revision=MODEL_REVISION, max_prompt_tokens=MAX_PROMPT,
                  intended_rollout=dict(group_size=4, max_new_tokens=1024, questions_per_rollout_candidate=6,
                                        mix_per_rollout="4 GSM8K + 2 MATH (to validate on GPU)"),
                  reward_candidate=dict(gsm8k_training="V1", gsm8k_evaluation="V1 and V2", math="symbolic_terminal_box"),
                  gsm_train=gsmt, gsm_validation=gsmv, math_candidates=candidates,
                  excluded_probe_ids=sorted(probe_ids), excluded_calibration_math=len(calibration["selected_ids"]),
                  excluded_previous_gsm_dev=sorted(old_dev), rejected_prompt_lengths=dict(filtered))
    stable_file(ROOT / "design.json", design)
    print(json.dumps(dict(gsm_train=len(gsmt), gsm_validation=len(gsmv), math_candidates=len(candidates),
                          math_candidate_levels=dict(Counter(r["level"] for r in candidates)),
                          excluded_long=dict(filtered), intended_math_train=MATH_TRAIN,
                          intended_math_validation=42), indent=2), flush=True)


def choose_math(candidates, check):
    """Split first by deterministic priorities, then retain only verified golds."""
    by_level, by_subject_level = defaultdict(list), defaultdict(list)
    for row in candidates:
        by_level[row["level"]].append(row)
        by_subject_level[row["subject"], row["level"]].append(row)
    attempted, dev, train, rejected = set(), [], [], []

    def fill(rows, count, name):
        selected = []
        for r in sorted(rows, key=lambda r: rank(r, name)):
            key = question_key(r["question"])
            if key in attempted:
                continue
            attempted.add(key)
            verdict = check(r)
            if verdict.correct:
                selected.append(r)
            else:
                rejected.append(dict(id=r["id"], subject=r["subject"], level=r["level"], status=verdict.status))
            if len(selected) == count:
                return selected
        raise ValueError(f"Insufficient verified golds in {name}: {len(selected)}/{count}")

    for subject, level in sorted(by_subject_level):
        dev.extend(fill(by_subject_level[subject, level], MATH_DEV_PER_SUBJECT_LEVEL, f"math-dev-{subject}-{level}"))
    require(len(dev) == 42, "Unexpected MATH validation strata")
    for level, quota in MATH_TRAIN.items():
        train.extend(fill(by_level[level], quota, f"math-train-{level}"))
        print(f"{level}: {quota} verified train golds", flush=True)
    return train, dev, rejected


def audit():
    checker_script = import_module("54_audit_math_verify")
    packages = checker_script.require_environment()
    require(packages == read(CAL)["packages"], "Symbolic verifier environment changed")
    design = read(ROOT / "design.json")
    require(all(file_sha256(PROJECT_ROOT / f) == h for f, h in design["code_sha256"].items()), "Pool source changed")
    if (ROOT / "manifest.json").is_file():
        m = read(ROOT / "manifest.json")
        require(m["design_sha256"] == file_sha256(ROOT / "design.json") and
                file_sha256(ROOT / "rl.jsonl") == m["train_sha256"] and
                file_sha256(ROOT / "validation.jsonl") == m["validation_sha256"], "Existing pool identity changed")
        print(json.dumps(m["summary"], ensure_ascii=False, indent=2)); return
    start = time.perf_counter()
    with SymbolicWorker(timeout=5.0) as worker:
        mt, mv, rejects = choose_math(design["math_candidates"], lambda r: worker.check(r["gold_latex"], r"\boxed{" + r["gold_latex"] + "}"))
    train = [dict(r, split="rl") for r in design["gsm_train"] + mt]
    dev = [dict(r, split="validation") for r in design["gsm_validation"] + mv]
    train_keys = {question_key(r["question"]) for r in train}
    dev_keys = {question_key(r["question"]) for r in dev}
    require(len(train_keys) == len(train) and len(dev_keys) == len(dev) and not train_keys & dev_keys, "Pool leakage")
    require(len(train) == 5400 and len(dev) == 106, "Pool quotas differ")
    train = sorted(train, key=lambda r: rank(r, "frozen-train-order"))
    dev = sorted(dev, key=lambda r: rank(r, "frozen-dev-order"))
    summary = dict(train=len(train), validation=len(dev), train_domains=dict(Counter(r["domain"] for r in train)),
                   validation_domains=dict(Counter(r["domain"] for r in dev)), math_train_levels=dict(Counter(r["level"] for r in mt)),
                   math_train_subjects=dict(Counter(r["subject"] for r in mt)), math_train_answer_kinds=dict(Counter(r["answer_kind"] for r in mt)),
                   verified_math_golds=len(mt)+len(mv), rejected_gold_count=len(rejects),
                   max_prompt_tokens=max(r["prompt_tokens"] for r in train+dev), official_test_read=False)
    m = dict(design_sha256=file_sha256(ROOT / "design.json"), packages=packages, summary=summary,
             train_sha256=stable_file(ROOT / "rl.jsonl", train, jsonl=True),
             validation_sha256=stable_file(ROOT / "validation.jsonl", dev, jsonl=True), rejected_golds=rejects,
             gate="data_ready_for_training_engine_smoke_only", audit_seconds=time.perf_counter()-start)
    write_json(ROOT / "manifest.json", m)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "audit", "prepare"))
    action = parser.parse_args().action
    if action == "audit":
        audit()
    elif action == "plan":
        plan()
    else:
        from filelock import FileLock
        ROOT.mkdir(parents=True, exist_ok=True)
        with FileLock(str(ROOT / ".prepare.lock"), timeout=0):
            plan()
            py = PROJECT_ROOT / "outputs/math_verify_env/Scripts/python.exe"
            subprocess.run([str(py), str(Path(__file__).resolve()), "audit"], check=True)


if __name__ == "__main__":
    main()
