"""Evaluate frozen Base/GRPO/V2 on the untouched half of the mixed validation pool."""
import argparse
from collections import Counter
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
from src.evaluation.storage import append_prediction, read_predictions
from src.rewards.mixed_math_bridge import MathBridge
from src.utils.artifacts import file_sha256, write_json

mid = import_module("58_train_mixed_mid")
v2 = import_module("60_train_mixed_reward_v2")
pool = import_module("56_prepare_mixed_pool")
ROOT = PROJECT_ROOT / "outputs/mixed_holdout_v1"
POLICIES = ("Base", "GRPO", "GRPO_V2")
require = mid.require


def reserve_panel(validation, development, forbidden):
    """Complement the original panel without consulting any model scores."""
    previous = {question_key(r["question"]) for r in development}
    keys = {question_key(r["question"]) for r in validation}
    require(len(keys) == len(validation) == 106 and len(previous) == 53 and previous <= keys, "Invalid original split")
    rows = [r for r in validation if question_key(r["question"]) not in previous]
    require(len({r["id"] for r in rows}) == len(rows) == 53 and not {question_key(r["question"]) for r in rows} & forbidden, "Reserve overlaps training or probes")
    require(Counter(r["domain"] for r in rows) == {"gsm8k": 32, "math": 21}, "Reserve domain counts differ")
    strata = Counter((r["subject"], r["level"]) for r in rows if r["domain"] == "math")
    require(len(strata) == 21 and set(strata.values()) == {1} and {level for _, level in strata} == {"Level 1", "Level 2", "Level 3"}, "Reserve MATH strata differ")
    return sorted(rows, key=lambda r: hashlib.sha256(f"mixed-holdout-v1:{r['id']}".encode()).hexdigest())


def prepare():
    previous = v2.prepare()
    status = mid.read(v2.ROOT / "status.json")
    prior_results = mid.read(v2.ROOT / "results.json")
    require(status == prior_results["training"] and status["steps"] == 50 and status["gate"] == "comparison_ready", "V2 run incomplete")
    require(all(status[k] == val for k, val in v2.audit(previous).items()), "V2 trace differs")
    training = read_predictions(mid.POOL / "rl.jsonl")
    validation = read_predictions(mid.POOL / "validation.jsonl")
    smoke = mid.read(mid.SMOKE / "design.json")["questions"]
    probe = mid.read(pool.PROBE / "design.json")["questions"]
    forbidden = {question_key(r["question"]) for r in training + smoke + probe}
    require(len(training) == 5400, "Training pool size differs")
    panel = reserve_panel(validation, previous["development"], forbidden)
    policy_info = {"Base": dict(adapter=None, sha256=None)}
    for label, root in (("GRPO", mid.ROOT), ("GRPO_V2", v2.ROOT)):
        s = mid.read(root / "status.json")
        adapter = root / "adapter"
        require(s["steps"] == 50 and s["initial_adapter_digest"] == status["initial_adapter_digest"] and s["changed_tensors"] > 0 and file_sha256(adapter / "adapter_model.safetensors") == s["adapter_sha256"], f"{label} adapter invalid")
        policy_info[label] = dict(adapter=str(adapter.relative_to(PROJECT_ROOT)), sha256=s["adapter_sha256"], config_sha256=file_sha256(adapter / "adapter_config.json"))
    for label in POLICIES:
        root = v2.ROOT if label == "GRPO_V2" else mid.ROOT
        path = root / "evaluation" / label / "predictions.jsonl"
        rows = read_predictions(path)
        require([r["id"] for r in rows] == [r["id"] for r in previous["development"]] and all(len(r["samples"]) == 4 for r in rows), "Old development predictions incomplete")
        for domain in ("all", "gsm8k", "math"):
            require(mid.metrics([r for r in rows if domain == "all" or r["domain"] == domain]) == prior_results["development"][domain][label], "Old metric differs")
    design = dict(settings=previous["settings"], math_packages=previous["math_packages"], panel=panel, draws=4,
                  policies=policy_info, model_sha256=mid.MODEL_SHA,
                  validation_sha256=file_sha256(mid.POOL / "validation.jsonl"), v2_design_sha256=file_sha256(v2.ROOT / "design.json"),
                  v2_results_sha256=file_sha256(v2.ROOT / "results.json"),
                  sources={p: file_sha256(PROJECT_ROOT / p) for p in ("scripts/61_evaluate_mixed_holdout.py", "src/training/mixed_group_grpo.py", "src/rewards/mixed_math_bridge.py")},
                  primary="GRPO_V2 minus Base, equal four draws, V2 GSM8K and symbolic MATH; GRPO secondary",
                  scope="Previously unused complementary mixed validation panel from official training splits, not official test. No training, no model selection on this panel.")
    pool.stable_file(ROOT / "design.json", design)
    return design


def identity(design, label):
    return dict(design_sha256=file_sha256(ROOT / "design.json"), adapter=design["policies"][label], draws=4, policy=label)


def evaluate(design, label):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base, prompt
    from src.training.mixed_group_grpo import MixedReward

    dest = ROOT / "evaluation" / label
    dest.mkdir(parents=True, exist_ok=True)
    pool.stable_file(dest / "identity.json", identity(design, label))
    path = dest / "predictions.jsonl"
    rows = read_predictions(path, repair_partial_last_line=True)
    panel = design["panel"]
    require([r["id"] for r in rows] == [r["id"] for r in panel[:len(rows)]] and all(len(r["samples"]) == 4 for r in rows), "Invalid saved predictions")
    if len(rows) == len(panel):
        print(f"{label} already complete", flush=True)
        return
    s = design["settings"]
    model, tok = load_base(mid.verified_model_path(s))
    adapter = design["policies"][label]
    if adapter["adapter"]:
        model = PeftModel.from_pretrained(model, str(PROJECT_ROOT / adapter["adapter"]), is_trainable=False)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with MathBridge(mid.PY, mid.WORKER, design["math_packages"]) as bridge, torch.inference_mode():
        scorer = MixedReward({r["id"]: r for r in panel}, tok.eos_token_id, bridge)
        for r in panel[len(rows):]:
            began = time.perf_counter()
            set_seed(int(hashlib.sha256(f"{s['seed']}:{r['id']}:0".encode()).hexdigest()[:8], 16))
            ids = tok.encode(prompt(tok, r, 1024), add_special_tokens=False, return_tensors="pt").cuda().repeat(4, 1)
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True,
                temperature=s["temperature"], top_p=1., top_k=0, min_p=0., repetition_penalty=1., max_new_tokens=1024,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True)[:, ids.shape[1]:]
            sequences = [seq[:seq.index(tok.eos_token_id)+1] if tok.eos_token_id in seq else seq for seq in generated.tolist()]
            scorer([tok.decode(seq, skip_special_tokens=True) for seq in sequences], sequences, [r["id"]]*4)
            append_prediction(path, dict(id=r["id"], domain=r["domain"], eos_token_id=tok.eos_token_id,
                samples=[dict(sample, token_ids=seq) for sample, seq in zip(scorer.samples, sequences, strict=True)],
                seconds=time.perf_counter()-began, peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r)
            print(f"{label}: {len(rows)}/{len(panel)}", flush=True)


def compare(reference, candidate, seed):
    """Bootstrap entire questions rather than individual draws or unrelated IDs."""
    import numpy as np
    require(len(reference) > 0 and [r["id"] for r in reference] == [r["id"] for r in candidate], "Unpaired questions")
    require(all(len(r["samples"]) == 4 for r in reference + candidate), "Expected four draws")
    a, b = (np.array([sum(mid.primary(s) for s in r["samples"]) for r in rows]) for rows in (reference, candidate))
    ids = np.random.default_rng(seed).integers(len(a), size=(10000, len(a)))
    return {name: dict(delta_pp=float(100*d.mean()), paired_bootstrap95_pp=(100*np.quantile(d[ids].mean(axis=1), [.025, .975])).tolist())
            for name, d in (("pass_at_1", (b-a)/4), ("pass_at_4", (b>0).astype(int)-(a>0).astype(int)))}


def report(design):
    from src.training.mixed_group_grpo import MixedReward
    panel = design["panel"]
    records = {r["id"]: r for r in panel}
    predictions = {}
    with MathBridge(mid.PY, mid.WORKER, design["math_packages"]) as bridge:
        for label in POLICIES:
            dest = ROOT / "evaluation" / label
            require(mid.read(dest / "identity.json") == identity(design, label), "Evaluation identity differs")
            rows = read_predictions(dest / "predictions.jsonl")
            require([r["id"] for r in rows] == [r["id"] for r in panel], "Evaluation incomplete")
            for r in rows:
                samples = r["samples"]
                require(len(samples) == 4 and r["domain"] == records[r["id"]]["domain"] and all(s["length"] == len(s["token_ids"]) for s in samples), "Invalid response traces")
                scorer = MixedReward(records, r["eos_token_id"], bridge)
                scorer([s["completion"] for s in samples], [s["token_ids"] for s in samples], [r["id"]]*4)
                require(all(all(a[k] == val for k, val in b.items()) for a, b in zip(samples, scorer.samples, strict=True)), "Evaluation regrade differs")
            predictions[label] = rows
    summaries, pairs = {}, {}
    for domain in ("all", "gsm8k", "math"):
        subset = {k: [r for r in rows if domain == "all" or r["domain"] == domain] for k, rows in predictions.items()}
        summaries[domain] = {k: mid.metrics(rows) for k, rows in subset.items()}
        pairs[domain] = {f"{candidate}_minus_{reference}": compare(subset[reference], subset[candidate], design["settings"]["seed"])
                         for reference, candidate in (("Base", "GRPO_V2"), ("Base", "GRPO"), ("GRPO", "GRPO_V2"))}
    primary = pairs["all"]["GRPO_V2_minus_Base"]["pass_at_1"]
    outcome = "positive_interval" if primary["paired_bootstrap95_pp"][0] > 0 else ("negative_interval" if primary["paired_bootstrap95_pp"][1] < 0 else "inconclusive_interval")
    result = dict(holdout=summaries, paired=pairs, primary_outcome=outcome, scope=design["scope"], primary=design["primary"],
                  design_sha256=file_sha256(ROOT / "design.json"), prediction_sha256={k: file_sha256(ROOT / "evaluation" / k / "predictions.jsonl") for k in POLICIES})
    write_json(ROOT / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "evaluate", "report", "run"))
    parser.add_argument("--policy", choices=POLICIES)
    args = parser.parse_args()
    design = prepare()
    if args.action == "plan":
        print(json.dumps(dict(questions=53, gsm8k=32, math=21, draws=4, policies=POLICIES, total_responses=636, train_steps=0, primary=design["primary"]), indent=2))
    elif args.action == "run":
        for label in POLICIES:
            subprocess.run([sys.executable, str(Path(__file__).resolve()), "evaluate", "--policy", label], check=True)
        subprocess.run([sys.executable, str(Path(__file__).resolve()), "report"], check=True)
    else:
        from filelock import FileLock
        with FileLock(str(ROOT / ".run.lock"), timeout=0):
            if args.action == "evaluate":
                require(args.policy is not None, "--policy is required")
                evaluate(design, args.policy)
            else:
                report(design)
