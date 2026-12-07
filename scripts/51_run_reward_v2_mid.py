"""Frozen 50-step GRPO reward control, with a new 32-question development panel."""
import argparse
from collections import Counter
from contextlib import chdir
import gc
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
import math
import os
from pathlib import Path

from _bootstrap import PROJECT_ROOT
from filelock import FileLock
import torch

from src.data.schema import question_key
from src.evaluation.gsm8k_reproduction import evaluate, paired_delta, panel, read_json, stable_hash, training_series
from src.rewards.reference_math import PROTOCOL as V1
from src.rewards.reference_math_v2 import PROTOCOL as V2
from src.training.gsm8k_reproduction import DATA, checked_rows, read_settings, snapshot
from src.training.gsm8k_reward_mid import VersionedBoxedReward, train_mid
from src.training.group_rewards import relative_advantages
from src.utils.artifacts import file_sha256, write_json


replay = import_module("50_replay_reward_v2")
ROOT = PROJECT_ROOT / "outputs/gsm8k_reward_v2_mid_v1"
OLD = PROJECT_ROOT / "outputs/gsm8k_reproduction/pilot"
EXAMPLE = PROJECT_ROOT / "outputs/grpo_zero_example_v1"
PROTOCOLS = {"v1": V1, "v2": V2}
PANEL_SIZE = 32
STEPS = 50


def require(ok, message):
    if not ok:
        raise ValueError(message)


def stable_file(path, payload):
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        require(file_sha256(path) == digest, f"Frozen input changed: {path}")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(payload)
        tmp.replace(path)
    return digest


def fresh_questions(train, validation, used):
    excluded = {question_key(r["question"]) for r in [*train, *used]}
    selected = []
    for r in sorted(validation, key=lambda r: stable_hash("reward-v2-mid-v1:" + r["id"])):
        key = question_key(r["question"])
        if key not in excluded:
            selected.append(r)
            excluded.add(key)
        if len(selected) == PANEL_SIZE:
            return selected
    raise ValueError("Insufficient unused validation questions")


def prepare():
    cfg = read_settings("pilot")
    old = read_json(OLD / "identity.json")
    require(cfg == old["settings"] and all(file_sha256(PROJECT_ROOT / f) == h for f, h in old["files"].items()),
            "Frozen pilot inputs or sources differ")
    require(all(version(k) == v for k, v in old["versions"].items()), "Pilot package versions differ")
    previous = read_json(EXAMPLE / "design.json")
    require(previous["pilot_sha256"] == file_sha256(OLD / "identity.json"), "Example pilot identity changed")
    train = checked_rows("rl", cfg)
    validation = checked_rows("validation", cfg)
    by_id = {r["id"]: r for r in validation}
    used = panel(cfg) + [by_id[i] for i in previous["selected_ids"]]
    selected = fresh_questions(train, validation, used)
    view = ROOT / "inputs"
    train_sha = stable_file(view / DATA / "rl.jsonl", (PROJECT_ROOT / DATA / "rl.jsonl").read_bytes())
    val_sha = stable_file(view / DATA / "validation.jsonl", ("\n".join(
        json.dumps(r, ensure_ascii=False, sort_keys=True) for r in selected) + "\n").encode())
    common = dict(cfg, train_sha256=train_sha, validation_sha256=val_sha, profile="reward_mid_v1",
                  steps=STEPS, save_every=10, eval_questions=PANEL_SIZE, eval_split="validation")
    settings = {name: dict(common, reward_protocol=protocol) for name, protocol in PROTOCOLS.items()}
    sources = dict(old["files"])
    for f in ("src/evaluation/gsm8k_reproduction.py", "src/training/gsm8k_reward_mid.py",
              "src/rewards/reference_math_v2.py", "scripts/50_replay_reward_v2.py", "scripts/51_run_reward_v2_mid.py"):
        sources[f] = file_sha256(PROJECT_ROOT / f)
    design = dict(settings=settings, sources=sources, versions=old["versions"],
                  old_pilot=file_sha256(OLD / "identity.json"), excluded_ids=[r["id"] for r in used],
                  selected_ids=[r["id"] for r in selected], primary="V2 pass@1 under original prompt",
                  policy_comparison="Base vs E0 trained with V1 vs E0 trained with V2; all evaluated with both judges")
    stable_file(ROOT / "design.json", json.dumps(design, sort_keys=True, indent=2).encode())
    for name, s in settings.items():
        stable_file(ROOT / name / "identity.json", json.dumps(dict(design=file_sha256(ROOT / "design.json"),
                    settings=s, protocol=name), sort_keys=True).encode())
    with chdir(view):
        actual = panel(settings["v1"])
    require(set(r["id"] for r in actual) == set(design["selected_ids"]), "Evaluation panel mismatch")
    return settings, view, actual, {r["id"]: r for r in train}


def verify_training(run, settings, records):
    status = read_json(run / "status.json")
    require(status["status"] == "completed" and status["steps"] == STEPS and status["exported_weights_verified"],
            "Training incomplete")
    require(status["reward_protocol"] == settings["reward_protocol"] and
            status["adapter_sha256"] == file_sha256(run / "adapter/adapter_model.safetensors"), "Reward or adapter changed")
    groups, metrics, all_groups = training_series(run)
    require([g["step"] for g in groups] == list(range(0, STEPS, settings["reuse"])) and
            [m["step"] for m in metrics] == list(range(1, STEPS + 1)), "Incomplete update history")
    counts = Counter()
    for g in all_groups:
        record = records[g["id"]]
        raw = []
        require(len(g["samples"]) == settings["group_size"] and g["accepted"] and g["attempt"] == 1,
                "Unexpected rollout size or resampling")
        reward = VersionedBoxedReward({g["id"]: record}, 99, settings["reward_protocol"])
        for sample in g["samples"]:
            # The archived EOS flag is the frozen fact; construct a minimal
            # dummy ID sequence only to re-exercise the chosen scorer.
            ids = [0] * sample["length"]
            if not sample["truncated"]:
                require(bool(ids), "Empty untruncated completion")
                ids[-1] = 99
            got = reward([sample["completion"]], [ids], [g["id"]])[0]
            require(all(sample[k] == reward.samples[0][k] for k in reward.samples[0]), "Reward log does not regrade")
            raw.append(got)
            counts.update(v1_correct=int(sample["v1_correct"]), v2_correct=int(sample["v2_correct"]),
                          truncated=int(sample["truncated"]), samples=1)
        require((len(set(raw)) > 1, all(raw), not any(raw)) == (g["mixed"], g["all_correct"], g["all_wrong"]),
                "Mixed group status differs")
        require(all(math.isclose(a, b, abs_tol=1e-6) for a, b in zip(
            relative_advantages(raw)["advantages"], g["advantages"], strict=True)), "Advantage mismatch")
        require(sum(s["length"] for s in g["samples"]) == g["generated_tokens"], "Token count mismatch")
    require(all(math.isfinite(m[k]) for m in metrics for k in ("loss", "entropy", "kl", "grad_norm")),
            "Nonfinite training trace")
    return dict(status=status, candidate_groups=len(groups), mixed_groups=sum(g["mixed"] for g in groups),
                zero_grad_steps=sum(m["grad_norm"] == 0 for m in metrics), counts=dict(counts),
                returned_tokens=sum(g["generated_tokens"] for g in all_groups),
                scheduled_ids=[g["initial_id"] for g in groups])


def run(settings, view, selected, train):
    path = snapshot(settings["v1"]).resolve()
    require(file_sha256(path / "model.safetensors") ==
            "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee", "Unexpected base model")
    os.environ["HF_HOME"] = str(path.parents[3])
    results = {"training": {}, "evaluation": {}, "scope": "fixed 32-question development panel; one training seed"}
    for name, s in settings.items():
        train_mid(ROOT / name, s, path)
        results["training"][name] = verify_training(ROOT / name / "E0", s, train)
        gc.collect()
        torch.cuda.empty_cache()
    a, b = (results["training"][n] for n in ("v1", "v2"))
    require(a["status"]["initial_adapter_digest"] == b["status"]["initial_adapter_digest"], "Different LoRA initialization")
    require(a["scheduled_ids"] == b["scheduled_ids"], "Different training question schedule")

    originals = {r["id"]: r for r in selected}
    policies = {}
    for label, name, arm in (("Base", "v1", "Base"), ("E0_V1", "v1", "E0"), ("E0_V2", "v2", "E0")):
        out, s = ROOT / name, settings[name]
        with chdir(view):
            evaluate(out, s, arm)
        weight = None if arm == "Base" else results["training"][name]["status"]["adapter_sha256"]
        rows = replay.verify_evaluation(out, arm, selected, s, weight)
        relaxed, changes = replay.replay_evaluation(rows, originals)
        policies[label] = (rows, relaxed)
        results["evaluation"][label] = replay.evaluation_summary(rows, relaxed, changes, s["seed"])
        gc.collect()
        torch.cuda.empty_cache()
    results["paired"] = {protocol: {f"{b}_minus_{a}": paired_delta(policies[a][i], policies[b][i], settings["v1"]["seed"])
        for a, b in (("Base", "E0_V1"), ("Base", "E0_V2"), ("E0_V1", "E0_V2"))}
        for i, protocol in enumerate(("v1", "v2"))}
    write_json(ROOT / "results.json", results)
    print(ROOT / "results.json", flush=True)


def main():
    os.chdir(PROJECT_ROOT)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["plan", "run"])
    args = p.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    with FileLock(str(ROOT / ".run.lock"), timeout=0):
        settings, view, selected, train = prepare()
        print(json.dumps(dict(arms=list(settings), steps_per_arm=STEPS, group_size=settings["v1"]["group_size"],
                              validation_questions=len(selected), train_questions=len(train), draws=8,
                              eval_answers=3 * len(selected) * 8, selected_ids=[r["id"] for r in selected]), indent=2))
        if args.action == "run":
            run(settings, view, selected, train)


if __name__ == "__main__":
    main()
