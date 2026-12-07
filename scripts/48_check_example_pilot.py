"""Audit the 8-question example pilot; optionally cross-check its two frozen adapters on the original 12 questions."""
import argparse
from collections import Counter
from contextlib import chdir
from importlib import import_module
import json
import os

from _bootstrap import PROJECT_ROOT
from filelock import FileLock

from src.data.schema import question_key
from src.evaluation.gsm8k_reproduction import (evaluate, paired_delta, panel, pass_metrics, read_json, stable_hash,
                                               training_series)
from src.evaluation.storage import read_predictions
from src.rewards.reference_math import verify_boxed_completion
from src.training.gsm8k_reproduction import checked_rows, read_settings
from src.utils.artifacts import file_sha256, write_json

pilot = import_module("47_grpo_zero_example")
audit = import_module("44_audit_gsm8k_results")
ARMS = ("E0", "E4")
KINDS = ("pilot_control", "example_training")
RUN = pilot.ROOT / "pilot"
EXTRA = pilot.ROOT / "crosscheck12"


def ensure(value, message):
    if not value:
        raise ValueError(message)


def confirm_design():
    # Reuses the pilot's package/source/input identity checks, without any GPU operation.
    pilot.main("plan")
    cfg = read_settings("pilot")
    design = read_json(pilot.ROOT / "design.json")
    previous = panel(cfg)
    with chdir(pilot.ROOT / "inputs/original"):
        first = panel(design["input_settings"]["original"])
    ensure(not {question_key(r["question"]) for r in previous} & {question_key(r["question"]) for r in first},
           "Overlapping question panels")
    for kind in KINDS:
        ensure(read_json(RUN / kind / "identity.json") == dict(design=file_sha256(pilot.ROOT / "design.json"),
               action="pilot", kind=kind, eval_prompt="original"), "Unexpected pilot identity")
    return cfg, design, first, previous


def extend(cfg, first, previous):
    out = RUN / "example_training"
    identity = dict(training_identity=file_sha256(out / "identity.json"), evaluator=file_sha256(
        "src/evaluation/gsm8k_reproduction.py"), prompt="original", split="validation",
        original_endpoint_ids=[r["id"] for r in first], added_ids=[r["id"] for r in previous],
        weights={a: file_sha256(out / a / "adapter/adapter_model.safetensors") for a in ARMS})
    pilot.stable_file(EXTRA / "identity.json", json.dumps(identity, sort_keys=True).encode())
    for arm in ARMS:
        status = read_json(out / arm / "status.json")
        ensure(status["steps"] == status["planned_steps"] == cfg["steps"] and status["status"] == "completed"
               and status["adapter_sha256"] == identity["weights"][arm], "Unverified training output")
        for rel in ("status.json", "adapter/adapter_config.json", "adapter/adapter_model.safetensors"):
            pilot.stable_file(EXTRA / arm / rel, (out / arm / rel).read_bytes())
        evaluate(EXTRA, cfg, arm)


def verified_eval(run, arm, selected, cfg, weight):
    dest = run / "evaluation" / arm
    identity = dict(training_identity=file_sha256(run / "identity.json"),
                    evaluator_sha256=file_sha256("src/evaluation/gsm8k_reproduction.py"), adapter=weight,
                    ids=[r["id"] for r in selected], draws=8, max_tokens=cfg["max_tokens"],
                    temperature=cfg["temperature"], panel_digest=stable_hash(
                        json.dumps(selected, ensure_ascii=False, sort_keys=True)))
    ensure(read_json(dest / "identity.json") == identity, "Evaluation manifest mismatch")
    rows = read_predictions(dest / "predictions.jsonl")
    for record, row in zip(selected, rows, strict=True):
        ensure((row["id"], row["question"], row["gold"]) == (record["id"], record["question"], record["answer"]),
               "Prompt or gold changed")
        for s in row["samples"]:
            v = verify_boxed_completion(s["completion"], record, truncated=s["truncated"])
            ensure((s["correct"], s["format_valid"], s["reason"]) == (v.strict_correct, v.format_valid, v.reason),
                   "Strict regrade failed")
            s["rejected_matching_box"] = audit.boxed_value_diagnostic(s, record)
    saved = read_json(dest / "metrics.json")
    ensure(all(saved[k] == v for k, v in pass_metrics(rows).items()), "Metric mismatch")
    return rows


def compare(policies, seed):
    result = {}
    for kind, arms in policies.items():
        scores = {}
        for arm, rows in arms.items():
            samples = [s for r in rows for s in r["samples"]]
            scores[arm] = dict(**pass_metrics(rows), reasons=dict(Counter(s["reason"] for s in samples)),
                               rejected_matching_box=sum(s["rejected_matching_box"] for s in samples))
        scores["E4_minus_E0"] = paired_delta(arms["E0"], arms["E4"], seed)
        result[kind] = scores
    for arm in ARMS:
        old, new = (policies[k][arm] for k in KINDS)
        delta = paired_delta(old, new, seed)
        delta["correct_draws_by_question"] = {r["id"]: [sum(s["correct"] for s in a["samples"])
            for a in (r, t)] for r, t in zip(old, new, strict=True)}
        result[arm + "_training_prompt_effect"] = delta
    return result


def plot_results(training, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator, PercentFormatter, StrMethodFormatter

    fig, axs = plt.subplots(2, 2, figsize=(11.2, 7.2), layout="constrained")
    accuracy, cost = axs[0]
    entropy, clip = axs[1]
    colors = dict(E0="#206d85", E4="#b24f33")
    for k, name in enumerate(("primary8", "crosscheck12", "pooled20")):
        for arm, offset in (("E0", -.11), ("E4", .11)):
            delta = scores[name][arm + "_training_prompt_effect"]["pass_at_1"]
            lo, hi = delta["paired_bootstrap95_pp"]
            accuracy.hlines(k + offset, lo, hi, color=colors[arm])
            accuracy.plot(delta["delta_pp"], k + offset, "o", color=colors[arm], label=arm if k == 0 else None)
    accuracy.axvline(0, color="#969696", ls="--", lw=1)
    accuracy.set(yticks=[0, 1, 2], yticklabels=["Primary 8", "Additional 12", "Pooled 20"],
                 title="Pass@1 change after training with an example", xlabel="Percentage points (paired 95% interval)")
    accuracy.invert_yaxis()
    accuracy.legend(frameon=False)
    labels = []
    for kind, root, line in (("pilot_control", pilot.PILOT, "--"), ("example_training", RUN / KINDS[1], "-")):
        for arm in ARMS:
            v = training[kind][arm]
            pos = len(labels)
            labels.append(("Original" if kind == KINDS[0] else "Example") + " " + arm)
            accepted = v["returned_tokens"] - v["discarded_tokens"]
            cost.barh(pos, accepted, color="#437e88", label="Accepted" if pos == 0 else None)
            cost.barh(pos, v["discarded_tokens"], left=accepted, color="#e6ae73", label="Discarded" if pos == 0 else None)
            _, trace, _ = training_series(root / arm)
            steps = [m["step"] for m in trace]
            for ax, field in ((entropy, "entropy"), (clip, "clip_ratio/high_mean")):
                ax.plot(steps, [m[field] for m in trace], color=colors[arm], ls=line, lw=1.3, label=labels[-1])
    cost.set(yticks=range(4), yticklabels=labels, xlabel="Generated training tokens", title="Rollout cost by training arm")
    cost.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    cost.invert_yaxis()
    cost.legend(frameon=False, loc="lower right")
    entropy.set(title="Policy entropy", ylabel="Trainer entropy", xlabel="Optimizer step")
    clip.set(title="Upper clipping", ylabel="Fraction of tokens", xlabel="Optimizer step")
    clip.yaxis.set_major_formatter(PercentFormatter(1, decimals=2))
    for ax in (entropy, clip):
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))
    clip.legend(frameon=False, fontsize=8)
    for ax in axs.flat:
        ax.grid(alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("GSM8K | 20-step pilot | evaluation without an example", fontsize=14)
    dest = PROJECT_ROOT / "reports/gsm8k_reproduction/example_pilot.png"
    fig.savefig(dest, dpi=160)
    plt.close(fig)


def report(cfg, design, first, previous, include_extra):
    saved = read_json(RUN / "results.json")
    training = {}
    panels = {"primary8": {}}
    if include_extra:
        panels.update(crosscheck12={}, pooled20={})
    for kind in KINDS:
        is_new = kind == "example_training"
        train_root = RUN / kind if is_new else pilot.PILOT
        settings = design["input_settings"]["example"] if is_new else cfg
        with chdir(pilot.ROOT / "inputs/example" if is_new else PROJECT_ROOT):
            records = {r["id"]: r for r in checked_rows("rl", settings)}
        training[kind] = {}
        for group in panels.values():
            group[kind] = {}
        for arm in ARMS:
            info = audit.audit_training(train_root / arm, settings, arm, records)
            ensure(info["status"] == "completed" and info["steps"] == cfg["steps"], "Incomplete pilot")
            run_dir = train_root / arm
            checkpoint = run_dir / "checkpoints" / f"checkpoint-{info['steps']}"
            ensure(read_json(checkpoint / "trainer_state.json")["global_step"] == info["steps"], "Checkpoint step mismatch")
            for name in ("adapter_config.json", "adapter_model.safetensors"):
                ensure(file_sha256(checkpoint / name) == file_sha256(run_dir / "adapter" / name),
                       "Final checkpoint and exported adapter differ")
            groups, _, _ = training_series(run_dir)
            info["scheduled_ids"] = [g["initial_id"] for g in groups if g["attempt"] == 1]
            training[kind][arm] = info
            rows = verified_eval(RUN / kind, arm, first, cfg, info["adapter_sha256"])
            panels["primary8"][kind][arm] = rows
            ensure(all(saved[kind][arm][k] == v for k, v in pass_metrics(rows).items()), "Pilot summary mismatch")
            if include_extra:
                ext = verified_eval(EXTRA if is_new else pilot.PILOT, arm, previous, cfg, info["adapter_sha256"])
                panels["crosscheck12"][kind][arm] = ext
                panels["pooled20"][kind][arm] = rows + ext
    ensure(len({a["initial_adapter_digest"] for arms in training.values() for a in arms.values()}) == 1,
           "LoRA initializations differ")
    ensure(len({tuple(a["scheduled_ids"]) for arms in training.values() for a in arms.values()}) == 1,
           "Original question schedules differ")
    scores = {key: compare(arms, cfg["seed"]) for key, arms in panels.items()}
    primary = scores["primary8"]
    for kind in KINDS:
        ensure(saved[kind]["E4_minus_E0"] == primary[kind]["E4_minus_E0"], "Mechanism effect mismatch")
    for arm in ARMS:
        key = arm + "_training_prompt_effect"
        ensure(all(primary[key][k] == v for k, v in saved[key].items()), "Training-prompt effect mismatch")
    path = EXTRA / "audit.json" if include_extra else RUN / "verified_pilot.json"
    write_json(path, dict(training=training, scores=scores, training_seed=cfg["seed"],
               scope="primary 8 development questions; any additional panels are exploratory, single seed"))
    if include_extra:
        plot_results(training, scores)
    print(path, flush=True)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("audit", "extend", "report"))
    args = cli.parse_args()
    with FileLock(str(pilot.ROOT / ".run.lock"), timeout=0):
        cfg, design, first, previous = confirm_design()
        if args.action == "extend":
            extend(cfg, first, previous)
        report(cfg, design, first, previous, args.action != "audit")
