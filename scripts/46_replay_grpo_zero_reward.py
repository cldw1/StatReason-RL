"""Re-score recorded pilot rollouts to measure what a small format bonus would change."""
import argparse
import json
import os
from pathlib import Path

from _bootstrap import PROJECT_ROOT
from src.evaluation.gsm8k_reproduction import paired_delta, panel, pass_metrics, read_json, training_series
from src.evaluation.storage import read_predictions
from src.rewards.reference_math import verify_boxed_completion
from src.training.gsm8k_reproduction import ARMS, checked_rows, read_settings
from src.utils.artifacts import file_sha256, write_json


def replay(groups, records):
    counts = dict(groups=0, samples=0, raw_mixed=0, mixed_with_format=0, format_only_groups=0,
                  originally_shaped_mixed=0, shaped_mixed_with_bonus=0, wrong_answers_receiving_bonus=0)
    for group in groups:
        correctness, augmented, original, with_bonus = [], [], [], []
        for sample in group["samples"]:
            verdict = verify_boxed_completion(sample["completion"], records[group["id"]], truncated=sample["truncated"])
            if (verdict.strict_correct, verdict.format_valid) != (sample["strict"], sample["format_valid"]):
                raise ValueError("Recorded training reward failed to regrade")
            bonus = 0.1 if verdict.format_valid and not verdict.truncated else 0.
            correctness.append(int(verdict.strict_correct))
            augmented.append(int(verdict.strict_correct) + bonus)
            original.append(sample["reward"])
            with_bonus.append(sample["reward"] + bonus)
            counts["wrong_answers_receiving_bonus"] += int(bonus > 0 and not verdict.strict_correct)
        mixed = len(set(correctness)) > 1
        if group["mixed"] != mixed:
            raise ValueError("Recorded group correctness mismatch")
        counts["groups"] += 1
        counts["samples"] += len(correctness)
        counts["raw_mixed"] += int(mixed)
        counts["mixed_with_format"] += int(len(set(augmented)) > 1)
        counts["format_only_groups"] += int(not mixed and len(set(augmented)) > 1)
        counts["originally_shaped_mixed"] += int(len(set(original)) > 1)
        counts["shaped_mixed_with_bonus"] += int(len(set(with_bonus)) > 1)
    return counts


def group_size_replay(rows, records):
    summary = {k: dict(candidate_groups=0, mixed=0, all_wrong=0, all_correct=0, tokens=0)
               for k in ("first_four", "two_fours", "eight")}
    for row, record in zip(rows, records, strict=True):
        if row["id"] != record["id"] or len(row["samples"]) != 8:
            raise ValueError("Incomplete eight-draw panel")
        samples = row["samples"]
        for s in samples:
            v = verify_boxed_completion(s["completion"], record, truncated=s["truncated"])
            if v.strict_correct != s["correct"]:
                raise ValueError("Evaluation score changed")
        for k, groups in (("first_four", [samples[:4]]), ("two_fours", [samples[:4], samples[4:]]),
                          ("eight", [samples])):
            dest = summary[k]
            for group in groups:
                correct = sum(s["correct"] for s in group)
                dest["candidate_groups"] += 1
                dest["mixed"] += int(0 < correct < len(group))
                dest["all_wrong"] += int(correct == 0)
                dest["all_correct"] += int(correct == len(group))
                dest["tokens"] += sum(s["tokens"] for s in group)
    return summary


def plot_prompt_comparison():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [("Original 12 validation questions (4 draws each)", "Replacement instruction",
             Path("outputs/grpo_zero_prompt_v1/Base/results.json"), ("control", "explicit"), "draws"),
            ("Disjoint 8 validation questions (8 draws each)", "Worked example",
             Path("outputs/grpo_zero_example_v1/probe/results.json"), ("original", "example"), "answers")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), sharey=True, layout="constrained")
    for ax, (title, label, path, keys, total_key) in zip(axes, runs, strict=True):
        result = json.loads(path.read_text(encoding="utf-8"))
        for i, key in enumerate(keys):
            score = result[key]
            n, total = score["correct"], score[total_key]
            rate = 100 * n / total
            ax.bar(i, rate, width=0.5, color=("#73869a", "#217e88")[i])
            ax.text(i, rate + 2, f"{n}/{total} ({rate:.1f}%)", ha="center")
        ax.set(xticks=[0, 1], xticklabels=["Pilot instruction", label], ylim=(0, 105), title=title)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Strict answer accuracy (%)")
    fig.suptitle("GSM8K | frozen Qwen2.5-1.5B-Instruct | paired within each panel")
    fig.savefig("reports/gsm8k_reproduction/grpo_zero_prompt_comparison.png", dpi=160)
    plt.close(fig)


def audit_controls():
    """Combine disjoint development panels only for the same three frozen policies and original prompt."""
    pilot = Path("outputs/gsm8k_reproduction/pilot")
    extra = Path("outputs/grpo_zero_example_v1")
    design = read_json(extra / "design.json")
    cfg = read_settings("pilot")
    originals = {r["id"]: r for r in checked_rows("validation", cfg)}
    old_ids = [r["id"] for r in panel(cfg)]
    new_ids = design["selected_ids"]
    if set(old_ids) & set(new_ids) or len(set(new_ids)) != len(new_ids):
        raise ValueError("Development panels overlap or repeat IDs")
    sets = {"pilot12": {}, "new8": {}, "pooled20": {}}
    for arm in ("Base", "E0", "E4"):
        base_new = extra / ("probe/original" if arm == "Base" else "pilot/pilot_control")
        expected_adapter = None if arm == "Base" else file_sha256(pilot / arm / "adapter/adapter_model.safetensors")
        for key, run, ids in (("pilot12", pilot, old_ids), ("new8", base_new, new_ids)):
            path = run / "evaluation" / arm
            identity = read_json(path / "identity.json")
            rows = read_predictions(path / "predictions.jsonl")
            if (identity["adapter"] != expected_adapter or identity["training_identity"] != file_sha256(run / "identity.json")
                    or identity["evaluator_sha256"] != file_sha256("src/evaluation/gsm8k_reproduction.py")
                    or identity["temperature"] != cfg["temperature"] or identity["max_tokens"] != cfg["max_tokens"]
                    or identity["draws"] != 8 or identity["ids"] != [r["id"] for r in rows]
                    or sorted(identity["ids"]) != sorted(ids)):
                raise ValueError(f"Different evaluator, policy or panel for {arm}/{key}")
            for row in rows:
                record = originals[row["id"]]
                if row["question"] != record["question"] or row["gold"] != record["answer"]:
                    raise ValueError("Expected unmodified validation question and gold")
                for s in row["samples"]:
                    v = verify_boxed_completion(s["completion"], record, truncated=s["truncated"])
                    if (v.strict_correct, v.format_valid, v.reason) != (s["correct"], s["format_valid"], s["reason"]):
                        raise ValueError("Evaluation answer failed regrading")
            score = pass_metrics(rows)
            saved = read_json(path / "metrics.json")
            if any(saved[k] != v for k, v in score.items()):
                raise ValueError("Saved scores do not match")
            sets[key][arm] = rows
        sets["pooled20"][arm] = sets["pilot12"][arm] + sets["new8"][arm]
    report = {}
    for name, policies in sets.items():
        report[name] = {a: pass_metrics(rows) for a, rows in policies.items()}
        for a, b in (("E0", "E4"), ("Base", "E0"), ("Base", "E4")):
            report[name][b + "_minus_" + a] = paired_delta(policies[a], policies[b], cfg["seed"])
    write_json(extra / "pilot/pilot_control/paired_development.json", report)
    plot_control_differences(report)
    print("Pooled E4 minus E0:", report["pooled20"]["E4_minus_E0"])


def plot_control_differences(report):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(9, 3.1), sharey=True, layout="constrained")
    for col, (ax, metric) in enumerate(zip(axes, ("pass_at_1", "pass_at_8"), strict=True)):
        ax.axvline(0., color="#7b828a", lw=1, linestyle="--")
        for i, name in enumerate(("pooled20", "new8", "pilot12")):
            delta = report[name]["E4_minus_E0"][metric]
            lo, hi = delta["paired_bootstrap95_pp"]
            ax.hlines(i, lo, hi, color="#217e88", lw=2)
            ax.plot(delta["delta_pp"], i, "o", color="#17435a")
        ax.set(yticks=[0, 1, 2], yticklabels=["Pooled (20)", "New panel (8)", "Original panel (12)"],
               ylim=(-.5, 2.5), title=("pass@1", "pass@8")[col], xlabel="E4 minus E0 (percentage points)")
        ax.grid(axis="x", alpha=.15)
    fig.suptitle("GSM8K development | fixed pilot adapters | 95% paired question bootstrap")
    fig.savefig("reports/gsm8k_reproduction/grpo_zero_controls.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Also plot the two completed paired GPU probes.")
    parser.add_argument("--controls", action="store_true", help="Regrade the original-prompt controls on both panels.")
    args = parser.parse_args()
    records = {r["id"]: r for r in checked_rows("rl", read_settings("pilot"))}
    counts = {}
    for arm in ARMS:
        groups, _, _ = training_series(Path("outputs/gsm8k_reproduction/pilot") / arm)
        if not groups:
            raise ValueError(f"Missing pilot rollouts: {arm}")
        counts[arm] = replay(groups, records)
    totals = {key: sum(c[key] for c in counts.values()) for key in counts["E0"]}
    write_json("outputs/grpo_zero_prompt_v1/format_replay.json", dict(by_arm=counts, total=totals,
               scope="counterfactual on logged candidates, including rejected groups; no policy updates"))
    print(totals)
    selected = panel(read_settings("pilot"))
    group_sizes = {arm: group_size_replay(read_predictions(Path("outputs/gsm8k_reproduction/pilot/evaluation")
                  / arm / "predictions.jsonl"), selected) for arm in ("Base", *ARMS)}
    write_json("outputs/grpo_zero_prompt_v1/group_size_replay.json", dict(by_arm=group_sizes,
               scope="same 12 validation questions per policy; two_fours and eight consume identical draws"))
    if args.plot:
        plot_prompt_comparison()
    if args.controls:
        audit_controls()
