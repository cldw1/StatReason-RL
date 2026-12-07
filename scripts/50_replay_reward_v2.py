"""Offline regrade of frozen GSM8K pilot answers; never loads a model or updates weights."""
from collections import Counter
from contextlib import chdir
from importlib import import_module
import json
import math
import os
from pathlib import Path

from _bootstrap import PROJECT_ROOT
from src.evaluation.gsm8k_reproduction import panel, paired_delta, pass_metrics, read_json, stable_hash, training_series
from src.evaluation.storage import read_predictions
from src.rewards.reference_math_v2 import PROTOCOL, assess_boxed_completion_v2
from src.training.gsm8k_reproduction import ARMS, checked_rows, read_settings
from src.utils.artifacts import file_sha256, write_json


AUDIT_V1 = import_module("44_audit_gsm8k_results")
PILOT = PROJECT_ROOT / "outputs/gsm8k_reproduction/pilot"
EXAMPLE = PROJECT_ROOT / "outputs/grpo_zero_example_v1"
DEST = PROJECT_ROOT / "reports/gsm8k_reproduction/reward_v2_replay.json"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verdict(sample, record, correctness_key):
    result = assess_boxed_completion_v2(sample["completion"], record, truncated=sample["truncated"])
    v1, v2 = result.original, result.relaxed
    require((v1.strict_correct, v1.format_valid, v1.reason) ==
            (sample[correctness_key], sample["format_valid"], sample["reason"]), "Historical V1 score changed")
    require(v2.reward >= v1.reward, "V2 must not remove a previously valid answer")
    require(not v2.strict_correct or not v2.truncated, "Truncated answer accepted")
    return result


def change_record(result, record, sample_index):
    return dict(id=record["id"], sample_index=sample_index, gold=record["answer"],
                original_correct=result.original.strict_correct, v2_correct=result.relaxed.strict_correct,
                original_reason=result.original.reason, v2_reason=result.relaxed.reason,
                parsed_answer=result.relaxed.parsed_answer, unit_suffix=result.unit_suffix,
                unit_rule=result.unit_rule)


def group_kind(values):
    require(len(values) >= 2 and all(v in (False, True) for v in values), "Invalid binary rewards")
    return "all_correct" if all(values) else "all_wrong" if not any(values) else "mixed"


def replay_training(run, arm, settings, records_v1, originals):
    # The existing audit independently verifies real steps, hashes, V1
    # rewards, dynamic-sampling decisions, penalties and advantages.
    AUDIT_V1.audit_training(run, settings, arm, records_v1)
    _, _, candidates = training_series(run)
    transitions, historical_accepted, changes = Counter(), Counter(), []
    old_kinds, new_kinds, tokens = Counter(), Counter(), Counter()
    counts = Counter()
    for g in candidates:
        record = originals[g["id"]]
        old, new, old_shaped, new_shaped = [], [], [], []
        for i, s in enumerate(g["samples"]):
            r = verdict(s, record, "strict")
            old.append(r.original.strict_correct)
            new.append(r.relaxed.strict_correct)
            old_shaped.append(r.original.reward + s["penalty"])
            new_shaped.append(r.relaxed.reward + s["penalty"])
            counts.update(samples=1, correct_v1=int(old[-1]), correct_v2=int(new[-1]),
                          format_v1=int(r.original.format_valid), format_v2=int(r.relaxed.format_valid))
            if r.original != r.relaxed:
                changes.append({**change_record(r, record, i), "step": g["step"], "attempt": g["attempt"],
                                "historically_accepted": g["accepted"]})
        before, after = group_kind(old), group_kind(new)
        transitions[f"{before}->{after}"] += 1
        old_kinds[before] += 1
        new_kinds[after] += 1
        tokens["total"] += g["generated_tokens"]
        for label, kind in (("v1", before), ("v2", after)):
            if kind == "mixed":
                tokens[label + "_mixed"] += g["generated_tokens"]
        counts["shaped_nonzero_variance_v1"] += int(not math.isclose(min(old_shaped), max(old_shaped)))
        counts["shaped_nonzero_variance_v2"] += int(not math.isclose(min(new_shaped), max(new_shaped)))
        if g["accepted"]:
            historical_accepted["total"] += 1
            historical_accepted["mixed_v1"] += int(before == "mixed")
            historical_accepted["mixed_v2"] += int(after == "mixed")
    return dict(candidate_groups=len(candidates), counts=dict(counts), group_status_v1=dict(old_kinds),
                group_status_v2=dict(new_kinds), transitions=dict(transitions),
                historically_accepted=dict(historical_accepted), returned_tokens=dict(tokens), changes=changes)


def verify_evaluation(run, arm, selected, settings, weight):
    dest = run / "evaluation" / arm
    manifest = read_json(dest / "identity.json")
    expected = dict(training_identity=file_sha256(run / "identity.json"),
                    evaluator_sha256=file_sha256(PROJECT_ROOT / "src/evaluation/gsm8k_reproduction.py"),
                    adapter=weight, ids=[r["id"] for r in selected], draws=8,
                    max_tokens=settings["max_tokens"], temperature=settings["temperature"],
                    panel_digest=stable_hash(json.dumps(selected, ensure_ascii=False, sort_keys=True)))
    require(manifest == expected, f"Evaluation identity mismatch: {dest}")
    rows = read_predictions(dest / "predictions.jsonl")
    for r, record in zip(rows, selected, strict=True):
        require((r["id"], r["question"], r["gold"]) == (record["id"], record["question"], record["answer"]),
                "Evaluation question or answer changed")
    metrics = read_json(dest / "metrics.json")
    require(all(metrics[k] == v for k, v in pass_metrics(rows).items()), "Saved evaluation score changed")
    return rows


def replay_evaluation(rows, originals):
    relaxed_rows, changes = [], []
    for r in rows:
        record = originals[r["id"]]
        samples = []
        for i, s in enumerate(r["samples"]):
            result = verdict(s, record, "correct")
            samples.append({**s, "correct": result.relaxed.strict_correct,
                            "format_valid": result.relaxed.format_valid, "reason": result.relaxed.reason})
            if result.original != result.relaxed:
                changes.append(change_record(result, record, i))
        relaxed_rows.append({**r, "samples": samples})
    return relaxed_rows, changes


def replay_group_sizes(rows):
    """Same eight saved draws; this is not a new G=8 training run."""
    groups = {"first_four": [], "two_fours": [], "eight": []}
    for r in rows:
        values = [s["correct"] for s in r["samples"]]
        groups["first_four"].append(values[:4])
        groups["two_fours"].extend((values[:4], values[4:]))
        groups["eight"].append(values)
    return {k: dict(groups=len(v), mixed=sum(group_kind(g) == "mixed" for g in v)) for k, v in groups.items()}


def evaluation_summary(rows, new, changes, seed):
    return dict(v1=pass_metrics(rows), v2=pass_metrics(new),
                v2_minus_v1=paired_delta(rows, new, seed),
                group_size_replay_v1=replay_group_sizes(rows), group_size_replay_v2=replay_group_sizes(new),
                changes=changes)


def main():
    os.chdir(PROJECT_ROOT)
    settings = read_settings("pilot")
    identity = read_json(PILOT / "identity.json")
    require(settings == identity["settings"], "Original pilot settings changed")
    require(all(file_sha256(PROJECT_ROOT / f) == h for f, h in identity["files"].items()),
            "Original pilot source changed")
    design = read_json(EXAMPLE / "design.json")
    require(design["pilot_sha256"] == file_sha256(PILOT / "identity.json") and
            design["evaluator"] == file_sha256(PROJECT_ROOT / "src/evaluation/gsm8k_reproduction.py"),
            "Example pilot source changed")
    original_train = {r["id"]: r for r in checked_rows("rl", settings)}
    original_val = {r["id"]: r for r in checked_rows("validation", settings)}
    old_panel = panel(settings)
    views = {}
    for name, view in design["input_settings"].items():
        with chdir(EXAMPLE / "inputs" / name):
            views[name] = (view, panel(view), {r["id"]: r for r in checked_rows("rl", view)})
    require(set(design["selected_ids"]) == {r["id"] for r in views["original"][1]} ==
            {r["id"] for r in views["example"][1]}, "Example panel differs from design")
    require(not {r["id"] for r in old_panel} & set(design["selected_ids"]), "Development panel overlap")

    result = dict(protocol=PROTOCOL, scope="offline re-score of identical recorded completions, not model improvement",
                  question_grounding="original question, not the demonstration prefix", training={}, evaluation={},
                  source_sha256={}, excluded=[])

    def fingerprint(path):
        result["source_sha256"][path.relative_to(PROJECT_ROOT).as_posix()] = file_sha256(path)

    for path in (PILOT / "identity.json", EXAMPLE / "design.json",
                 PROJECT_ROOT / "src/rewards/reference_math_v2.py", Path(__file__).resolve()):
        fingerprint(path)

    example_run = EXAMPLE / "pilot/example_training"
    for label, run, arms, cfg, records in (("original", PILOT, ARMS, settings, original_train),
            ("example", example_run, ("E0", "E4"), views["example"][0], views["example"][2])):
        result["training"][label] = {}
        for arm in arms:
            arm_run = run / arm
            result["training"][label][arm] = replay_training(arm_run, arm, cfg, records, original_train)
            for f in arm_run.glob("sessions/*/groups.jsonl"):
                fingerprint(f)

    original_new, new_panel, _ = views["original"]
    example_cfg, example_panel, _ = views["example"]
    conditions = [("pilot12", PILOT, ("Base", *ARMS), old_panel, settings),
                  ("new8_original_base", EXAMPLE / "probe/original", ("Base",), new_panel, original_new),
                  ("new8_example_base", EXAMPLE / "probe/example", ("Base",), example_panel, example_cfg),
                  ("new8_original_training", EXAMPLE / "pilot/pilot_control", ("E0", "E4"), new_panel, original_new),
                  ("new8_example_training", example_run, ("E0", "E4"), new_panel, original_new)]
    crosscheck = EXAMPLE / "crosscheck12"
    if all((crosscheck / "evaluation" / a / "metrics.json").is_file() for a in ("E0", "E4")):
        conditions.append(("crosscheck12_example_training", crosscheck, ("E0", "E4"), old_panel, settings))
    else:
        result["excluded"].append("crosscheck12: incomplete E0/E4 pair; not pooled")
    saved = {}
    for label, run, arms, selected, cfg in conditions:
        result["evaluation"][label] = {}
        for arm in arms:
            weight = None if arm == "Base" else file_sha256(run / arm / "adapter/adapter_model.safetensors")
            if weight is not None:
                require(weight == read_json(run / arm / "status.json")["adapter_sha256"], "Adapter hash mismatch")
            rows = verify_evaluation(run, arm, selected, cfg, weight)
            new, changes = replay_evaluation(rows, original_val)
            saved[label, arm] = (rows, new, changes)
            result["evaluation"][label][arm] = evaluation_summary(rows, new, changes, settings["seed"])
            fingerprint(run / "evaluation" / arm / "predictions.jsonl")

    result["evaluation"]["pooled20_original_training"] = {}
    for arm in ("Base", "E0", "E4"):
        new_label = "new8_original_base" if arm == "Base" else "new8_original_training"
        triple = tuple(a + b for a, b in zip(saved["pilot12", arm], saved[new_label, arm], strict=True))
        result["evaluation"]["pooled20_original_training"][arm] = evaluation_summary(*triple, settings["seed"])

    result["counts"] = dict(
        distinct_evaluation_answers=sum(len(r["samples"]) for rows, _, _ in saved.values() for r in rows),
        historical_training_answers=sum(v["counts"]["samples"] for arms in result["training"].values() for v in arms.values()),
        historical_candidate_groups=sum(v["candidate_groups"] for arms in result["training"].values() for v in arms.values()))
    write_json(DEST, result)
    print(result["counts"])
    for arm, d in result["evaluation"]["pooled20_original_training"].items():
        print(f"{arm}: {d['v1']['correct']}/{d['v1']['answers']} -> {d['v2']['correct']}/{d['v2']['answers']} (same answers)")
    for label, arms in result["training"].items():
        for arm, d in arms.items():
            print(f"{label}/{arm}: mixed {d['group_status_v1'].get('mixed', 0)} -> {d['group_status_v2'].get('mixed', 0)} / {d['candidate_groups']}")
    print(DEST)


if __name__ == "__main__":
    main()
