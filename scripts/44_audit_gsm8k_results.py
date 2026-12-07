"""Audit completed GSM8K ablations from saved answers and training records."""
import argparse
from collections import Counter
from importlib.metadata import version
import math
import os
from pathlib import Path
from statistics import mean

from _bootstrap import PROJECT_ROOT

from src.evaluation.gsm8k_reproduction import (panel, paired_delta, pass_metrics, read_json,
                                               stable_hash, training_series)
from src.evaluation.storage import read_predictions
from src.evaluation.answer_diagnostics import _latex_scalar
from src.rewards.numeric import NumericParseError, verify_completion
from src.rewards.reference_math import verify_boxed_completion
from src.third_party.datawhale_dapo import extract_last_boxed, soft_overlong_penalty
from src.training.gsm8k_reproduction import ARMS, ABLATIONS, checked_rows, read_settings
from src.training.group_rewards import relative_advantages
from src.utils.artifacts import file_sha256, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def boxed_value_diagnostic(sample, record):
    """Count correct boxed scalars rejected by the terminal-answer requirement."""
    if sample["reason"] != "nonterminal_or_incomplete_boxed_answer":
        return False
    raw = extract_last_boxed(sample["completion"])
    if raw is None:
        return False
    try:
        scalar = _latex_scalar(raw)
    except NumericParseError:
        return False
    # This is a diagnostic of a scalar, not a new correctness or training score.
    return verify_completion("FINAL_ANSWER: " + scalar, record).strict_correct


def audit_training(run, settings, arm, records):
    status = read_json(run / "status.json")
    recipe = read_json(run / "recipe.json")
    loss, upper, dynamic, shaping = ABLATIONS[arm]
    require(recipe["settings"] == settings and
            (recipe["loss"], recipe["high"], recipe["dynamic"], recipe["shaping"]) ==
            (loss, upper, dynamic, shaping), "Unexpected training recipe")
    require(status["exported_weights_verified"] and status["steps"] > 0
            and status["changed_tensors"] > 0, "No verified model update")
    require(file_sha256(run / "adapter/adapter_model.safetensors") == status["adapter_sha256"],
            "Adapter identity changed")
    groups, metrics, all_groups = training_series(run)
    accepted = [g for g in groups if g["accepted"]]
    require([r["step"] for r in metrics] == list(range(1, status["steps"] + 1)), "Incomplete optimizer trace")
    require([g["step"] for g in accepted] == list(range(0, status["steps"], settings["reuse"])),
            "Accepted rollout/update schedule mismatch")
    for g in all_groups:
        record = records[g["id"]]
        require(len(g["samples"]) == settings["group_size"], "Incomplete group")
        raw, shaped = [], []
        for x in g["samples"]:
            v = verify_boxed_completion(x["completion"], record, truncated=x["truncated"])
            require((v.strict_correct, v.format_valid, v.reason) == (x["strict"], x["format_valid"], x["reason"]),
                    "Saved training reward does not regrade")
            penalty = soft_overlong_penalty(x["length"], max_tokens=settings["max_tokens"],
                                          overlong_cache=settings["soft_buffer"]) if shaping else 0.
            require(x["id"] == g["id"] and math.isclose(x["penalty"], penalty)
                    and math.isclose(x["reward"], float(v.strict_correct) + penalty), "Shaped reward mismatch")
            raw.append(int(v.strict_correct))
            shaped.append(x["reward"])
        mixed = min(raw) != max(raw)
        require((g["mixed"], g["all_correct"], g["all_wrong"], g["accepted"]) ==
                (mixed, all(raw), not any(raw), mixed or not dynamic), "Dynamic sampling decision mismatch")
        require(sum(x["length"] for x in g["samples"]) == g["generated_tokens"], "Token count mismatch")
        expected = relative_advantages(shaped)["advantages"]
        require(all(math.isclose(x, y, abs_tol=1e-6) for x, y in zip(expected, g["advantages"], strict=True)),
                "Group advantage mismatch")
    require(all(math.isfinite(m[k]) for m in metrics for k in
                ("loss", "entropy", "kl", "grad_norm", "clip_ratio/high_mean", "clip_ratio/low_mean")),
            "Nonfinite training diagnostics")
    samples = [x for g in groups for x in g["samples"]]
    accepted_samples = [x for g in accepted for x in g["samples"]]
    effective = [g for g in accepted if g["mixed"]]
    returned_tokens = sum(g["generated_tokens"] for g in all_groups)
    windows = []
    width = 5 if settings["profile"] == "pilot" else 50
    for index in range(0, len(metrics), width):
        subset = metrics[index:index+width]
        windows.append(dict(first=subset[0]["step"], last=subset[-1]["step"],
                            entropy=mean(m["entropy"] for m in subset), kl=mean(m["kl"] for m in subset)))
    return dict(steps=status["steps"], status=status["status"], changed_tensors=status["changed_tensors"],
                initial_adapter_digest=status["initial_adapter_digest"], adapter_sha256=status["adapter_sha256"],
                candidate_groups=len(groups), accepted_groups=len(accepted),
                all_correct_groups=sum(g["all_correct"] for g in groups), all_wrong_groups=sum(g["all_wrong"] for g in groups),
                mixed_groups=len(effective), candidate_mixed_rate=mean(g["mixed"] for g in groups),
                accepted_mixed_rate=mean(g["mixed"] for g in accepted),
                accepted_raw_reward=mean(x["strict"] for x in accepted_samples),
                accepted_mean_length=mean(x["length"] for x in accepted_samples),
                accepted_truncated_rate=mean(x["truncated"] for x in accepted_samples),
                returned_tokens=returned_tokens, discarded_tokens=sum(g["generated_tokens"] for g in all_groups if not g["accepted"]),
                tokens_per_accepted_mixed_group=returned_tokens/len(effective) if effective else None,
                penalized_samples=sum(x["penalty"] < 0 for x in samples), candidate_samples=len(samples),
                mean_penalty=mean(x["penalty"] for x in samples),
                entropy_windows=windows, mean_entropy=mean(m["entropy"] for m in metrics),
                mean_kl=mean(m["kl"] for m in metrics),
                clip_sides={side: dict(nonzero_steps=sum(m[f"clip_ratio/{side}_mean"] > 0 for m in metrics),
                                      mean_fraction=mean(m[f"clip_ratio/{side}_mean"] for m in metrics),
                                      max_logged_fraction=max(m[f"clip_ratio/{side}_mean"] for m in metrics))
                            for side in ("low", "high")},
                session_seconds=status["session_seconds"], peak_GiB=status["peak_allocated_bytes"]/2**30)


def main():
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=["pilot", "formal"], default="pilot")
    args=parser.parse_args()
    settings = read_settings(args.profile)
    out = Path("outputs/gsm8k_reproduction") / args.profile
    identity = read_json(out / "identity.json")
    require(settings == identity["settings"], "Experiment settings changed")
    require(all(file_sha256(k) == v for k, v in identity["files"].items()), "Training source changed")
    require(all(version(k) == v for k, v in identity["versions"].items()), "Dependency identity changed")
    train = {r["id"]:r for r in checked_rows("rl", settings)}
    selected = panel(settings)
    import json
    panel_digest = stable_hash(json.dumps(selected, ensure_ascii=False, sort_keys=True))
    training = {arm:audit_training(out/arm, settings, arm, train) for arm in ARMS}
    require(len({r["initial_adapter_digest"] for r in training.values()}) == 1, "Different initial LoRA weights")
    predictions, evaluation = {}, {}
    for arm in ("Base", *ARMS):
        dest = out / "evaluation" / arm
        manifest = read_json(dest / "identity.json")
        require(manifest["training_identity"] == file_sha256(out/"identity.json"), "Evaluation training identity changed")
        require(manifest["evaluator_sha256"] == file_sha256("src/evaluation/gsm8k_reproduction.py")
                and manifest["panel_digest"] == panel_digest, "Evaluation source or panel changed")
        require(manifest["adapter"] == (None if arm=="Base" else training[arm]["adapter_sha256"]), "Evaluated wrong weights")
        rows = read_predictions(dest/"predictions.jsonl")
        require([r["id"] for r in rows] == [r["id"] for r in selected] == manifest["ids"], "Evaluation panel mismatch")
        rejected = 0
        for row, record in zip(rows, selected, strict=True):
            require(row["question"] == record["question"] and row["gold"] == record["answer"], "Question/gold mismatch")
            for x in row["samples"]:
                v = verify_boxed_completion(x["completion"], record, truncated=x["truncated"])
                require((v.strict_correct, v.format_valid, v.reason) == (x["correct"], x["format_valid"], x["reason"]),
                        "Saved evaluation answer does not regrade")
                rejected += boxed_value_diagnostic(x, record)
        score = pass_metrics(rows)
        saved = read_json(dest/"metrics.json")
        require(all(saved[k] == value for k, value in score.items()), "Evaluation summary mismatch")
        evaluation[arm] = dict(**score, seconds=sum(r["seconds"] for r in rows),
                               reasons=dict(Counter(x["reason"] for r in rows for x in r["samples"])),
                               rejected_correct_boxed_scalar=rejected,
                               by_reference_calculation_count=saved["by_reference_calculation_count"])
        predictions[arm] = rows
    paired = {f"{arm}_minus_Base":paired_delta(predictions["Base"], predictions[arm], settings["seed"])
              for arm in ARMS}
    if training["E4"]["steps"] == training["E0"]["steps"]:
        paired["E4_minus_E0"] = paired_delta(predictions["E0"], predictions["E4"], settings["seed"])
    result = dict(settings=settings, training=training, evaluation=evaluation, paired=paired,
                  scope="saved answer regrading, adapter hashes and logged training evidence; single training seed",
                  diagnostic_note="Rejected correct boxed scalar ignores trailing prose; not an alternative accuracy score")
    dest = Path("reports/gsm8k_reproduction") / f"{args.profile}_audit.json"
    write_json(dest, result)
    print(f"Verified {sum(r['steps'] for r in training.values())} optimizer steps, "
          f"{sum(r['answers'] for r in evaluation.values())} evaluation answers: {dest}")


if __name__ == "__main__":
    main()
