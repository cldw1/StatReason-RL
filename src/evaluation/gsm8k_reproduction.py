"""Evaluate saved adapters independently; one record per question with eight sampled answers."""
import csv
import hashlib
import json
import time
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from peft import PeftModel
from transformers import set_seed

from src.data.gsm8k import extract_answer
from src.data.schema import question_key
from src.evaluation.storage import append_prediction, read_predictions
from src.rewards.reference_math import verify_boxed_completion
from src.training.gsm8k_reproduction import ARMS, checked_rows, load_base, prompt, snapshot
from src.utils.artifacts import file_sha256, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stable_hash(text):
    return hashlib.sha256(text.encode()).hexdigest()


def panel(s):
    train = {question_key(r["question"]) for r in checked_rows("rl", s)}
    if s["eval_split"] == "validation":
        rows = checked_rows("validation", s)
    else:
        from huggingface_hub import hf_hub_download
        import pyarrow.parquet as pq
        path = hf_hub_download("openai/gsm8k", "main/test-00000-of-00001.parquet",
                               repo_type="dataset", revision=s["data_revision"])
        raw = pq.read_table(path, columns=["question", "answer"]).to_pylist()
        if len(raw) != 1319:
            raise ValueError("Unexpected official GSM8K test size")
        rows = []
        for i, r in enumerate(raw):
            _, gold = extract_answer(r["answer"])
            rows.append(dict(id=f"gsm8k-test-{i:04d}", question=r["question"], answer=gold,
                             original_solution=r["answer"], absolute_tolerance=0., relative_tolerance=0.,
                             allow_percentage=False, answer_type="scalar"))
    eligible = [r for r in rows if question_key(r["question"]) not in train]
    eligible.sort(key=lambda r: stable_hash(f"{s['seed']}:{r['id']}"))
    return eligible[:s["eval_questions"]]


def pass_metrics(rows):
    if not rows or any(len(r["samples"]) != 8 for r in rows):
        raise ValueError("pass@8 requires eight completed draws for every question")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate question")
    correct = [sum(x["correct"] for x in r["samples"]) for r in rows]
    samples = [x for r in rows for x in r["samples"]]
    return dict(questions=len(rows), answers=len(samples), correct=sum(correct),
                pass_at_1=mean(c/8 for c in correct), pass_at_8=mean(c > 0 for c in correct),
                solved_at_8=sum(c > 0 for c in correct), truncated_rate=mean(x["truncated"] for x in samples),
                format_rate=mean(x["format_valid"] for x in samples),
                generated_tokens=sum(x["tokens"] for x in samples))


def evaluate(out, s, arm):
    dest = out / "evaluation" / arm
    dest.mkdir(exist_ok=True, parents=True)
    selected = panel(s)
    weights = None
    if arm != "Base":
        run = out / arm
        status = read_json(run / "status.json")
        weights = file_sha256(run / "adapter/adapter_model.safetensors")
        if weights != status["adapter_sha256"]:
            raise ValueError("Exported adapter hash mismatch")
    identity = dict(training_identity=file_sha256(out / "identity.json"), evaluator_sha256=file_sha256(__file__),
                    adapter=weights, ids=[r["id"] for r in selected],
                    panel_digest=stable_hash(json.dumps(selected, ensure_ascii=False, sort_keys=True)),
                    draws=8, max_tokens=s["max_tokens"], temperature=s["temperature"])
    manifest = dest / "identity.json"
    if manifest.exists() and read_json(manifest) != identity:
        raise ValueError("Evaluation identity mismatch")
    write_json(manifest, identity)
    predictions = dest / "predictions.jsonl"
    rows = read_predictions(predictions, repair_partial_last_line=True)
    if [r["id"] for r in rows] != identity["ids"][:len(rows)]:
        raise ValueError("Unexpected evaluation order")
    if rows:
        pass_metrics(rows)
        for row, record in zip(rows, selected):
            for sample in row["samples"]:
                v = verify_boxed_completion(sample["completion"], record, truncated=sample["truncated"])
                if (v.strict_correct, v.format_valid, v.reason) != (sample["correct"], sample["format_valid"], sample["reason"]):
                    raise ValueError("Saved GSM8K answer does not regrade")
    if len(rows) < len(selected):
        model, tok = load_base(snapshot(s))
        if arm != "Base":
            model = PeftModel.from_pretrained(model, str(out / arm / "adapter"), is_trainable=False)
        model.eval()
        with torch.inference_mode():
            for record in selected[len(rows):]:
                ids = tok.encode(prompt(tok, record, s["max_prompt_tokens"]), add_special_tokens=False, return_tensors="pt").cuda()
                samples = []
                start = time.perf_counter()
                for first in range(0, 8, s["eval_batch"]):
                    seed = int(stable_hash(f"{s['seed']}:{record['id']}:{first}")[:8], 16)
                    set_seed(seed)
                    batch = ids.repeat(min(s["eval_batch"], 8-first), 1)
                    generated = model.generate(input_ids=batch, attention_mask=torch.ones_like(batch),
                                               do_sample=True, temperature=s["temperature"], top_k=0, top_p=1.,
                                               min_p=0., repetition_penalty=1., max_new_tokens=s["max_tokens"],
                                               eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                                               use_cache=True)[:, batch.shape[1]:]
                    for seq in generated.tolist():
                        ended = tok.eos_token_id in seq
                        if ended:
                            seq = seq[:seq.index(tok.eos_token_id)+1]
                        text = tok.decode(seq, skip_special_tokens=True)
                        v = verify_boxed_completion(text, record, truncated=not ended)
                        samples.append(dict(completion=text, tokens=len(seq), correct=v.strict_correct,
                                            truncated=v.truncated, format_valid=v.format_valid, reason=v.reason))
                operations = record["original_solution"].count("<<")
                bucket = "0-2" if operations <= 2 else "3-4" if operations <= 4 else "5+"
                row = dict(id=record["id"], gold=record["answer"], question=record["question"], samples=samples,
                           reference_calculation_count=operations, difficulty_proxy=bucket,
                           seconds=time.perf_counter()-start)
                append_prediction(predictions, row)
                rows.append(row)
                print(f"{arm} {len(rows)}/{len(selected)} questions (8 draws each)", flush=True)
    write_json(dest / "metrics.json", dict(split=s["eval_split"], **pass_metrics(rows),
               by_reference_calculation_count={b: pass_metrics([r for r in rows if r["difficulty_proxy"] == b])
                                               for b in sorted({r["difficulty_proxy"] for r in rows})}))


def training_series(run):
    groups, metrics, all_groups = [], [], []
    # Discard replayed training history from curves, but count its real token cost.
    for session in sorted((run / "sessions").glob("*")):
        start = read_json(session / "resume.json")["step"]
        part = read_predictions(session / "groups.jsonl")
        all_groups.extend(part)
        groups = [r for r in groups if r["step"] < start] + part
        logged = read_predictions(session / "train_metrics.jsonl")
        metrics = [r for r in metrics if r["step"] <= start] + [r for r in logged if "entropy" in r and "loss" in r]
    return groups, metrics, all_groups


def paired_delta(a, b, seed):
    if len(a) < 2 or [r["id"] for r in a] != [r["id"] for r in b]:
        raise ValueError("Need identical paired panels with at least two questions")
    counts = lambda rows: np.array([sum(s["correct"] for s in r["samples"]) for r in rows])
    x, y = counts(a), counts(b)
    idx = np.random.default_rng(seed).integers(len(a), size=(10000, len(a)))
    results = {}
    for name, delta in [("pass_at_1", (y-x)/8), ("pass_at_8", (y>0).astype(int)-(x>0).astype(int))]:
        results[name] = {"delta_pp": 100*delta.mean(), "paired_bootstrap95_pp":
                         (100*np.quantile(delta[idx].mean(axis=1), [.025, .975])).tolist()}
    return results


def report(out, s):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if not any(out.glob("E*/status.json")) and not any(out.glob("evaluation/*/metrics.json")):
        raise ValueError("No measured results to plot")
    summaries, diagnostics = [], {}
    fig, axes = plt.subplots(3, 3, figsize=(13, 9), constrained_layout=True)
    ax = axes.ravel()
    fig.suptitle(f"GSM8K | {s['model'].split('/')[-1]} | {s['profile']} | seed {s['seed']}")
    fig2, scores_ax = plt.subplots(figsize=(7, 4), constrained_layout=True)
    for index, arm in enumerate(("Base", *ARMS)):
        row = dict(arm=arm)
        run = out / arm
        color = f"C{index}"
        if arm != "Base" and (run / "status.json").is_file():
            status = read_json(run / "status.json")
            groups, metrics, all_groups = training_series(run)
            sample = [v for g in groups for v in g["samples"]]
            accepted = [g for g in groups if g["accepted"]]
            row.update(steps=status["steps"], status=status["status"], changed_tensors=status["changed_tensors"],
                       peak_GiB=status["peak_allocated_bytes"]/2**30, candidate_groups=len(groups),
                       accepted_groups=len(accepted), total_returned_tokens=sum(g["generated_tokens"] for g in all_groups),
                       tokens_discarded_by_filter=sum(g["generated_tokens"] for g in all_groups if not g["accepted"]),
                       returned_generation_scoring_seconds=sum(g["generation_scoring_seconds"] for g in all_groups),
                       last_session_seconds=status["session_seconds"])
            row["logged_optimizer_step_seconds"] = sum(
                m["step_seconds"] for f in (run / "sessions").glob("*/train_metrics.jsonl")
                for m in read_predictions(f) if m.get("event") == "optimizer_step")
            if groups:
                row.update(candidate_zero_variance=mean(not g["mixed"] for g in groups),
                           candidate_effective=mean(g["mixed"] for g in groups),
                           accepted_effective=mean(g["mixed"] for g in accepted) if accepted else None,
                           mean_shaped_reward=mean(x["reward"] for x in sample),
                           truncation=mean(x["truncated"] for x in sample), mean_length=mean(x["length"] for x in sample))
                # One accepted rollout drives 'reuse' optimizer steps in this recipe.
                mixed = [g for g in accepted if g["mixed"]]
                row["steps_to_25_mixed_groups"] = mixed[24]["step"] + s["reuse"] if len(mixed) >= 25 else None
            diagnostics[arm] = {}
            for first, last in [(1,50), (51,100), (101,150), (151,200)]:
                points = [m for m in metrics if first <= m["step"] <= last]
                if len(points) == last-first+1:
                    diagnostics[arm][f"steps_{first}_{last}"] = {
                        k: mean(m[k] for m in points) for k in ("entropy","kl","clip_ratio/high_mean","clip_ratio/low_mean")}
            for k, field in enumerate(["entropy", "kl", "clip_ratio/high_mean", "clip_ratio/low_mean"]):
                ax[k].plot([m["step"] for m in metrics], [m[field] for m in metrics], ".-", label=arm, color=color, alpha=.8)
            steps = sorted({g["step"] for g in groups})
            for step in steps:
                batch = [g for g in groups if g["step"] == step]
                vals = [x for g in batch for x in g["samples"]]
                group_vals = [mean(g["mixed"] for g in batch), mean(x["reward"] for x in vals),
                              mean(x["length"] for x in vals), mean(x["truncated"] for x in vals)]
                for k, v in enumerate(group_vals, 4):
                    ax[k].scatter(step, v, s=13, color=color, alpha=.65)
            ax[8].bar(arm, row["total_returned_tokens"], color=color)
        score = out / "evaluation" / arm / "metrics.json"
        if score.is_file():
            m = read_json(score)
            row.update({k: m[k] for k in ("questions", "pass_at_1", "pass_at_8", "split")})
            scores_ax.bar(index-.18, m["pass_at_1"], .36, color="steelblue", label="pass@1" if index==0 else None)
            scores_ax.bar(index+.18, m["pass_at_8"], .36, color="darkorange", label="pass@8" if index==0 else None)
        if len(row) > 1:
            summaries.append(row)
    for axis, title in zip(ax, ["Entropy (nats, temperature-scaled)", "KL to frozen initializer",
                                "Upper effective clip fraction", "Lower effective clip fraction",
                                "Mixed fraction (all candidates)", "Shaped reward (all candidates)",
                                "Mean completion tokens", "Truncated fraction", "Returned training tokens"], strict=True):
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("optimizer step" if axis != ax[8] else "arm")
        axis.grid(axis="y", alpha=.2)
    if ax[0].lines:
        ax[0].legend(fontsize=8)
    fig.savefig(out / "training.png", dpi=155)
    plt.close(fig)
    scores_ax.set(xticks=range(6), xticklabels=["Base", *ARMS], ylim=(0, 1.06), ylabel="Fraction",
                  title=f"{s['profile']} | {s['eval_split']} | {s['eval_questions']} questions x 8 samples")
    if scores_ax.containers:
        scores_ax.legend()
        fig2.savefig(out / "pass_at_k.png", dpi=155)
    plt.close(fig2)
    if summaries:
        with (out / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in summaries for k in r)))
            writer.writeheader()
            writer.writerows(summaries)
    result = dict(profile=s["profile"], rows=summaries, fixed_windows=diagnostics)
    by_arm = {r["arm"]: r for r in summaries}
    if all(by_arm.get(a, {}).get("questions", 0) >= 2 and by_arm[a].get("steps") == s["steps"] for a in ("E0","E4")):
        result["E4_minus_E0"] = paired_delta(*(read_predictions(out/"evaluation"/a/"predictions.jsonl")
                                               for a in ("E0","E4")), seed=s["seed"])
    write_json(out / "results.json", result)
    print(out / "results.json")
