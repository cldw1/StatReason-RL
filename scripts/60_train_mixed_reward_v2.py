"""One-variable GRPO reward ablation: same 50 updates, schedule and decoding."""
import argparse
from collections import Counter
import hashlib
from importlib import import_module
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import PROJECT_ROOT
from src.evaluation.storage import append_prediction, read_predictions
from src.rewards.mixed_math_bridge import MathBridge
from src.utils.artifacts import create_run_dir, file_sha256, write_json

mid = import_module("58_train_mixed_mid")
dapo = import_module("59_run_mixed_dapo_budget")
ROOT = PROJECT_ROOT / "outputs/mixed_reward_v2_v1"
LABEL = "GRPO_V2"
require = mid.require
stable = import_module("56_prepare_mixed_pool").stable_file


def prepare():
    old = mid.prepare()
    previous = mid.read(mid.ROOT / "status.json")
    result = mid.read(mid.ROOT / "results.json")
    require(previous == result["training"] and previous["gate"] == "mid_pass" and previous["steps"] == 50,
            "Baseline is incomplete")
    require(all(previous[k] == v for k, v in mid.audit_rollouts(old).items()), "Baseline trace changed")
    require(file_sha256(mid.ROOT / "adapter/adapter_model.safetensors") == previous["adapter_sha256"], "Baseline adapter changed")
    comparison = mid.read(dapo.ROOT / "results.json")
    require(comparison["training"]["DAPO"] == mid.read(dapo.ROOT / "status.json"), "DAPO status changed")
    archives = {}
    for label, root in (("Base", mid.ROOT), ("GRPO", mid.ROOT), ("DAPO", dapo.ROOT)):
        path = root / "evaluation" / label / "predictions.jsonl"
        rows = read_predictions(path)
        require([r["id"] for r in rows] == [r["id"] for r in old["development"]] and all(len(r["samples"]) == 4 for r in rows), "Archived panel differs")
        for domain in ("all", "gsm8k", "math"):
            require(mid.metrics([r for r in rows if domain == "all" or r["domain"] == domain]) == comparison["development"][domain][label], "Archived metric differs")
        archives[label] = dict(path=str(path), sha256=file_sha256(path))
    design = dict(settings=dict(old["settings"], profile="mixed_reward_v2_v1"),
                  schedule=old["schedule"], development=old["development"], math_packages=old["math_packages"],
                  baseline_design_sha256=file_sha256(mid.ROOT / "design.json"), baseline_results_sha256=file_sha256(mid.ROOT / "results.json"),
                  dapo_results_sha256=file_sha256(dapo.ROOT / "results.json"), archives=archives,
                  source_hashes={p: file_sha256(PROJECT_ROOT / p) for p in ("scripts/60_train_mixed_reward_v2.py", "src/training/mixed_reward_v2.py")},
                  treatment="Only GSM8K binary reward changes V1->V2; MATH symbolic and GRPO unchanged; match updates, report actual tokens")
    stable(ROOT / "design.json", design)
    return design


def audit(design):
    from src.training.group_rewards import relative_advantages
    rows, trace = [], []
    for session in sorted((ROOT / "sessions").glob("*")):
        start = mid.read(session / "resume.json")["step"]
        rows = [r for r in rows if r["step"] < start] + read_predictions(session / "multi_groups.jsonl")
        trace = [r for r in trace if r["step"] <= start] + [r for r in read_predictions(session / "train_metrics.jsonl") if "loss" in r and "entropy" in r]
    require([r["step"] for r in rows] == list(range(0, 50, 2)) and [r["step"] for r in trace] == list(range(1, 51)), "Incomplete GRPO trace")
    require(all(math.isfinite(r[k]) for r in trace for k in ("loss", "entropy", "kl", "grad_norm")), "Nonfinite training trace")
    stats = {k: Counter() for k in ("gsm8k", "math")}
    for i, row in enumerate(rows):
        groups = row["groups"]
        require(len(groups) == 6 and row["questions"] == 6 and [g["id"] for g in groups] == [r["id"] for r in design["schedule"][i*6:(i+1)*6]], "Schedule differs")
        require(row["generated_tokens"] == sum(g["generated_tokens"] for g in groups), "Token total differs")
        for g in groups:
            samples = g["samples"]
            raw = [s["reward"] for s in samples]
            require(len(raw) == 4 and all(s["id"] == g["id"] and s["domain"] == g["domain"] and s["reward"] == float(mid.primary(s)) == float(s["correct"]) for s in samples), "Reward or identity differs")
            require(g["generated_tokens"] == sum(s["length"] for s in samples) and g["mixed"] == (min(raw) != max(raw)), "Group accounting differs")
            require(all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(g["advantages"], relative_advantages(raw)["advantages"], strict=True)), "Advantage differs")
            c = stats[g["domain"]]
            c.update(groups=1, answers=4, mixed=int(g["mixed"]), correct=int(sum(raw)), truncated=sum(s["truncated"] for s in samples), generated_tokens=g["generated_tokens"])
            if g["domain"] == "gsm8k":
                v1 = sum(s["v1_correct"] for s in samples)
                c.update(v1_correct=v1, v1_mixed=int(0 < v1 < 4), recovered=sum(s["v2_correct"] and not s["v1_correct"] for s in samples))
    return dict(rollouts=len(rows), questions=150, answers=600, mixed_groups=sum(c["mixed"] for c in stats.values()),
                generated_tokens=sum(r["generated_tokens"] for r in rows), by_domain={k: dict(v) for k, v in stats.items()})


def train(design):
    import torch
    from datasets import Dataset
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig
    from src.models.lora import attach_lora, capture_trainable, tensor_sha256
    from src.training.callbacks import LocalTrainingCallback
    from src.training.gsm8k_reproduction import load_base, prompt
    from src.training.mixed_group_grpo import MixedGroupTrainer
    from src.training.mixed_reward_v2 import MixedRewardV2

    status_path = ROOT / "status.json"
    if status_path.is_file():
        status = mid.read(status_path)
        require(status["gate"] == "comparison_ready" and status["steps"] == 50 and file_sha256(ROOT / "adapter/adapter_model.safetensors") == status["adapter_sha256"], "Existing result changed")
        return
    s = design["settings"]
    path = mid.verified_model_path(s)
    set_seed(s["seed"])
    model, tok = load_base(path)
    model = attach_lora(model, s["lora"])
    model.enable_input_require_grads()
    initial = capture_trainable(model)
    digest = hashlib.sha256("".join(tensor_sha256(v) for v in initial.values()).encode()).hexdigest()
    require(digest == mid.read(mid.ROOT / "status.json")["initial_adapter_digest"], "Baseline initialization differs")
    data = Dataset.from_list([dict(record_id=r["id"], prompt=prompt(tok, r, 1024)) for r in design["schedule"]])
    args = GRPOConfig(output_dir=str(ROOT / "checkpoints"), per_device_train_batch_size=1,
        gradient_accumulation_steps=24, steps_per_generation=24, num_generations=4, num_iterations=2,
        epsilon=.2, epsilon_high=.2, loss_type="grpo", beta=s["beta"], scale_rewards="group",
        importance_sampling_level="token", mask_truncated_completions=False, max_prompt_length=1024, max_completion_length=1024,
        temperature=s["temperature"], top_p=1., top_k=0, min_p=0., repetition_penalty=1.,
        generation_kwargs={"eos_token_id": tok.eos_token_id, "use_cache": True}, shuffle_dataset=False,
        max_steps=50, save_steps=10, save_total_limit=2, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False}, learning_rate=s["learning_rate"], lr_scheduler_type="constant",
        optim="adamw_torch", weight_decay=0., seed=s["seed"], data_seed=s["seed"], disable_dropout=True, logging_steps=1,
        logging_nan_inf_filter=False, report_to=[], disable_tqdm=True, remove_unused_columns=False)
    ckpt = ROOT / "checkpoints"
    last = get_last_checkpoint(str(ckpt)) if ckpt.is_dir() else None
    start = mid.read(Path(last) / "trainer_state.json")["global_step"] if last else 0
    require(0 <= start <= 50 and start % 2 == 0, "Invalid checkpoint boundary")
    session = create_run_dir(ROOT / "sessions", "train")
    write_json(session / "resume.json", dict(step=start, checkpoint=last))
    with MathBridge(mid.PY, mid.WORKER, design["math_packages"]) as bridge:
        scorer = MixedRewardV2({r["id"]: r for r in design["schedule"]}, tok.eos_token_id, bridge)
        trainer = MixedGroupTrainer(model=model, args=args, settings=s, arm="E0", session=session, train_dataset=data,
            processing_class=tok, reward_funcs=scorer, callbacks=[LocalTrainingCallback(session, float("inf"))])
        write_json(ROOT / "recipe.json", dict(settings=s, trl=trainer.args.to_dict()))
        torch.cuda.reset_peak_memory_stats()
        began = time.perf_counter()
        if start < 50:
            trainer.train(resume_from_checkpoint=last)
        else:
            trainer._load_from_checkpoint(last)
            trainer.state.global_step = start
        require(trainer.state.global_step == 50, "Training incomplete")
    summary = audit(design)
    deltas = [(p.detach().cpu() - initial[n]).abs().max().item() for n, p in model.named_parameters() if n in initial]
    require(bool(deltas) and all(math.isfinite(d) for d in deltas) and any(d > 0 for d in deltas), "No finite LoRA update")
    dest = ROOT / "adapter"
    model.save_pretrained(dest, save_embedding_layers=False)
    saved, live = load_peft_weights(str(dest), device="cpu"), get_peft_model_state_dict(model)
    require(saved.keys() == live.keys() and all(torch.equal(saved[k], live[k].detach().cpu()) for k in saved), "Adapter export differs")
    status = dict(**summary, steps=50, changed_tensors=sum(d > 0 for d in deltas), initial_adapter_digest=digest,
                  adapter_sha256=file_sha256(dest / "adapter_model.safetensors"), peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  last_session_seconds=time.perf_counter()-began, gate="comparison_ready")
    write_json(status_path, status)
    print(json.dumps(status, indent=2), flush=True)


def evaluate(design):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base, prompt
    from src.training.mixed_group_grpo import MixedReward
    status = mid.read(ROOT / "status.json")
    require(status["gate"] == "comparison_ready" and file_sha256(ROOT / "adapter/adapter_model.safetensors") == status["adapter_sha256"], "No valid adapter")
    dest = ROOT / "evaluation" / LABEL
    dest.mkdir(parents=True, exist_ok=True)
    stable(dest / "identity.json", dict(design_sha256=file_sha256(ROOT / "design.json"), adapter_sha256=status["adapter_sha256"], draws=4, policy=LABEL))
    path = dest / "predictions.jsonl"
    rows = read_predictions(path, repair_partial_last_line=True)
    panel = design["development"]
    require([r["id"] for r in rows] == [r["id"] for r in panel[:len(rows)]] and all(len(r["samples"]) == 4 for r in rows), "Invalid saved predictions")
    if len(rows) == len(panel):
        return
    s = design["settings"]
    model, tok = load_base(mid.verified_model_path(s))
    model = PeftModel.from_pretrained(model, str(ROOT / "adapter"), is_trainable=False)
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with MathBridge(mid.PY, mid.WORKER, design["math_packages"]) as bridge, torch.inference_mode():
        scorer = MixedReward({r["id"]: r for r in panel}, tok.eos_token_id, bridge)
        for r in panel[len(rows):]:
            began = time.perf_counter()
            set_seed(int(hashlib.sha256(f"{s['seed']}:{r['id']}:0".encode()).hexdigest()[:8], 16))
            ids = tok.encode(prompt(tok, r, 1024), add_special_tokens=False, return_tensors="pt").cuda().repeat(4, 1)
            generated = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=True, temperature=s["temperature"], top_p=1., top_k=0, min_p=0., repetition_penalty=1., max_new_tokens=1024, eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id, use_cache=True)[:, ids.shape[1]:]
            sequences = [seq[:seq.index(tok.eos_token_id)+1] if tok.eos_token_id in seq else seq for seq in generated.tolist()]
            scorer([tok.decode(seq, skip_special_tokens=True) for seq in sequences], sequences, [r["id"]]*4)
            append_prediction(path, dict(id=r["id"], domain=r["domain"], eos_token_id=tok.eos_token_id, samples=[dict(sample, token_ids=seq) for sample, seq in zip(scorer.samples, sequences, strict=True)], seconds=time.perf_counter()-began, peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r)
            print(f"{LABEL}: {len(rows)}/{len(panel)}", flush=True)


def report(design):
    import numpy as np
    from src.training.mixed_group_grpo import MixedReward
    status = mid.read(ROOT / "status.json")
    require(status["gate"] == "comparison_ready" and all(status[k] == v for k, v in audit(design).items()), "Training audit differs")
    policies = {}
    for label, archive in design["archives"].items():
        path = Path(archive["path"])
        require(file_sha256(path) == archive["sha256"], "Archived prediction changed")
        policies[label] = read_predictions(path)
    dest = ROOT / "evaluation" / LABEL
    require(mid.read(dest / "identity.json") == dict(design_sha256=file_sha256(ROOT / "design.json"), adapter_sha256=status["adapter_sha256"], draws=4, policy=LABEL), "Evaluation identity differs")
    rows = read_predictions(dest / "predictions.jsonl")
    panel = design["development"]
    require([r["id"] for r in rows] == [r["id"] for r in panel], "Evaluation incomplete")
    with MathBridge(mid.PY, mid.WORKER, design["math_packages"]) as bridge:
        records = {r["id"]: r for r in panel}
        for r in rows:
            require(len(r["samples"]) == 4, "Incomplete draws")
            scorer = MixedReward(records, r["eos_token_id"], bridge)
            scorer([s["completion"] for s in r["samples"]], [s["token_ids"] for s in r["samples"]], [r["id"]]*4)
            require(all(all(a[k] == v for k, v in b.items()) for a, b in zip(r["samples"], scorer.samples, strict=True)), "Regrade differs")
    policies[LABEL] = rows
    summaries, paired = {}, {}
    for domain in ("all", "gsm8k", "math"):
        subset = {k: [r for r in rows if domain == "all" or r["domain"] == domain] for k, rows in policies.items()}
        summaries[domain] = {k: mid.metrics(rows) for k, rows in subset.items()}
        paired[domain] = {}
        for ref in ("Base", "GRPO"):
            a, b = (np.array([sum(mid.primary(s) for s in r["samples"]) for r in subset[k]]) for k in (ref, LABEL))
            ids = np.random.default_rng(design["settings"]["seed"]).integers(len(a), size=(10000, len(a)))
            paired[domain][LABEL+"_minus_"+ref] = {name: dict(delta_pp=float(100*d.mean()), paired_bootstrap95_pp=(100*np.quantile(d[ids].mean(axis=1), [.025, .975])).tolist()) for name, d in (("pass_at_1", (b-a)/4), ("pass_at_4", (b>0).astype(int)-(a>0).astype(int)))}
    write_json(ROOT / "results.json", dict(training=status, development=summaries, paired=paired, comparison="Equal 50 updates against GRPO, not equal token cap; same 53 development questions, one seed"))
    print(json.dumps(dict(development=summaries, paired=paired), indent=2), flush=True)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "train", "evaluate", "report", "run"))
    action = parser.parse_args().action
    design = prepare()
    if action == "plan":
        print(json.dumps(dict(updates=50, questions=150, responses=600, dev_questions=53, draws=4, treatment=design["treatment"]), indent=2))
    elif action == "run":
        for stage in ("train", "evaluate", "report"):
            subprocess.run([sys.executable, str(Path(__file__).resolve()), stage], check=True)
    else:
        from filelock import FileLock
        with FileLock(str(ROOT / ".run.lock"), timeout=0):
            {"train": train, "evaluate": evaluate, "report": report}[action](design)
