"""Compare a judge-aligned instruction with the exact first pilot batch on the same validation questions."""
import argparse
import json
import os
import time
from importlib.metadata import version
from pathlib import Path

from _bootstrap import PROJECT_ROOT
import torch
from filelock import FileLock
from transformers import set_seed

from src.evaluation.grpo_zero_prompt import explicit_prompt, grade, paired_accuracy, summarize
from src.evaluation.gsm8k_reproduction import panel, read_json, stable_hash
from src.evaluation.storage import append_prediction, read_predictions
from src.training.gsm8k_reproduction import ARMS, load_base, read_settings, snapshot
from src.utils.artifacts import file_sha256, write_json


def check(condition, message):
    if not condition:
        raise ValueError(message)


def regrade(row, record, expected_draws):
    check((row["id"], row["question"], row["gold"]) == (record["id"], record["question"], record["answer"]),
          "Question or gold changed")
    check(len(row["samples"]) == expected_draws, "Incomplete sample group")
    for s in row["samples"]:
        verdict = grade(s["completion"], record, s["truncated"])
        check(all(s[k] == v for k, v in verdict.items() if k in s), "Saved answer does not regrade")
        s.update(verdict)


def generate(model, tok, record, cfg, seed):
    text = explicit_prompt(tok, record, cfg["max_prompt_tokens"])
    ids = tok.encode(text, add_special_tokens=False, return_tensors="pt").to(model.device)
    batch = ids.repeat(cfg["eval_batch"], 1)
    set_seed(seed)
    with torch.inference_mode():
        generated = model.generate(input_ids=batch, attention_mask=torch.ones_like(batch),
                                   do_sample=True, temperature=cfg["temperature"], top_p=1., top_k=0,
                                   min_p=0., repetition_penalty=1., max_new_tokens=cfg["max_tokens"],
                                   eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
                                   use_cache=True)[:, batch.shape[1]:]
    samples = []
    for seq in generated.tolist():
        ended = tok.eos_token_id in seq
        if ended:
            seq = seq[:seq.index(tok.eos_token_id) + 1]
        completion = tok.decode(seq, skip_special_tokens=True)
        samples.append(dict(completion=completion, tokens=len(seq), **grade(completion, record, not ended)))
    return samples


def run(arm, out):
    pilot = Path("outputs/gsm8k_reproduction/pilot")
    historical = pilot / "evaluation" / arm
    cfg = read_settings("pilot")
    draws = cfg["eval_batch"]
    src = read_json(pilot / "identity.json")
    check(cfg == src["settings"] and all(file_sha256(p) == h for p, h in src["files"].items())
          and all(version(k) == v for k, v in src["versions"].items()), "Pilot source/settings/version mismatch")
    selected = panel(cfg)
    evaluation = read_json(historical / "identity.json")
    weights = None if arm == "Base" else file_sha256(pilot / arm / "adapter/adapter_model.safetensors")
    check(evaluation["adapter"] == weights and evaluation["draws"] == 8 and draws == 4
          and evaluation["temperature"] == cfg["temperature"] and evaluation["max_tokens"] == cfg["max_tokens"]
          and evaluation["training_identity"] == file_sha256(pilot / "identity.json")
          and evaluation["evaluator_sha256"] == file_sha256("src/evaluation/gsm8k_reproduction.py")
          and evaluation["panel_digest"] == stable_hash(json.dumps(selected, ensure_ascii=False, sort_keys=True))
          and evaluation["ids"] == [r["id"] for r in selected], "Archived paired control mismatch")
    records = read_predictions(historical / "predictions.jsonl")
    control = []
    for row, record in zip(records, selected, strict=True):
        regrade(row, record, 8)
        control.append(dict(id=row["id"], samples=row["samples"][:draws]))
    manifest = dict(arm=arm, pilot_manifest=file_sha256(historical / "identity.json"),
                    control_sha256=file_sha256(historical / "predictions.jsonl"), ids=evaluation["ids"],
                    paired_draws=draws, batches_per_question=1, split="validation",
                    probe_sha256=file_sha256(__file__), prompt_and_scoring_sha256=file_sha256("src/evaluation/grpo_zero_prompt.py"))
    if (out / "identity.json").exists():
        check(manifest == read_json(out / "identity.json"), "Probe identity changed. Select a new output directory.")
    write_json(out / "identity.json", manifest)
    pred = out / "predictions.jsonl"
    rows = read_predictions(pred, repair_partial_last_line=True)
    check([r["id"] for r in rows] == manifest["ids"][:len(rows)], "Unexpected saved probe question IDs")
    for row, record in zip(rows, selected):
        regrade(row, record, draws)
    if len(rows) < len(selected):
        path = snapshot(cfg)
        check(file_sha256(path / "model.safetensors") == "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
              "Unexpected base model weights")
        model, tok = load_base(path)
        if arm != "Base":
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(pilot / arm / "adapter"), is_trainable=False)
        model.eval()
        for record in selected[len(rows):]:
            started = time.perf_counter()
            seed = int(stable_hash(f"{cfg['seed']}:{record['id']}:0")[:8], 16)
            samples = generate(model, tok, record, cfg, seed)
            row = dict(id=record["id"], question=record["question"], gold=record["answer"],
                       samples=samples, seed=seed, seconds=time.perf_counter() - started)
            append_prediction(pred, row)
            rows.append(row)
            print(f"{arm} {len(rows)}/{len(selected)} validation questions", flush=True)
    result = dict(arm=arm, scope="paired pilot validation, inference only, first 4 draws per question",
                  control=summarize(control, draws), explicit=summarize(rows, draws),
                  strict_accuracy_difference=paired_accuracy(control, rows, cfg["seed"]),
                  candidate_generation_seconds=sum(r["seconds"] for r in rows))
    write_json(out / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT)
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--arm", choices=("Base", *ARMS), default="Base")
    cli.add_argument("--output", type=Path, default=Path("outputs/grpo_zero_prompt_v1"))
    args = cli.parse_args()
    dest = args.output / args.arm
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(str(dest / ".run.lock"), timeout=0):
        run(args.arm, dest)
