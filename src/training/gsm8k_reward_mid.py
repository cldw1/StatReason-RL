"""Isolated GRPO V1/V2 control: reuse the frozen GSMTrainer, not its scorer.

The historical training module is hash-pinned by prior experiments. This
new entry leaves it unchanged and keeps the two new arms identical except
for which verified binary reward drives the native TRL update.
"""
import hashlib
import json
from pathlib import Path
import time

import torch
from datasets import Dataset
from transformers import set_seed
from trl import GRPOConfig

from src.models.lora import attach_lora, capture_trainable, tensor_sha256
from src.rewards.reference_math import PROTOCOL as V1
from src.rewards.reference_math_v2 import PROTOCOL as V2, assess_boxed_completion_v2
from src.training.callbacks import LocalTrainingCallback
from src.training.gsm8k_reproduction import GSMTrainer, checked_rows, load_base, prompt
from src.utils.artifacts import create_run_dir, file_sha256, write_json


class VersionedBoxedReward:
    __name__ = "versioned_boxed_scalar"

    def __init__(self, records, eos, protocol):
        if protocol not in (V1, V2):
            raise ValueError("Unknown reward protocol")
        self.records, self.eos, self.protocol = records, eos, protocol

    def __call__(self, completions, completion_ids, record_id, **kwargs):
        self.samples = []
        for text, ids, key in zip(completions, completion_ids, record_id, strict=True):
            result = assess_boxed_completion_v2(text, self.records[key], truncated=self.eos not in ids)
            chosen = result.original if self.protocol == V1 else result.relaxed
            self.samples.append(dict(id=key, completion=text, strict=chosen.strict_correct,
                                     format_valid=chosen.format_valid, length=len(ids), truncated=chosen.truncated,
                                     reason=chosen.reason, penalty=0., reward=chosen.reward,
                                     v1_correct=result.original.strict_correct, v1_format=result.original.format_valid,
                                     v2_correct=result.relaxed.strict_correct, v2_format=result.relaxed.format_valid,
                                     unit_suffix=result.unit_suffix, unit_rule=result.unit_rule,
                                     reward_protocol=self.protocol))
        return [r["reward"] for r in self.samples]


def train_mid(out, s, path):
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers.trainer_utils import get_last_checkpoint

    run = out / "E0"
    run.mkdir(parents=True, exist_ok=True)
    status_path = run / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
        if status["status"] == "completed":
            if status["steps"] != s["steps"] or status["reward_protocol"] != s["reward_protocol"]:
                raise ValueError("Unexpected completed run")
            if file_sha256(run / "adapter/adapter_model.safetensors") != status["adapter_sha256"]:
                raise ValueError("Adapter hash mismatch")
            return
    set_seed(s["seed"])
    model, tok = load_base(path)
    model = attach_lora(model, s["lora"])
    model.enable_input_require_grads()
    initial = capture_trainable(model)
    rows = checked_rows("rl", s)
    records = {r["id"]: r for r in rows}
    data = Dataset.from_list([dict(record_id=r["id"], prompt=prompt(tok, r, s["max_prompt_tokens"])) for r in rows])
    args = GRPOConfig(output_dir=str(run / "checkpoints"), per_device_train_batch_size=1,
                      gradient_accumulation_steps=s["group_size"], steps_per_generation=s["group_size"],
                      num_generations=s["group_size"], num_iterations=s["reuse"], epsilon=.2, epsilon_high=.2,
                      loss_type="grpo", beta=s["beta"], scale_rewards="group", importance_sampling_level="token",
                      mask_truncated_completions=False, max_prompt_length=s["max_prompt_tokens"],
                      max_completion_length=s["max_tokens"], temperature=s["temperature"], top_p=1., top_k=0,
                      min_p=0., repetition_penalty=1., generation_kwargs={"eos_token_id": tok.eos_token_id, "use_cache": True},
                      shuffle_dataset=True, max_steps=s["steps"], save_steps=s["save_every"], save_total_limit=2,
                      bf16=True, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                      learning_rate=s["learning_rate"], lr_scheduler_type="constant", optim="adamw_torch", weight_decay=0.,
                      seed=s["seed"], data_seed=s["seed"], disable_dropout=True, logging_steps=1,
                      logging_nan_inf_filter=False, report_to=[], disable_tqdm=True, remove_unused_columns=False)
    ckpt_dir = run / "checkpoints"
    checkpoint = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.is_dir() else None
    start = int(json.loads((Path(checkpoint) / "trainer_state.json").read_text())["global_step"]) if checkpoint else 0
    if start % s["reuse"] or start > s["steps"]:
        raise ValueError("Invalid checkpoint boundary")
    session = create_run_dir(run / "sessions", "train")
    write_json(session / "resume.json", {"step": start, "checkpoint": checkpoint})
    trainer = GSMTrainer(model=model, args=args, settings=s, arm="E0", session=session, train_dataset=data,
                         processing_class=tok, reward_funcs=VersionedBoxedReward(records, tok.eos_token_id, s["reward_protocol"]),
                         callbacks=[LocalTrainingCallback(session, float("inf"))])
    write_json(run / "recipe.json", dict(settings=s, arm="E0", high=.2, loss="grpo", dynamic=False, shaping=False,
                                        reference="frozen instruction checkpoint via disable_adapter", trl=trainer.args.to_dict()))
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    if start < s["steps"]:
        trainer.train(resume_from_checkpoint=checkpoint)
    else:
        trainer._load_from_checkpoint(checkpoint)
        trainer.state.global_step = start
    final = trainer.state.global_step
    if final != s["steps"]:
        raise RuntimeError(f"Unexpected optimizer step count: {final}")
    deltas = {n: (p.detach().cpu() - initial[n]).abs().max().item()
              for n, p in model.named_parameters() if n in initial}
    if not deltas or not all(torch.isfinite(torch.tensor(list(deltas.values())))):
        raise FloatingPointError("Nonfinite LoRA parameters")
    dest = run / "adapter"
    model.save_pretrained(dest, save_embedding_layers=False)
    saved = load_peft_weights(str(dest), device="cpu")
    live = get_peft_model_state_dict(model)
    if saved.keys() != live.keys() or any(not torch.equal(saved[k], live[k].detach().cpu()) for k in saved):
        raise RuntimeError("Exported adapter weights differ from memory")
    status = dict(status="completed", steps=final, planned_steps=s["steps"], reward_protocol=s["reward_protocol"],
                  changed_tensors=sum(d > 0 for d in deltas.values()), max_parameter_delta=max(deltas.values()),
                  initial_adapter_digest=hashlib.sha256("".join(tensor_sha256(v) for v in initial.values()).encode()).hexdigest(),
                  adapter_sha256=file_sha256(dest / "adapter_model.safetensors"), exported_weights_verified=True,
                  session_seconds=time.perf_counter()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    write_json(status_path, status)
    print(json.dumps(status), flush=True)
