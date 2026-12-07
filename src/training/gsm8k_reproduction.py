"""Single-GPU GSM8K ablations on TRL 0.23.1; all objectives and updates run in TRL."""
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from trl import GRPOConfig, GRPOTrainer

from src.data.storage import read_jsonl
from src.evaluation.storage import append_prediction
from src.models.lora import attach_lora, capture_trainable, tensor_sha256
from src.rewards.reference_math import PROTOCOL, verify_boxed_completion
from src.third_party.datawhale_dapo import QUESTION_SUFFIX, soft_overlong_penalty
from src.training.callbacks import LocalTrainingCallback
from src.training.dapo_mechanisms import (ABLATIONS, DynamicSamplingBudgetExhausted,
                                         SamplingBudget, freeze_generation_defaults, raw_group_status)
from src.training.group_rewards import relative_advantages
from src.utils.artifacts import file_sha256, write_json

ARMS = ("E0", "E1", "E2", "E3", "E4")
DATA = Path("data/processed/statreason-v1/gsm8k")


def read_settings(profile):
    common = json.loads(Path("configs/gsm8k_reproduction.json").read_text())
    profiles = common.pop("profiles")
    return {**common, **profiles[profile], "profile": profile, "reward_protocol": PROTOCOL}


def checked_rows(split, settings):
    path = DATA / ("rl.jsonl" if split == "rl" else "validation.jsonl")
    key = "train_sha256" if split == "rl" else "validation_sha256"
    if file_sha256(path) != settings[key]:
        raise ValueError(f"GSM8K data hash mismatch: {path}")
    rows = read_jsonl(path)
    if any(r["source"] != "openai/gsm8k" or r["split"] != split for r in rows):
        raise ValueError("Unexpected GSM8K split or source")
    return rows


def snapshot(s):
    from huggingface_hub import snapshot_download
    roots = [Path("outputs/model_cache/hub")]
    for home in [os.getenv("HF_HOME"), "D:/AIModels/HuggingFace" if os.name == "nt" else None]:
        if home:
            roots.append(Path(home) / "hub")
    for cache in roots:
        path = cache / ("models--" + s["model"].replace("/", "--")) / "snapshots" / s["revision"]
        if all((path / filename).is_file() for filename in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json")):
            return path.resolve()
    return Path(snapshot_download(s["model"], revision=s["revision"], cache_dir=roots[-1],
                                  allow_patterns=["*.safetensors", "*.json", "merges.txt", "vocab.txt"]))


def load_base(path):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This recipe requires one BF16-capable CUDA GPU.")
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=torch.bfloat16,
                                                attn_implementation="sdpa", device_map={"": 0})
    return model, tokenizer


def prompt(tokenizer, record, limit):
    text = tokenizer.apply_chat_template([{"role": "user", "content": record["question"].strip() + QUESTION_SUFFIX}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
    if len(tokenizer.encode(text, add_special_tokens=False)) > limit:
        raise ValueError(f"Prompt exceeds the protocol limit: {record['id']}")
    return text


class BoxedReward:
    __name__ = "boxed_scalar"

    def __init__(self, records, eos, settings, shaping):
        self.records, self.eos, self.settings, self.shaping = records, eos, settings, shaping

    def __call__(self, completions, completion_ids, record_id, **kwargs):
        self.samples = []
        for text, ids, key in zip(completions, completion_ids, record_id, strict=True):
            v = verify_boxed_completion(text, self.records[key], truncated=self.eos not in ids)
            penalty = soft_overlong_penalty(len(ids), max_tokens=self.settings["max_tokens"],
                                           overlong_cache=self.settings["soft_buffer"]) if self.shaping else 0.
            self.samples.append(dict(id=key, completion=text, strict=v.strict_correct, format_valid=v.format_valid,
                                     length=len(ids), truncated=v.truncated, reason=v.reason, penalty=penalty,
                                     reward=float(v.strict_correct) + penalty))
        return [r["reward"] for r in self.samples]


class GSMTrainer(GRPOTrainer):
    """Wrap the native rollout to replace a uniform group online; leave the native loss intact."""
    def __init__(self, *, settings, arm, session, **kwargs):
        self.settings, self.arm, self.session = settings, arm, session
        self.pool = list(kwargs["train_dataset"])
        self.scorer = kwargs["reward_funcs"]
        super().__init__(**kwargs)
        if self.accelerator.num_processes != 1 or self.ref_model is not None:
            raise ValueError("Expected a single PEFT policy with adapter-disabled reference")
        audit = freeze_generation_defaults(self.model, self.generation_config)
        write_json(session / "sampling_config.json", audit)

    def _generate_and_score_completions(self, inputs):
        s = self.settings
        key = inputs[0]["record_id"]
        if len(inputs) != s["group_size"] or {x["record_id"] for x in inputs} != {key}:
            raise ValueError("Expected one question per generation batch")
        dynamic = ABLATIONS[self.arm][2]
        attempts = s["max_attempts"] if dynamic else 1
        capacity = self.num_generations * self.max_completion_length
        budget = SamplingBudget(attempts, attempts * capacity, capacity)
        rng = random.Random(f"{s['seed']}:{self.state.global_step}:{key}")
        alternatives = rng.sample([x for x in self.pool if x["record_id"] != key], attempts - 1)
        for candidate in [inputs[0], *alternatives]:
            started = time.perf_counter()
            output = super()._generate_and_score_completions([candidate] * self.num_generations)
            samples = self.scorer.samples
            raw = [float(r["strict"]) for r in samples]
            group = raw_group_status(raw)
            accepted = not dynamic or group["mixed"]
            advantages = relative_advantages([r["reward"] for r in samples])["advantages"]
            torch.testing.assert_close(output["advantages"].float().cpu(), torch.tensor(advantages), atol=1e-5, rtol=1e-5)
            mask = output["completion_mask"].bool()
            tokens = sum(r["length"] for r in samples)
            if int(mask.sum()) != tokens or int(output["num_items_in_batch"]) != tokens:
                raise ValueError("TRL completion mask and global token normalizer disagree")
            budget.record(tokens)
            if self.state.global_step == 0:
                torch.testing.assert_close(output["ref_per_token_logps"][mask], output["old_per_token_logps"][mask],
                                           atol=1e-6, rtol=1e-6)
            append_prediction(self.session / "groups.jsonl", dict(step=self.state.global_step,
                              initial_id=key, id=candidate["record_id"], attempt=budget.attempts, accepted=accepted,
                              **group, generated_tokens=tokens, advantages=advantages, samples=samples,
                              generation_scoring_seconds=time.perf_counter() - started))
            if accepted:
                return output
        raise DynamicSamplingBudgetExhausted(f"No mixed group in {budget.attempts} attempts ({budget.tokens} tokens)")

    def _get_per_token_logps_and_entropies(self, *args, **kwargs):
        logps, entropy = super()._get_per_token_logps_and_entropies(*args, **kwargs)
        if kwargs.get("compute_entropy"):
            self.current_logps = logps.detach()
        return logps, entropy

    def _compute_loss(self, model, inputs):
        loss = super()._compute_loss(model, inputs)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite GRPO loss")
        mask = inputs["completion_mask"].bool()
        ratios = (self.current_logps.float() - inputs["old_per_token_logps"].float())[mask].exp()
        self._metrics["train"]["ratio/min_microbatch"].append(ratios.min().item())
        self._metrics["train"]["ratio/max_microbatch"].append(ratios.max().item())
        return loss


def train_arm(out, s, arm, path):
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers.trainer_utils import get_last_checkpoint
    run = out / arm
    run.mkdir(exist_ok=True)
    status_path = run / "status.json"
    if status_path.exists() and json.loads(status_path.read_text())["status"] in ("completed", "budget_exhausted"):
        return
    set_seed(s["seed"])
    model, tok = load_base(path)
    model = attach_lora(model, s["lora"])
    model.enable_input_require_grads()
    initial = capture_trainable(model)
    rows = checked_rows("rl", s)
    if s["profile"] == "smoke":
        # Fixed train-only case used in the previous protocol probe; diagnostic selection disclosed.
        probe_id = "gsm8k-train-01095"
        others = [r for r in rows if r["id"] != probe_id]
        rows = [next(r for r in rows if r["id"] == probe_id), *random.Random(42).sample(others, 15)]
    records = {r["id"]: r for r in rows}
    data = Dataset.from_list([dict(record_id=r["id"], prompt=prompt(tok, r, s["max_prompt_tokens"])) for r in rows])
    loss, high, dynamic, shaping = ABLATIONS[arm]
    args = GRPOConfig(output_dir=str(run / "checkpoints"), per_device_train_batch_size=1, gradient_accumulation_steps=s["group_size"],
                      steps_per_generation=s["group_size"], num_generations=s["group_size"], num_iterations=s["reuse"],
                      epsilon=.2, epsilon_high=high, loss_type=loss, beta=s["beta"], scale_rewards="group",
                      importance_sampling_level="token", mask_truncated_completions=False,
                      max_prompt_length=s["max_prompt_tokens"], max_completion_length=s["max_tokens"],
                      temperature=s["temperature"], top_p=1., top_k=0, min_p=0., repetition_penalty=1.,
                      generation_kwargs={"eos_token_id": tok.eos_token_id, "use_cache": True},
                      shuffle_dataset=s["profile"] != "smoke", max_steps=s["steps"], save_steps=s["save_every"],
                      save_total_limit=2, bf16=True, gradient_checkpointing=True,
                      gradient_checkpointing_kwargs={"use_reentrant": False}, learning_rate=s["learning_rate"],
                      lr_scheduler_type="constant", optim="adamw_torch", weight_decay=0., seed=s["seed"],
                      data_seed=s["seed"], disable_dropout=True, logging_steps=1, logging_nan_inf_filter=False,
                      report_to=[], disable_tqdm=True, remove_unused_columns=False)
    ckpt_dir = run / "checkpoints"
    checkpoint = get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.is_dir() else None
    start = int(json.loads((Path(checkpoint) / "trainer_state.json").read_text())["global_step"]) if checkpoint else 0
    if start % s["reuse"]:
        raise ValueError("Checkpoint is not at a rollout reuse boundary")
    from src.utils.artifacts import create_run_dir
    session = create_run_dir(run / "sessions", "train")
    write_json(session / "resume.json", {"step": start, "checkpoint": checkpoint})
    trainer = GSMTrainer(model=model, args=args, settings=s, arm=arm, session=session, train_dataset=data,
                         processing_class=tok, reward_funcs=BoxedReward(records, tok.eos_token_id, s, shaping),
                         callbacks=[LocalTrainingCallback(session, float("inf"))])
    write_json(run / "recipe.json", dict(settings=s, arm=arm, high=high, loss=loss, dynamic=dynamic, shaping=shaping,
                                        reference="frozen instruction checkpoint via disable_adapter",
                                        trl=trainer.args.to_dict()))
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    state = "completed"
    try:
        if start < s["steps"]:
            trainer.train(resume_from_checkpoint=checkpoint)
        else:
            # A process can exit after the last checkpoint but before exporting its adapter.
            trainer._load_from_checkpoint(checkpoint)
            trainer.state.global_step = start
    except DynamicSamplingBudgetExhausted:
        state = "budget_exhausted"
    final = trainer.state.global_step
    deltas = {n: (p.detach().cpu() - initial[n]).abs().max().item()
              for n, p in model.named_parameters() if n in initial}
    if not all(torch.isfinite(torch.tensor(list(deltas.values())))):
        raise FloatingPointError("Nonfinite LoRA parameters")
    dest = run / "adapter"
    model.save_pretrained(dest, save_embedding_layers=False)
    saved = load_peft_weights(str(dest), device="cpu")
    live = get_peft_model_state_dict(model)
    if saved.keys() != live.keys() or any(not torch.equal(saved[k], live[k].detach().cpu()) for k in saved):
        raise RuntimeError("Exported adapter weights differ from memory")
    status = dict(status=state, steps=final, planned_steps=s["steps"], changed_tensors=sum(d > 0 for d in deltas.values()),
                  max_parameter_delta=max(deltas.values()), initial_adapter_digest=hashlib.sha256(
                  "".join(tensor_sha256(v) for v in initial.values()).encode()).hexdigest(),
                  adapter_sha256=file_sha256(dest / "adapter_model.safetensors"), exported_weights_verified=True,
                  session_seconds=time.perf_counter()-started, peak_allocated_bytes=torch.cuda.max_memory_allocated())
    write_json(status_path, status)
    print(json.dumps(status), flush=True)
