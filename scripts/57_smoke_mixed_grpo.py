"""One 6-question mixed rollout, 24 samples, two native GRPO updates."""
import argparse
from dataclasses import asdict
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

from _bootstrap import PROJECT_ROOT
from src.evaluation.storage import read_predictions
from src.rewards.math_verify_candidate import SymbolicWorker
from src.rewards.mixed_math_bridge import MathBridge
from src.utils.artifacts import create_run_dir, file_sha256, write_json


ROOT = PROJECT_ROOT / "outputs/mixed_grpo_smoke_v1"
POOL = PROJECT_ROOT / "data/processed/statreason-mixed-v1"
PY = PROJECT_ROOT / "outputs/math_verify_env/Scripts/python.exe"
MODEL_SHA = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def worker():
    packages = import_module("54_audit_math_verify").require_environment()
    print(json.dumps(dict(ready=True, packages=packages)), flush=True)
    with SymbolicWorker() as checker:
        for line in sys.stdin:
            task = json.loads(line)
            if task is None:
                break
            verdict = checker.check(task["gold"], task["completion"], truncated=task["truncated"])
            print(json.dumps(asdict(verdict)), flush=True)


def prepare():
    pool = import_module("56_prepare_mixed_pool")
    manifest = pool.read(POOL / "manifest.json")
    require(manifest["gate"] == "data_ready_for_training_engine_smoke_only" and
            file_sha256(POOL / "rl.jsonl") == manifest["train_sha256"] and
            file_sha256(POOL / "validation.jsonl") == manifest["validation_sha256"], "Pool identity changed")
    rows = read_predictions(POOL / "rl.jsonl")
    gsm = sorted((r for r in rows if r["domain"] == "gsm8k"), key=lambda r: pool.rank(r, "smoke-gsm"))[:4]
    math = []
    for kind in ("scalar_parseable", "requires_math_verifier"):
        candidates = sorted((r for r in rows if r["domain"] == "math" and r["answer_kind"] == kind and r["level"] in ("Level 2", "Level 3")),
                            key=lambda r: pool.rank(r, "smoke-math-" + kind))
        math.append(candidates[0])
    require(len(gsm) == 4 and len({r["id"] for r in gsm+math}) == 6, "Invalid smoke panel")
    cfg = pool.read(PROJECT_ROOT / "configs/gsm8k_reproduction.json")
    cfg = {**cfg, **cfg["profiles"]["pilot"]}
    cfg.pop("profiles", None)
    cfg.update(profile="mixed_smoke_v1", group_size=4, questions_per_rollout=6, max_tokens=1024,
               max_prompt_tokens=1024, steps=2, reuse=2, save_every=2)
    sources = ["scripts/57_smoke_mixed_grpo.py", "src/rewards/mixed_math_bridge.py", "src/training/mixed_group_grpo.py",
               "src/training/gsm8k_reproduction.py", "src/rewards/math_verify_candidate.py", "src/rewards/reference_math_v2.py"]
    design = dict(settings=cfg, model_sha256=MODEL_SHA, pool_sha256=file_sha256(POOL / "manifest.json"),
                  questions=gsm+math, packages={k:version(k) for k in ("torch","transformers","trl","peft","accelerate")},
                  math_packages=manifest["packages"], sources={p:file_sha256(PROJECT_ROOT / p) for p in sources})
    pool.stable_file(ROOT / "design.json", design)
    return design


def preflight(design):
    with MathBridge(PY, Path(__file__).resolve(), design["math_packages"]) as bridge:
        require(bridge.check(r"\frac{1}{2}", r"\boxed{0.5}", False)["correct"], "Symbolic bridge failed known case")
        for r in design["questions"]:
            if r["domain"] == "math":
                require(bridge.check(r["gold_latex"], r"\boxed{"+r["gold_latex"]+"}", False)["correct"], "Smoke gold failed")
    print("Independent verifier bridge preflight passed", flush=True)


def run(design):
    import torch
    from datasets import Dataset
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig
    from src.models.lora import attach_lora, capture_trainable, tensor_sha256
    from src.training.callbacks import LocalTrainingCallback
    from src.training.gsm8k_reproduction import load_base, prompt, snapshot
    from src.training.mixed_group_grpo import MixedGroupTrainer, MixedReward

    s = design["settings"]
    status_file = ROOT / "status.json"
    if status_file.is_file():
        status = json.loads(status_file.read_text())
        require(status["steps"] == 2 and file_sha256(ROOT/"adapter/adapter_model.safetensors") == status["adapter_sha256"], "Completed smoke changed")
        print(json.dumps(status, indent=2)); return
    preflight(design)
    path = snapshot(s).resolve()
    require(file_sha256(path/"model.safetensors") == MODEL_SHA, "Unexpected base checkpoint")
    set_seed(s["seed"])
    model,tok=load_base(path)
    model=attach_lora(model,s["lora"])
    model.enable_input_require_grads()
    initial=capture_trainable(model)
    records={r["id"]:r for r in design["questions"]}
    data=Dataset.from_list([dict(record_id=r["id"], prompt=prompt(tok,r,1024)) for r in design["questions"]])
    args=GRPOConfig(output_dir=str(ROOT/"checkpoints"), per_device_train_batch_size=1,
                   gradient_accumulation_steps=24, steps_per_generation=24, num_generations=4, num_iterations=2,
                   epsilon=.2, epsilon_high=.2, loss_type="grpo", beta=s["beta"], scale_rewards="group",
                   importance_sampling_level="token", mask_truncated_completions=False, max_prompt_length=1024,
                   max_completion_length=1024, temperature=s["temperature"], top_p=1., top_k=0, min_p=0., repetition_penalty=1.,
                   generation_kwargs={"eos_token_id":tok.eos_token_id,"use_cache":True}, shuffle_dataset=False,
                   max_steps=2, save_steps=2, save_total_limit=2, bf16=True, gradient_checkpointing=True,
                   gradient_checkpointing_kwargs={"use_reentrant":False}, learning_rate=s["learning_rate"],
                   lr_scheduler_type="constant", optim="adamw_torch", weight_decay=0., seed=s["seed"], data_seed=s["seed"],
                   disable_dropout=True, logging_steps=1, logging_nan_inf_filter=False, report_to=[],
                   disable_tqdm=True, remove_unused_columns=False)
    ckpt_dir=ROOT/"checkpoints"
    checkpoint=get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.is_dir() else None
    start=int(json.loads((Path(checkpoint)/"trainer_state.json").read_text())["global_step"]) if checkpoint else 0
    require(start in (0,2),"Unexpected smoke checkpoint boundary")
    session=create_run_dir(ROOT/"sessions","train")
    write_json(session/"resume.json",dict(step=start,checkpoint=checkpoint))
    with MathBridge(PY, Path(__file__).resolve(), design["math_packages"]) as bridge:
        scorer=MixedReward(records,tok.eos_token_id,bridge)
        trainer=MixedGroupTrainer(model=model,args=args,settings=s,arm="E0",session=session,train_dataset=data,
                                 processing_class=tok,reward_funcs=scorer,callbacks=[LocalTrainingCallback(session,float("inf"))])
        write_json(ROOT/"recipe.json",dict(settings=s,trl=trainer.args.to_dict()))
        torch.cuda.reset_peak_memory_stats(); started=time.perf_counter()
        if start < 2:
            trainer.train(resume_from_checkpoint=checkpoint)
        else:
            trainer._load_from_checkpoint(checkpoint); trainer.state.global_step=start
        require(trainer.state.global_step == 2,"Incomplete smoke updates")
    recorded=[r for path in sorted((ROOT/"sessions").glob("*/multi_groups.jsonl")) for r in read_predictions(path)]
    require(bool(recorded) and len(recorded[-1]["groups"]) == 6 and recorded[-1]["questions"] == 6,"Missing complete multi-group rollout")
    rollout=recorded[-1]
    require({g["id"] for g in rollout["groups"]}==set(records) and all(len(g["samples"])==4 for g in rollout["groups"]),"Incorrect rollout composition")
    deltas={n:(p.detach().cpu()-initial[n]).abs().max().item() for n,p in model.named_parameters() if n in initial}
    require(bool(deltas) and all(torch.isfinite(torch.tensor(list(deltas.values())))),"Nonfinite adapter parameters")
    dest=ROOT/"adapter"; model.save_pretrained(dest,save_embedding_layers=False)
    saved=load_peft_weights(str(dest),device="cpu"); live=get_peft_model_state_dict(model)
    require(saved.keys()==live.keys() and all(torch.equal(saved[k],live[k].detach().cpu()) for k in saved),"Exported weights differ")
    mixed=sum(g["mixed"] for g in rollout["groups"]); changed=sum(d>0 for d in deltas.values())
    result=dict(steps=2,questions=6,completions=24,mixed_groups=mixed,generated_tokens=rollout["generated_tokens"],
                changed_tensors=changed,initial_adapter_digest=hashlib.sha256("".join(tensor_sha256(v) for v in initial.values()).encode()).hexdigest(),
                adapter_sha256=file_sha256(dest/"adapter_model.safetensors"),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                session_seconds=time.perf_counter()-started,gate="smoke_pass" if mixed and changed else "review_no_policy_signal")
    write_json(status_file,result); print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    os.chdir(PROJECT_ROOT)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("worker","plan","preflight","run"))
    action=parser.parse_args().action
    if action=="worker": worker()
    else:
        design=prepare()
        if action=="plan": print(json.dumps(dict(questions=6,gsm8k=4,math=2,group_size=4,answers=24,updates=2,max_tokens=1024),indent=2))
        elif action=="preflight": preflight(design)
        else:
            from filelock import FileLock
            with FileLock(str(ROOT/".run.lock"),timeout=0): run(design)
