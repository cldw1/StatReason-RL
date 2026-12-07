"""Frozen 50-update mixed-data GRPO baseline; independent development evaluation."""
import argparse
from collections import Counter
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import PROJECT_ROOT
from src.data.schema import question_key
from src.evaluation.storage import append_prediction, read_predictions
from src.rewards.mixed_math_bridge import MathBridge
from src.utils.artifacts import create_run_dir, file_sha256, write_json


ROOT = PROJECT_ROOT / "outputs/mixed_grpo_mid_v1"
POOL = PROJECT_ROOT / "data/processed/statreason-mixed-v1"
SMOKE = PROJECT_ROOT / "outputs/mixed_grpo_smoke_v1"
PY = PROJECT_ROOT / "outputs/math_verify_env/Scripts/python.exe"
WORKER = PROJECT_ROOT / "scripts/57_smoke_mixed_grpo.py"
STEPS = 50
REUSE = 2
QUESTIONS = 6
GROUP = 4
DRAWS = 4
MATH_LEVEL_QUOTAS = {"Level 1": 10, "Level 2": 20, "Level 3": 20}
MODEL_SHA = "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rank(r, namespace):
    return hashlib.sha256(f"mixed-mid-v1:{namespace}:{r['id']}".encode()).hexdigest()


def select_schedule(train, excluded):
    remaining = [r for r in train if r["id"] not in excluded]
    gsm = sorted((r for r in remaining if r["domain"] == "gsm8k"), key=lambda r: rank(r, "gsm"))[:100]
    math_rows = []
    for level, quota in MATH_LEVEL_QUOTAS.items():
        selected = sorted((r for r in remaining if r["domain"] == "math" and r["level"] == level),
                          key=lambda r: rank(r, level))[:quota]
        require(len(selected) == quota, f"Insufficient MATH {level}")
        math_rows.extend(selected)
    math_rows.sort(key=lambda r: rank(r, "math-order"))
    require(len(gsm) == 100 and len(math_rows) == 50, "Training schedule incomplete")
    schedule = []
    for i in range(STEPS//REUSE):
        schedule.extend(gsm[4*i:4*i+4] + math_rows[2*i:2*i+2])
    require(len({question_key(r["question"]) for r in schedule}) == 150, "Duplicate training question")
    return schedule


def select_dev(dev):
    gsm = sorted((r for r in dev if r["domain"] == "gsm8k"), key=lambda r: rank(r, "dev-gsm"))[:32]
    strata = {}
    for r in sorted((r for r in dev if r["domain"] == "math"), key=lambda r: rank(r, "dev-math")):
        strata.setdefault((r["subject"], r["level"]), r)
    selected = gsm + [strata[k] for k in sorted(strata)]
    require(len(gsm) == 32 and len(strata) == 21 and len({question_key(r["question"]) for r in selected}) == 53,
            "Unexpected development panel")
    return sorted(selected, key=lambda r: rank(r, "dev-order"))


def prepare():
    pool = import_module("56_prepare_mixed_pool")
    manifest = read(POOL / "manifest.json")
    smoke = read(SMOKE / "status.json")
    smoke_design = read(SMOKE / "design.json")
    require(smoke["gate"] == "smoke_pass" and smoke["steps"] == 2 and smoke["questions"] == 6 and smoke["changed_tensors"] > 0 and
            file_sha256(SMOKE / "adapter/adapter_model.safetensors") == smoke["adapter_sha256"], "Multi-group smoke not verified")
    require(all(file_sha256(PROJECT_ROOT / f) == h for f,h in smoke_design["sources"].items()), "Smoke implementation changed")
    require(file_sha256(POOL/"rl.jsonl") == manifest["train_sha256"] and file_sha256(POOL/"validation.jsonl") == manifest["validation_sha256"],
            "Mixed pool changed")
    train, dev = read_predictions(POOL/"rl.jsonl"),read_predictions(POOL/"validation.jsonl")
    require(len(train)==5400 and len(dev)==106,"Unexpected pool size")
    schedule = select_schedule(train, {r["id"] for r in smoke_design["questions"]})
    selected = select_dev(dev)
    require(not {question_key(r["question"]) for r in schedule}&{question_key(r["question"]) for r in selected}, "Train/dev overlap")
    s = dict(smoke_design["settings"], profile="mixed_mid_v1", steps=STEPS, save_every=10)
    packages = {k:version(k) for k in ("torch","transformers","trl","peft","accelerate")}
    require(packages == smoke_design["packages"],"Trainer dependencies changed")
    design = dict(settings=s, pool_manifest_sha256=file_sha256(POOL/"manifest.json"),
                  smoke_status_sha256=file_sha256(SMOKE/"status.json"), smoke_design_sha256=file_sha256(SMOKE/"design.json"),
                  model_sha256=MODEL_SHA, math_packages=manifest["packages"], packages=packages,
                  schedule=schedule, development=selected, draws=DRAWS,
                  primary="per-question average V2 GSM8K / symbolic MATH pass@1; pass@4 secondary",
                  training_reward="GSM8K V1; MATH symbolic terminal box; no dynamic sampling or shaping",
                  source_hashes={f:file_sha256(PROJECT_ROOT/f) for f in (
                      "scripts/58_train_mixed_mid.py", "src/training/mixed_group_grpo.py", "src/rewards/mixed_math_bridge.py",
                      "scripts/57_smoke_mixed_grpo.py", "src/rewards/math_verify_candidate.py", "src/rewards/reference_math_v2.py")})
    pool.stable_file(ROOT/"design.json",design)
    return design


def verified_model_path(s):
    from src.training.gsm8k_reproduction import snapshot
    path=snapshot(s).resolve()
    require(file_sha256(path/"model.safetensors")==MODEL_SHA,"Unexpected base weights")
    return path


def audit_rollouts(design):
    """Merge only the committed chronological traces (discard restarted suffixes in memory)."""
    from src.training.group_rewards import relative_advantages
    rows, trace = [], []
    for session in sorted((ROOT/"sessions").glob("*")):
        start=read(session/"resume.json")["step"]
        rows=[r for r in rows if r["step"]<start]+read_predictions(session/"multi_groups.jsonl")
        trace=[r for r in trace if r["step"]<=start]+[r for r in read_predictions(session/"train_metrics.jsonl") if "loss" in r and "entropy" in r]
    require([r["step"] for r in rows]==list(range(0,STEPS,REUSE)),"Missing or repeated rollouts")
    require([r["step"] for r in trace]==list(range(1,STEPS+1)),"Missing optimizer logs")
    require(all(math.isfinite(r[k]) for r in trace for k in ("loss","entropy","kl","grad_norm")),"Nonfinite train log")
    by_domain={d:Counter() for d in ("gsm8k","math")}
    for i,row in enumerate(rows):
        groups=row["groups"]
        require(len(groups)==QUESTIONS and row["questions"]==QUESTIONS and
                [g["id"] for g in groups]==[r["id"] for r in design["schedule"][i*QUESTIONS:(i+1)*QUESTIONS]],"Rollout schedule differs")
        require(row["generated_tokens"]==sum(g["generated_tokens"] for g in groups),"Rollout token sum differs")
        for g in groups:
            samples=g["samples"]; raw=[s["reward"] for s in samples]
            require(len(raw)==GROUP and all(v in (0.,1.) for v in raw) and
                    all(s["id"]==g["id"] and s["domain"]==g["domain"] and s["reward"]==float(s["correct"]) for s in samples),"Reward log differs")
            require(g["generated_tokens"]==sum(s["length"] for s in samples) and
                    g["mixed"]==(min(raw)!=max(raw)),"Group token/variance mismatch")
            require(all(math.isclose(a,b,abs_tol=1e-5) for a,b in zip(g["advantages"],relative_advantages(raw)["advantages"],strict=True)),"Advantage mismatch")
            c=by_domain[g["domain"]]
            c.update(groups=1,mixed=int(g["mixed"]),answers=GROUP,correct=int(sum(raw)),
                     truncated=sum(s["truncated"] for s in samples),generated_tokens=g["generated_tokens"])
    return dict(rollouts=len(rows),by_domain={k:dict(v) for k,v in by_domain.items()},
                generated_tokens=sum(r["generated_tokens"] for r in rows),mixed_groups=sum(v["mixed"] for v in by_domain.values()),
                questions=150,answers=600)


def train(design):
    import torch
    from datasets import Dataset
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig
    from src.models.lora import attach_lora,capture_trainable,tensor_sha256
    from src.training.callbacks import LocalTrainingCallback
    from src.training.gsm8k_reproduction import load_base,prompt
    from src.training.mixed_group_grpo import MixedGroupTrainer,MixedReward

    s=design["settings"]; status_path=ROOT/"status.json"
    if status_path.is_file():
        status=read(status_path)
        require(status["steps"]==STEPS and status["gate"]=="mid_pass" and
                file_sha256(ROOT/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"Existing training incomplete or changed")
        print(json.dumps(status,indent=2));return
    path=verified_model_path(s);set_seed(s["seed"])
    model,tok=load_base(path);model=attach_lora(model,s["lora"]);model.enable_input_require_grads()
    initial=capture_trainable(model)
    records={r["id"]:r for r in design["schedule"]}
    data=Dataset.from_list([dict(record_id=r["id"],prompt=prompt(tok,r,1024)) for r in design["schedule"]])
    args=GRPOConfig(output_dir=str(ROOT/"checkpoints"),per_device_train_batch_size=1,
        gradient_accumulation_steps=24,steps_per_generation=24,num_generations=GROUP,num_iterations=REUSE,
        epsilon=.2,epsilon_high=.2,loss_type="grpo",beta=s["beta"],scale_rewards="group",
        importance_sampling_level="token",mask_truncated_completions=False,max_prompt_length=1024,max_completion_length=1024,
        temperature=s["temperature"],top_p=1.,top_k=0,min_p=0.,repetition_penalty=1.,
        generation_kwargs={"eos_token_id":tok.eos_token_id,"use_cache":True},shuffle_dataset=False,
        max_steps=STEPS,save_steps=10,save_total_limit=2,bf16=True,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},learning_rate=s["learning_rate"],lr_scheduler_type="constant",
        optim="adamw_torch",weight_decay=0.,seed=s["seed"],data_seed=s["seed"],disable_dropout=True,logging_steps=1,
        logging_nan_inf_filter=False,report_to=[],disable_tqdm=True,remove_unused_columns=False)
    ckpt_dir=ROOT/"checkpoints";last=get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.is_dir() else None
    start=read(Path(last)/"trainer_state.json")["global_step"] if last else 0
    require(0<=start<=STEPS and start%REUSE==0,"Checkpoint not at rollout boundary")
    session=create_run_dir(ROOT/"sessions","train");write_json(session/"resume.json",dict(step=start,checkpoint=last))
    with MathBridge(PY,WORKER,design["math_packages"]) as bridge:
        scorer=MixedReward(records,tok.eos_token_id,bridge)
        trainer=MixedGroupTrainer(model=model,args=args,settings=s,arm="E0",session=session,train_dataset=data,
                                 processing_class=tok,reward_funcs=scorer,callbacks=[LocalTrainingCallback(session,float("inf"))])
        write_json(ROOT/"recipe.json",dict(settings=s,trl=trainer.args.to_dict()))
        torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        if start<STEPS:trainer.train(resume_from_checkpoint=last)
        else:trainer._load_from_checkpoint(last);trainer.state.global_step=start
        require(trainer.state.global_step==STEPS,"Training incomplete")
    summary=audit_rollouts(design)
    deltas={n:(p.detach().cpu()-initial[n]).abs().max().item() for n,p in model.named_parameters() if n in initial}
    require(bool(deltas) and all(torch.isfinite(torch.tensor(list(deltas.values())))),"Nonfinite LoRA parameters")
    dest=ROOT/"adapter";model.save_pretrained(dest,save_embedding_layers=False)
    saved=load_peft_weights(str(dest),device="cpu");live=get_peft_model_state_dict(model)
    require(saved.keys()==live.keys() and all(torch.equal(saved[k],live[k].detach().cpu()) for k in saved),"Adapter export differs")
    changed=sum(d>0 for d in deltas.values())
    status=dict(**summary,steps=STEPS,changed_tensors=changed,initial_adapter_digest=hashlib.sha256("".join(tensor_sha256(v) for v in initial.values()).encode()).hexdigest(),
                adapter_sha256=file_sha256(dest/"adapter_model.safetensors"),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                last_session_seconds=time.perf_counter()-started,gate="mid_pass" if changed and summary["mixed_groups"] else "review_no_policy_signal")
    write_json(status_path,status);print(json.dumps(status,indent=2),flush=True)


def eval_model(design,label):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base,prompt
    from src.training.mixed_group_grpo import MixedReward
    stable=import_module("56_prepare_mixed_pool").stable_file
    s=design["settings"]; dest=ROOT/"evaluation"/label;dest.mkdir(parents=True,exist_ok=True)
    weight=None
    if label=="GRPO":
        status=read(ROOT/"status.json")
        require(status["gate"]=="mid_pass" and file_sha256(ROOT/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"Train not verified")
        weight=status["adapter_sha256"]
    stable(dest/"identity.json",dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=weight,draws=DRAWS,policy=label))
    path=dest/"predictions.jsonl";rows=read_predictions(path,repair_partial_last_line=True);panel=design["development"]
    require([r["id"] for r in rows]==[r["id"] for r in panel[:len(rows)]] and all(len(r["samples"])==DRAWS for r in rows),"Invalid saved evaluation")
    if len(rows)==len(panel):return
    model,tok=load_base(verified_model_path(s))
    if label=="GRPO":model=PeftModel.from_pretrained(model,str(ROOT/"adapter"),is_trainable=False)
    model.eval();torch.cuda.reset_peak_memory_stats()
    with MathBridge(PY,WORKER,design["math_packages"]) as bridge,torch.inference_mode():
        scorer=MixedReward({r["id"]:r for r in panel},tok.eos_token_id,bridge)
        for r in panel[len(rows):]:
            start=time.perf_counter();seed=int(hashlib.sha256(f"{s['seed']}:{r['id']}:0".encode()).hexdigest()[:8],16);set_seed(seed)
            ids=tok.encode(prompt(tok,r,1024),add_special_tokens=False,return_tensors="pt").cuda().repeat(DRAWS,1)
            generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=True,
                temperature=s["temperature"],top_p=1.,top_k=0,min_p=0.,repetition_penalty=1.,max_new_tokens=1024,
                eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True)[:,ids.shape[1]:]
            sequences=[]
            for seq in generated.tolist():
                if tok.eos_token_id in seq:seq=seq[:seq.index(tok.eos_token_id)+1]
                sequences.append(seq)
            texts=[tok.decode(seq,skip_special_tokens=True) for seq in sequences]
            scorer(texts,sequences,[r["id"]]*DRAWS)
            samples=[dict(sample,token_ids=seq) for sample,seq in zip(scorer.samples,sequences,strict=True)]
            append_prediction(path,dict(id=r["id"],domain=r["domain"],eos_token_id=tok.eos_token_id,samples=samples,
                                        seconds=time.perf_counter()-start,peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r);print(f"{label}: {len(rows)}/{len(panel)}",flush=True)


def primary(s):
    return s["v2_correct"] if s["domain"]=="gsm8k" else s["correct"]


def metrics(rows):
    samples=[s for r in rows for s in r["samples"]];counts=[sum(primary(s) for s in r["samples"]) for r in rows]
    result=dict(questions=len(rows),answers=len(samples),correct=sum(counts),pass_at_1=sum(counts)/len(samples),
                pass_at_4=sum(c>0 for c in counts)/len(rows),truncated_rate=sum(s["truncated"] for s in samples)/len(samples),
                generated_tokens=sum(s["length"] for s in samples))
    if all(r["domain"]=="gsm8k" for r in rows):result["v1_pass_at_1"]=sum(s["v1_correct"] for s in samples)/len(samples)
    return result


def report(design):
    import numpy as np
    from src.training.mixed_group_grpo import MixedReward
    panel=design["development"];records={r["id"]:r for r in panel};policies={}
    with MathBridge(PY,WORKER,design["math_packages"]) as bridge:
        for label in ("Base","GRPO"):
            dest=ROOT/"evaluation"/label;identity=read(dest/"identity.json")
            weight=None if label=="Base" else read(ROOT/"status.json")["adapter_sha256"]
            require(identity==dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=weight,draws=DRAWS,policy=label),"Eval identity differs")
            rows=read_predictions(dest/"predictions.jsonl")
            require([r["id"] for r in rows]==[r["id"] for r in panel],"Eval incomplete")
            for r in rows:
                require(len(r["samples"])==DRAWS,"Incomplete draws")
                scorer=MixedReward(records,r["eos_token_id"],bridge);scorer([s["completion"] for s in r["samples"]],[s["token_ids"] for s in r["samples"]],[r["id"]]*DRAWS)
                require(all(all(a[k]==v for k,v in b.items()) for a,b in zip(r["samples"],scorer.samples,strict=True)),"Evaluation score differs")
            policies[label]=rows
    summaries={};paired={}
    for domain in ("all","gsm8k","math"):
        subsets={k:[r for r in rows if domain=="all" or r["domain"]==domain] for k,rows in policies.items()}
        summaries[domain]={k:metrics(rows) for k,rows in subsets.items()}
        a,b=(np.array([sum(primary(s) for s in r["samples"]) for r in subsets[k]]) for k in ("Base","GRPO"))
        indices=np.random.default_rng(design["settings"]["seed"]).integers(len(a),size=(10000,len(a)))
        paired[domain]={name:dict(delta_pp=float(100*d.mean()),paired_bootstrap95_pp=(100*np.quantile(d[indices].mean(axis=1),[.025,.975])).tolist())
                       for name,d in (("pass_at_1",(b-a)/DRAWS),("pass_at_4",(b>0).astype(int)-(a>0).astype(int)))}
    write_json(ROOT/"results.json",dict(training=read(ROOT/"status.json"),development=summaries,paired=paired,
              scope="53 development questions, single seed, neither official dataset test read"))
    print(json.dumps(dict(development=summaries,paired=paired),indent=2),flush=True)


if __name__=="__main__":
    os.chdir(PROJECT_ROOT)
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument("action",choices=("plan","train","eval-base","eval-grpo","report","run"));action=cli.parse_args().action
    design=prepare()
    if action=="plan": print(json.dumps(dict(steps=STEPS,rollouts=25,train_questions=150,train_answers=600,dev_questions=53,dev_answers_per_policy=212,draws=DRAWS),indent=2))
    elif action=="run":
        for stage in ("train","eval-base","eval-grpo","report"):
            subprocess.run([sys.executable,str(Path(__file__).resolve()),stage],check=True)
    else:
        from filelock import FileLock
        with FileLock(str(ROOT/".run.lock"),timeout=0):
            if action=="train":train(design)
            elif action=="report":report(design)
            else:eval_model(design,"Base" if action=="eval-base" else "GRPO")
