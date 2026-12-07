"""DAPO combined under the completed GRPO generation-token cap; same development panel."""
import argparse
from collections import Counter, defaultdict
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
from src.data.schema import question_key
from src.evaluation.storage import append_prediction, read_predictions
from src.rewards.mixed_math_bridge import MathBridge
from src.utils.artifacts import create_run_dir, file_sha256, write_json


mid=import_module("58_train_mixed_mid")
ROOT=PROJECT_ROOT/"outputs/mixed_dapo_budget_v1"
MAX_ATTEMPTS=16
SOFT_BUFFER=128
CAPACITY=4*1024


def require(ok,message):
    if not ok:raise ValueError(message)


def allocate_reserves(schedule,pool,excluded):
    """Preallocate disjoint alternatives by source and MATH level, without reward-based selection."""
    occupied={question_key(r["question"]) for r in schedule}|set(excluded)
    buckets=defaultdict(list)
    key=lambda r:(r["domain"],r.get("level") if r["domain"]=="math" else None)
    for r in sorted(pool,key=lambda r:mid.rank(r,"dapo-reserve")):
        q=question_key(r["question"])
        if q not in occupied:
            occupied.add(q);buckets[key(r)].append(r)
    offsets=Counter();out={}
    for r in schedule:
        k=key(r);start=offsets[k];end=start+MAX_ATTEMPTS-1
        out[r["id"]]=buckets[k][start:end];offsets[k]=end
        require(len(out[r["id"]])==MAX_ATTEMPTS-1,f"Insufficient reserve {k}")
    return out


def prepare():
    base=mid.prepare();status=mid.read(mid.ROOT/"status.json");results=mid.read(mid.ROOT/"results.json")
    require(status==results["training"] and status["gate"]=="mid_pass" and status["steps"]==50 and
            file_sha256(mid.ROOT/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"Baseline not verified")
    audited=mid.audit_rollouts(base)
    require(all(status[k]==v for k,v in audited.items()),"Baseline rollout log differs")
    archive={}
    for label in ("Base","GRPO"):
        p=mid.ROOT/"evaluation"/label/"predictions.jsonl";rows=read_predictions(p)
        require([r["id"] for r in rows]==[r["id"] for r in base["development"]] and
                all(len(r["samples"])==mid.DRAWS for r in rows),"Baseline evaluation incomplete")
        for domain in ("all","gsm8k","math"):
            require(mid.metrics([r for r in rows if domain=="all" or r["domain"]==domain])==results["development"][domain][label],"Baseline metrics changed")
        archive[label]=file_sha256(p)
    pool=read_predictions(mid.POOL/"rl.jsonl")
    smoke=mid.read(mid.SMOKE/"design.json")
    excluded={question_key(r["question"]) for r in smoke["questions"]+base["development"]}
    alternatives=allocate_reserves(base["schedule"],pool,excluded)
    s=dict(base["settings"],profile="mixed_dapo_budget_v1",max_attempts=MAX_ATTEMPTS,soft_buffer=SOFT_BUFFER)
    design=dict(settings=s,token_budget=status["generated_tokens"],budget_reservation_per_candidate=CAPACITY,
                base_design_sha256=file_sha256(mid.ROOT/"design.json"),base_results_sha256=file_sha256(mid.ROOT/"results.json"),
                baseline_prediction_sha256=archive,schedule=base["schedule"],alternatives=alternatives,
                development=base["development"],math_packages=base["math_packages"],
                source_hashes={p:file_sha256(PROJECT_ROOT/p) for p in ("scripts/59_run_mixed_dapo_budget.py","src/training/mixed_group_dapo.py")},
                interpretation="token-capped comparison; planned max 50 updates, actual steps may differ")
    import_module("56_prepare_mixed_pool").stable_file(ROOT/"design.json",design)
    return design


def all_candidate_rows():
    return [r for session in sorted((ROOT/"sessions").glob("*")) for r in read_predictions(session/"candidates.jsonl")]


def audit(design,steps):
    from src.third_party.datawhale_dapo import soft_overlong_penalty
    from src.training.group_rewards import relative_advantages
    candidates=all_candidate_rows();spent=0;discarded=0;accepted_tokens=0
    for r in candidates:
        tokens=r["generated_tokens"];spent+=tokens
        require(spent==r["cumulative_generated_tokens"] and 0<tokens<=CAPACITY,"Cumulative token log differs")
        slot=r["step"]//2*6+r["slot"];original=design["schedule"][slot]
        expected=[original]+design["alternatives"][original["id"]]
        require(r["initial_id"]==original["id"] and r["id"]==expected[r["attempt"]-1]["id"],"Candidate schedule differs")
        samples=r["samples"];raw=[s["raw_reward"] for s in samples];shaped=[s["reward"] for s in samples]
        require(len(samples)==4 and tokens==sum(s["length"] for s in samples) and
                all(v in (0.,1.) for v in raw) and r["accepted"]==(min(raw)!=max(raw)),"Candidate reward/filter differs")
        for s in samples:
            penalty=soft_overlong_penalty(s["length"],max_tokens=1024,overlong_cache=SOFT_BUFFER)
            require(s["raw_reward"]==float(s["correct"]) and math.isclose(s["penalty"],penalty) and
                    math.isclose(s["reward"],s["raw_reward"]+penalty),"Shaped reward differs")
        require(all(math.isclose(a,b,abs_tol=1e-5) for a,b in zip(r["advantages"],relative_advantages(shaped)["advantages"],strict=True)),"Candidate advantage differs")
        if r["accepted"]:accepted_tokens+=tokens
        else:discarded+=tokens
    require(spent<=design["token_budget"],"Exceeded generation token cap")
    committed,trace=[],[]
    for session in sorted((ROOT/"sessions").glob("*")):
        start=mid.read(session/"resume.json")["step"]
        committed=[r for r in committed if r["step"]<start]+read_predictions(session/"multi_groups.jsonl")
        trace=[r for r in trace if r["step"]<=start]+[r for r in read_predictions(session/"train_metrics.jsonl") if "loss" in r and "entropy" in r]
    require([r["step"] for r in committed]==list(range(0,steps,2)) and [r["step"] for r in trace]==list(range(1,steps+1)),"Incomplete committed rollout trace")
    require(all(math.isfinite(r[k]) for r in trace for k in ("loss","entropy","kl","grad_norm")),"Nonfinite training trace")
    used=0;by_domain=defaultdict(Counter)
    for i,r in enumerate(committed):
        groups=r["groups"]
        require(len(groups)==6 and [g["initial_id"] for g in groups]==[x["id"] for x in design["schedule"][i*6:(i+1)*6]],"Committed rollout schedule differs")
        require(all(g["mixed"] and g["accepted"] for g in groups) and r["generated_tokens"]==sum(g["generated_tokens"] for g in groups),"Uniform/invalid group entered update")
        used+=r["generated_tokens"]
        for g in groups:
            c=by_domain[g["domain"]];c.update(groups=1,answers=4,raw_correct=sum(s["correct"] for s in g["samples"]),
                truncated=sum(s["truncated"] for s in g["samples"]),tokens=g["generated_tokens"],penalized=sum(s["penalty"]<0 for s in g["samples"]))
    require(used<=accepted_tokens,"Accepted token accounting differs")
    return dict(candidate_groups=len(candidates),candidates_mixed=sum(r["mixed"] for r in candidates),
                committed_rollouts=len(committed),mixed_groups=len(committed)*6,generated_tokens=spent,
                discarded_tokens=discarded,accepted_but_unused_tokens=accepted_tokens-used,committed_tokens=used,
                by_domain={k:dict(v) for k,v in by_domain.items()},remaining_token_budget=design["token_budget"]-spent,
                tokens_per_committed_group=spent/(len(committed)*6) if committed else None)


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
    from src.training.dapo_mechanisms import DynamicSamplingBudgetExhausted
    from src.training.mixed_group_dapo import ComputeBudget,MixedDAPOTrainer,ShapedMixedReward
    status_path=ROOT/"status.json"
    if status_path.is_file():
        status=mid.read(status_path);require(status["gate"]=="comparison_ready" and file_sha256(ROOT/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"Existing result changed/unusable")
        print(json.dumps(status,indent=2));return
    s=design["settings"];path=mid.verified_model_path(s);set_seed(s["seed"])
    model,tok=load_base(path);model=attach_lora(model,s["lora"]);model.enable_input_require_grads();initial=capture_trainable(model)
    records={r["id"]:r for r in design["schedule"]}
    for rows in design["alternatives"].values():records.update({r["id"]:r for r in rows})
    make=lambda r:dict(record_id=r["id"],prompt=prompt(tok,r,1024))
    data=Dataset.from_list([make(r) for r in design["schedule"]]);alternatives={k:[make(r) for r in v] for k,v in design["alternatives"].items()}
    args=GRPOConfig(output_dir=str(ROOT/"checkpoints"),per_device_train_batch_size=1,
        gradient_accumulation_steps=24,steps_per_generation=24,num_generations=4,num_iterations=2,
        epsilon=.2,epsilon_high=.28,loss_type="dapo",beta=s["beta"],scale_rewards="group",
        importance_sampling_level="token",mask_truncated_completions=False,max_prompt_length=1024,max_completion_length=1024,
        temperature=s["temperature"],top_p=1.,top_k=0,min_p=0.,repetition_penalty=1.,
        generation_kwargs={"eos_token_id":tok.eos_token_id,"use_cache":True},shuffle_dataset=False,
        max_steps=50,save_steps=10,save_total_limit=2,bf16=True,gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False},learning_rate=s["learning_rate"],lr_scheduler_type="constant",
        optim="adamw_torch",weight_decay=0.,seed=s["seed"],data_seed=s["seed"],disable_dropout=True,logging_steps=1,
        logging_nan_inf_filter=False,report_to=[],disable_tqdm=True,remove_unused_columns=False)
    ckpt_dir=ROOT/"checkpoints";last=get_last_checkpoint(str(ckpt_dir)) if ckpt_dir.is_dir() else None
    start=mid.read(Path(last)/"trainer_state.json")["global_step"] if last else 0
    require(0<=start<=50 and start%2==0,"Checkpoint not at group boundary")
    spent=sum(r["generated_tokens"] for r in all_candidate_rows());budget=ComputeBudget(design["token_budget"],spent)
    session=create_run_dir(ROOT/"sessions","train");write_json(session/"resume.json",dict(step=start,checkpoint=last,prior_spend=spent))
    reason="max_steps"
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge:
        scorer=ShapedMixedReward(records,tok.eos_token_id,bridge,maximum=1024,buffer=SOFT_BUFFER)
        trainer=MixedDAPOTrainer(model=model,args=args,settings=s,arm="E4",session=session,
            train_dataset=data,processing_class=tok,reward_funcs=scorer,alternatives=alternatives,budget=budget,
            callbacks=[LocalTrainingCallback(session,float("inf"))])
        write_json(ROOT/"recipe.json",dict(settings=s,trl=trainer.args.to_dict(),token_budget=design["token_budget"]))
        torch.cuda.reset_peak_memory_stats();started=time.perf_counter()
        try:
            if start<50:trainer.train(resume_from_checkpoint=last)
            else:trainer._load_from_checkpoint(last);trainer.state.global_step=start
        except DynamicSamplingBudgetExhausted as exc:
            reason=str(exc)
        steps=trainer.state.global_step
    require(steps%2==0 and (steps==50 or reason in ("token_budget","attempt_limit")),"Invalid stopped update boundary")
    summary=audit(design,steps);require(summary["generated_tokens"]==budget.spent,"Budget summary changed")
    deltas={n:(p.detach().cpu()-initial[n]).abs().max().item() for n,p in model.named_parameters() if n in initial}
    require(bool(deltas) and all(torch.isfinite(torch.tensor(list(deltas.values())))),"Nonfinite adapter parameters")
    dest=ROOT/"adapter";model.save_pretrained(dest,save_embedding_layers=False)
    saved=load_peft_weights(str(dest),device="cpu");live=get_peft_model_state_dict(model)
    require(saved.keys()==live.keys() and all(torch.equal(saved[k],live[k].detach().cpu()) for k in saved),"Adapter export differs")
    changed=sum(d>0 for d in deltas.values());initial_digest=hashlib.sha256("".join(tensor_sha256(v) for v in initial.values()).encode()).hexdigest()
    require(initial_digest==mid.read(mid.ROOT/"status.json")["initial_adapter_digest"],"Baseline and DAPO initialization differ")
    status=dict(**summary,steps=steps,planned_steps=50,stop_reason=reason,token_budget=design["token_budget"],
        changed_tensors=changed,initial_adapter_digest=initial_digest,adapter_sha256=file_sha256(dest/"adapter_model.safetensors"),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),last_session_seconds=time.perf_counter()-started,
        gate="comparison_ready" if steps and changed else "review_no_policy_signal")
    write_json(status_path,status);print(json.dumps(status,indent=2),flush=True)


def evaluate(design):
    """Same decoding seeds and judge as the frozen GRPO baseline."""
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base,prompt
    from src.training.mixed_group_grpo import MixedReward
    status=mid.read(ROOT/"status.json");require(status["gate"]=="comparison_ready" and file_sha256(ROOT/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"No valid DAPO adapter")
    dest=ROOT/"evaluation"/"DAPO";dest.mkdir(parents=True,exist_ok=True)
    import_module("56_prepare_mixed_pool").stable_file(dest/"identity.json",dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=status["adapter_sha256"],draws=4,policy="DAPO"))
    path=dest/"predictions.jsonl";rows=read_predictions(path,repair_partial_last_line=True);panel=design["development"]
    require([r["id"] for r in rows]==[r["id"] for r in panel[:len(rows)]] and all(len(r["samples"])==4 for r in rows),"Invalid saved predictions")
    if len(rows)==len(panel):return
    s=design["settings"];model,tok=load_base(mid.verified_model_path(s));model=PeftModel.from_pretrained(model,str(ROOT/"adapter"),is_trainable=False);model.eval();torch.cuda.reset_peak_memory_stats()
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge,torch.inference_mode():
        scorer=MixedReward({r["id"]:r for r in panel},tok.eos_token_id,bridge)
        for r in panel[len(rows):]:
            start=time.perf_counter();set_seed(int(hashlib.sha256(f"{s['seed']}:{r['id']}:0".encode()).hexdigest()[:8],16))
            ids=tok.encode(prompt(tok,r,1024),add_special_tokens=False,return_tensors="pt").cuda().repeat(4,1)
            generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=True,temperature=s["temperature"],
                top_p=1.,top_k=0,min_p=0.,repetition_penalty=1.,max_new_tokens=1024,eos_token_id=tok.eos_token_id,
                pad_token_id=tok.pad_token_id,use_cache=True)[:,ids.shape[1]:]
            sequences=[]
            for seq in generated.tolist():
                if tok.eos_token_id in seq:seq=seq[:seq.index(tok.eos_token_id)+1]
                sequences.append(seq)
            scorer([tok.decode(seq,skip_special_tokens=True) for seq in sequences],sequences,[r["id"]]*4)
            append_prediction(path,dict(id=r["id"],domain=r["domain"],eos_token_id=tok.eos_token_id,
                samples=[dict(sample,token_ids=seq) for sample,seq in zip(scorer.samples,sequences,strict=True)],
                seconds=time.perf_counter()-start,peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r);print(f"DAPO: {len(rows)}/{len(panel)}",flush=True)


def report(design):
    import numpy as np
    from src.training.mixed_group_grpo import MixedReward
    status=mid.read(ROOT/"status.json");panel=design["development"];records={r["id"]:r for r in panel}
    require(status["gate"]=="comparison_ready" and all(status[k]==v for k,v in audit(design,status["steps"]).items()),"DAPO training audit differs")
    dest=ROOT/"evaluation"/"DAPO"
    require(mid.read(dest/"identity.json")==dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=status["adapter_sha256"],draws=4,policy="DAPO"),"DAPO evaluation identity differs")
    policies={}
    for label in ("Base","GRPO"):
        path=mid.ROOT/"evaluation"/label/"predictions.jsonl"
        require(file_sha256(path)==design["baseline_prediction_sha256"][label],"Archived prediction changed")
        policies[label]=read_predictions(path)
    rows=read_predictions(dest/"predictions.jsonl");require([r["id"] for r in rows]==[r["id"] for r in panel],"DAPO evaluation incomplete")
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge:
        for r in rows:
            require(len(r["samples"])==4,"Incomplete DAPO group")
            scorer=MixedReward(records,r["eos_token_id"],bridge);scorer([s["completion"] for s in r["samples"]],[s["token_ids"] for s in r["samples"]],[r["id"]]*4)
            require(all(all(a[k]==v for k,v in b.items()) for a,b in zip(r["samples"],scorer.samples,strict=True)),"DAPO regrade differs")
    policies["DAPO"]=rows;summaries={};paired={}
    for domain in ("all","gsm8k","math"):
        filtered={k:[r for r in rows if domain=="all" or r["domain"]==domain] for k,rows in policies.items()}
        summaries[domain]={k:mid.metrics(rows) for k,rows in filtered.items()}
        paired[domain]={}
        for ref in ("Base","GRPO"):
            a,b=(np.array([sum(mid.primary(s) for s in r["samples"]) for r in filtered[k]]) for k in (ref,"DAPO"))
            ids=np.random.default_rng(design["settings"]["seed"]).integers(len(a),size=(10000,len(a)))
            paired[domain]["DAPO_minus_"+ref]={name:dict(delta_pp=float(100*d.mean()),paired_bootstrap95_pp=(100*np.quantile(d[ids].mean(axis=1),[.025,.975])).tolist()) for name,d in (("pass_at_1",(b-a)/4),("pass_at_4",(b>0).astype(int)-(a>0).astype(int)))}
    write_json(ROOT/"results.json",dict(training=dict(GRPO=mid.read(mid.ROOT/"status.json"),DAPO=status),development=summaries,paired=paired,
        comparison=dict(max_generation_budget=design["token_budget"],stop_reason=status["stop_reason"],equal_steps=status["steps"]==50,
                        near_token_cap=status["remaining_token_budget"]<CAPACITY,scope="same 53 development questions; not official test")))
    print(json.dumps(dict(development=summaries,paired=paired),indent=2),flush=True)


if __name__=="__main__":
    os.chdir(PROJECT_ROOT)
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=("plan","train","evaluate","report","run"));action=parser.parse_args().action
    design=prepare()
    if action=="plan":print(json.dumps(dict(planned_steps=50,token_budget=design["token_budget"],groups_per_rollout=6,answers_per_group=4,
        max_attempts=MAX_ATTEMPTS,overlong_threshold=896,dev_questions=53,dev_answers=212),indent=2))
    elif action=="run":
        for stage in ("train","evaluate","report"):subprocess.run([sys.executable,str(Path(__file__).resolve()),stage],check=True)
    else:
        from filelock import FileLock
        with FileLock(str(ROOT/".run.lock"),timeout=0):
            if action=="train":train(design)
            elif action=="evaluate":evaluate(design)
            else:report(design)
