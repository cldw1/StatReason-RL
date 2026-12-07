"""Controlled token-level loss continuation: identical 50-step parent and 200-step schedule."""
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

scale = import_module("62_scale_mixed_grpo")
mid, hold, pool = scale.mid, scale.hold, scale.pool
ROOT = PROJECT_ROOT / "outputs/mixed_token_loss_long_v1"
TARGET = 200
PARENT = 50
LABEL = "TokenLoss200"
require = mid.require


def controlled_config(s, eos):
    """Only native loss_type differs from the frozen 200-step GRPO config."""
    return dict(per_device_train_batch_size=1, gradient_accumulation_steps=24,
        steps_per_generation=24, num_generations=4, num_iterations=2,
        epsilon=.2, epsilon_high=.2, loss_type="dapo", beta=s["beta"], scale_rewards="group",
        importance_sampling_level="token", mask_truncated_completions=False, max_prompt_length=1024,
        max_completion_length=1024, temperature=s["temperature"], top_p=1., top_k=0, min_p=0., repetition_penalty=1.,
        generation_kwargs={"eos_token_id":eos,"use_cache":True}, shuffle_dataset=False,
        max_steps=TARGET, save_steps=10, save_total_limit=2, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False}, learning_rate=s["learning_rate"], lr_scheduler_type="constant",
        optim="adamw_torch", weight_decay=0., seed=s["seed"], data_seed=s["seed"], disable_dropout=True, logging_steps=1,
        logging_nan_inf_filter=False, report_to=[], disable_tqdm=True, remove_unused_columns=False, ignore_data_skip=False)


def check_config(s, baseline):
    candidate=controlled_config(s, baseline["generation_kwargs"]["eos_token_id"])
    differences={k:(baseline[k],v) for k,v in candidate.items() if baseline[k]!=v}
    require(differences=={"loss_type":("grpo","dapo")},f"Unexpected treatment: {differences}")
    return candidate


def prepare():
    base=scale.prepare();dest=scale.stage_dir(TARGET)
    status=mid.read(dest/"status.json");result=mid.read(dest/"results.json")
    require(status==result["training"] and status["steps"]==TARGET and status["gate"]=="comparison_ready", "200-step baseline incomplete")
    require(all(status[k]==v for k,v in scale.audit(base,TARGET).items()),"Long baseline trace changed")
    require(file_sha256(dest/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"Baseline adapter changed")
    require(scale.checkpoint_hashes(scale.BOOT)==base["bootstrap_sha256"],"Common checkpoint changed")
    config=check_config(base["settings"],mid.read(dest/"recipe.json")["trl"])
    archives={}
    for label,path in (("Base",mid.ROOT/"evaluation/Base/predictions.jsonl"),("GRPO200",dest/"evaluation/predictions.jsonl")):
        rows=read_predictions(path)
        require([r["id"] for r in rows]==[r["id"] for r in base["development"]] and all(len(r["samples"])==4 for r in rows),"Baseline predictions incomplete")
        for domain in ("all","gsm8k","math"):
            require(mid.metrics([r for r in rows if domain=="all" or r["domain"]==domain])==result["development"][domain][label],"Baseline metric changed")
        archives[label]=dict(path=str(path.relative_to(PROJECT_ROOT)),sha256=file_sha256(path))
    design=dict(settings=dict(base["settings"],profile="mixed_token_loss_long_v1"),schedule=base["schedule"],development=base["development"],
        math_packages=base["math_packages"],bootstrap_sha256=base["bootstrap_sha256"],baseline_design_sha256=file_sha256(scale.ROOT/"design.json"),
        baseline_results_sha256=file_sha256(dest/"results.json"),baseline_predictions=archives,config=config,
        source_hashes={p:file_sha256(PROJECT_ROOT/p) for p in ("scripts/65_run_mixed_token_loss.py","src/training/mixed_group_grpo.py")},
        comparison="Shared original GRPO steps 1-50; steps 51-200 same fixed schedule, V1 + symbolic reward, only native loss_type grpo -> dapo (token-level normalization). No dynamic sampling or shaping. Equal updates, not identical generated token counts.")
    pool.stable_file(ROOT/"design.json",design)
    return design


def audit(design):
    from src.training.group_rewards import relative_advantages
    rows,trace=scale.committed_logs(ROOT,TARGET)
    require([r["step"] for r in rows]==list(range(PARENT,TARGET,2)) and [r["step"] for r in trace]==list(range(PARENT+1,TARGET+1)),"Incomplete committed branch")
    require(all(math.isfinite(r[k]) for r in trace for k in ("loss","entropy","kl","grad_norm")),"Nonfinite branch trace")
    observed_tokens=0
    for session in sorted((ROOT/"sessions").glob("*")):
        current=read_predictions(session/"multi_groups.jsonl");observed_tokens+=sum(r["generated_tokens"] for r in current)
        if current:
            resume=mid.read(session/"resume_verified.json");start=mid.read(session/"resume.json")["step"]
            require(resume["step"]==resume["scheduler_step"]==start and resume["optimizer_tensors"]==224 and resume["first_questions"]==[g["id"] for g in current[0]["groups"]],"Missing resume audit")
    by_domain={d:Counter() for d in ("gsm8k","math")}
    for row in rows:
        groups=row["groups"]
        require(len(groups)==row["questions"]==6 and [g["id"] for g in groups]==scale.expected_ids(design["schedule"],row["step"]),"Unexpected branch schedule")
        require(row["generated_tokens"]==sum(g["generated_tokens"] for g in groups),"Branch token mismatch")
        for g in groups:
            samples=g["samples"];raw=[s["reward"] for s in samples]
            require(len(raw)==4 and all(v in (0.,1.) for v in raw) and all(s["id"]==g["id"] and s["domain"]==g["domain"] and s["reward"]==float(s["correct"]) for s in samples),"Raw reward mismatch")
            require(g["mixed"]==(min(raw)!=max(raw)) and g["generated_tokens"]==sum(s["length"] for s in samples),"Group accounting differs")
            require(all(math.isclose(a,b,abs_tol=1e-5) for a,b in zip(g["advantages"],relative_advantages(raw)["advantages"],strict=True)),"Advantage differs")
            by_domain[g["domain"]].update(groups=1,answers=4,mixed=int(g["mixed"]),correct=int(sum(raw)),tokens=g["generated_tokens"],truncated=sum(s["truncated"] for s in samples))
    old_rows,old_trace=scale.committed_logs(mid.ROOT,PARENT)
    added=sum(r["generated_tokens"] for r in rows);mixed=sum(v["mixed"] for v in by_domain.values())
    require(observed_tokens>=added,"Observed generation cost below committed cost")
    return dict(steps=TARGET,shared_steps=PARENT,additional_steps=TARGET-PARENT,total_questions=600,total_answers=2400,
        added_questions=450,added_answers=1800,additional_generated_tokens=added,observed_branch_generated_tokens=observed_tokens,
        replayed_logged_tokens=observed_tokens-added,additional_mixed_groups=mixed,by_domain={k:dict(v) for k,v in by_domain.items()},
        branch_metrics=dict(entropy_first10=sum(r["entropy"] for r in trace[:10])/10,entropy_last10=sum(r["entropy"] for r in trace[-10:])/10,
            mean_high_clip=sum(r["clip_ratio/high_mean"] for r in trace)/len(trace),mean_kl=sum(r["kl"] for r in trace)/len(trace)),
        longitudinal_10_steps=scale.trajectory(old_rows+rows,old_trace+trace,TARGET))


def train(design):
    import torch
    from datasets import Dataset
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig
    from src.models.lora import attach_lora
    from src.training.callbacks import LocalTrainingCallback
    from src.training.gsm8k_reproduction import load_base,prompt
    from src.training.mixed_group_grpo import MixedGroupTrainer,MixedReward

    status_path=ROOT/"status.json"
    if status_path.is_file():
        status=mid.read(status_path)
        require(status["gate"]=="comparison_ready" and file_sha256(ROOT/"adapter/adapter_model.safetensors")==status["adapter_sha256"] and all(status[k]==v for k,v in audit(design).items()),"Existing branch changed")
        return
    ckpt=ROOT/"checkpoints"
    last=Path(get_last_checkpoint(str(ckpt)) or scale.BOOT) if ckpt.is_dir() else scale.BOOT
    start=mid.read(last/"trainer_state.json")["global_step"];require(PARENT<=start<=TARGET and start%2==0,"Bad resume boundary")
    scale.checkpoint_hashes(last);start_weights=load_peft_weights(str(last),device="cpu")
    parent_weights=load_peft_weights(str(scale.BOOT),device="cpu")
    s=design["settings"];path=mid.verified_model_path(s);set_seed(s["seed"])
    model,tok=load_base(path);model=attach_lora(model,s["lora"]);model.enable_input_require_grads()
    require(controlled_config(s,tok.eos_token_id)==design["config"],"Generation config changed")
    data=Dataset.from_list([dict(record_id=r["id"],prompt=prompt(tok,r,1024)) for r in design["schedule"]])
    args=GRPOConfig(output_dir=str(ckpt),**design["config"])
    session=create_run_dir(ROOT/"sessions","train");write_json(session/"resume.json",dict(step=start,checkpoint=str(last)))

    class ScheduledTokenLossTrainer(MixedGroupTrainer):
        checked_resume=False

        def _generate_and_score_completions(self,inputs):
            step=self.state.global_step;expected=scale.expected_ids(design["schedule"],step)
            require([x["record_id"] for x in inputs]==[k for k in expected for _ in range(4)],"Native resume schedule differs")
            if not self.checked_resume:
                live=get_peft_model_state_dict(self.accelerator.unwrap_model(self.model))
                require(step==start and live.keys()==start_weights.keys() and all(torch.equal(live[k].detach().cpu(),start_weights[k]) for k in live),"Parent adapter not restored")
                steps=[float(o["step"]) for o in self.optimizer.state.values() if "step" in o]
                scheduler=getattr(self.lr_scheduler,"scheduler",self.lr_scheduler)
                require(len(steps)==len(start_weights)==224 and all(v==start for v in steps) and scheduler.last_epoch==start,"Optimizer/scheduler not restored")
                write_json(session/"resume_verified.json",dict(step=step,optimizer_tensors=len(steps),scheduler_step=scheduler.last_epoch,first_questions=expected,adapter_sha256=file_sha256(last/"adapter_model.safetensors")))
                self.checked_resume=True
            return super()._generate_and_score_completions(inputs)

    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge:
        scorer=MixedReward({r["id"]:r for r in design["schedule"]},tok.eos_token_id,bridge)
        trainer=ScheduledTokenLossTrainer(model=model,args=args,settings=s,arm="E3",session=session,train_dataset=data,
            processing_class=tok,reward_funcs=scorer,callbacks=[LocalTrainingCallback(session,float("inf"))])
        require(trainer.epsilon_low==trainer.epsilon_high==.2 and trainer.loss_type=="dapo","Native trainer ignored token-level loss")
        write_json(ROOT/"recipe.json",dict(settings=s,trl=trainer.args.to_dict(),design_sha256=file_sha256(ROOT/"design.json")))
        torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        if start<TARGET:
            trainer.train(resume_from_checkpoint=str(last));require(trainer.checked_resume,"No resume verification")
        else:trainer._load_from_checkpoint(str(last));trainer.state.global_step=start
        require(trainer.state.global_step==TARGET,"Branch training incomplete")
    summary=audit(design)
    model.save_pretrained(ROOT/"adapter",save_embedding_layers=False)
    saved=load_peft_weights(str(ROOT/"adapter"),device="cpu");live=get_peft_model_state_dict(model)
    require(saved.keys()==live.keys()==parent_weights.keys() and all(torch.equal(saved[k],live[k].detach().cpu()) and torch.isfinite(saved[k]).all() for k in saved),"Adapter export differs")
    changed=sum(not torch.equal(saved[k],parent_weights[k]) for k in saved);require(changed>0 and summary["additional_mixed_groups"]>0,"No effective updates")
    status=dict(**summary,changed_tensors_since_parent=changed,adapter_sha256=file_sha256(ROOT/"adapter/adapter_model.safetensors"),
        peak_allocated_bytes=torch.cuda.max_memory_allocated(),last_session_seconds=time.perf_counter()-began,gate="comparison_ready")
    write_json(status_path,status);print(json.dumps(status,indent=2),flush=True)


def evaluate(design):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base,prompt
    from src.training.mixed_group_grpo import MixedReward
    status=mid.read(ROOT/"status.json");require(status["gate"]=="comparison_ready" and file_sha256(ROOT/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"Missing verified branch")
    dest=ROOT/"evaluation";dest.mkdir(parents=True,exist_ok=True)
    pool.stable_file(dest/"identity.json",dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=status["adapter_sha256"],draws=4,policy=LABEL))
    path=dest/"predictions.jsonl";rows=read_predictions(path,repair_partial_last_line=True);panel=design["development"]
    require([r["id"] for r in rows]==[r["id"] for r in panel[:len(rows)]] and all(len(r["samples"])==4 for r in rows),"Prediction prefix differs")
    if len(rows)==len(panel):return
    s=design["settings"];model,tok=load_base(mid.verified_model_path(s));model=PeftModel.from_pretrained(model,str(ROOT/"adapter"),is_trainable=False);model.eval();torch.cuda.reset_peak_memory_stats()
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge,torch.inference_mode():
        scorer=MixedReward({r["id"]:r for r in panel},tok.eos_token_id,bridge)
        for r in panel[len(rows):]:
            began=time.perf_counter();set_seed(int(hashlib.sha256(f"{s['seed']}:{r['id']}:0".encode()).hexdigest()[:8],16))
            ids=tok.encode(prompt(tok,r,1024),add_special_tokens=False,return_tensors="pt").cuda().repeat(4,1)
            generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=True,temperature=s["temperature"],top_p=1.,top_k=0,min_p=0.,repetition_penalty=1.,max_new_tokens=1024,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True)[:,ids.shape[1]:]
            sequences=[seq[:seq.index(tok.eos_token_id)+1] if tok.eos_token_id in seq else seq for seq in generated.tolist()]
            scorer([tok.decode(seq,skip_special_tokens=True) for seq in sequences],sequences,[r["id"]]*4)
            append_prediction(path,dict(id=r["id"],domain=r["domain"],eos_token_id=tok.eos_token_id,samples=[dict(sample,token_ids=seq) for sample,seq in zip(scorer.samples,sequences,strict=True)],seconds=time.perf_counter()-began,peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r);print(f"{LABEL}: {len(rows)}/{len(panel)}",flush=True)


def length_diagnostics(rows, training):
    """Descriptive length buckets; weighting shares are not measured gradient norms."""
    stats={}
    for row in rows:
        items=[s for g in row["groups"] for s in g["samples"]] if training else row["samples"]
        total=sum(s["length"] for s in items)
        require(total>0,"Empty length trace")
        for sample in items:
            n=sample["length"]
            bucket="1–256" if n<=256 else ("257–512" if n<=512 else ("513–896" if n<=896 else "897–1024"))
            domain=sample["domain"]
            for key in ("all",domain):
                c=stats.setdefault(key,{}).setdefault(bucket,Counter())
                c.update(answers=1,tokens=n,correct=int(sample["correct"] if training else mid.primary(sample)),truncated=int(sample["truncated"]))
                if training:
                    c["sequence_weight"]+=1/len(items)
                    c["token_weight"]+=n/total
    out={}
    for domain,buckets in stats.items():
        out[domain]={}
        for key,c in buckets.items():
            item=dict(c,accuracy=c["correct"]/c["answers"],mean_tokens=c["tokens"]/c["answers"])
            if training:item["relative_token_to_sequence_weight"]=c["token_weight"]/c["sequence_weight"]
            out[domain][key]=item
    return out


def report(design):
    from src.training.mixed_group_grpo import MixedReward
    status=mid.read(ROOT/"status.json");require(status["gate"]=="comparison_ready" and all(status[k]==v for k,v in audit(design).items()),"Branch audit differs")
    panel=design["development"];records={r["id"]:r for r in panel};dest=ROOT/"evaluation"
    require(mid.read(dest/"identity.json")==dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=status["adapter_sha256"],draws=4,policy=LABEL),"Evaluation identity differs")
    new=read_predictions(dest/"predictions.jsonl");require([r["id"] for r in new]==[r["id"] for r in panel],"Evaluation incomplete")
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge:
        for r in new:
            require(len(r["samples"])==4,"Missing draws")
            scorer=MixedReward(records,r["eos_token_id"],bridge);scorer([s["completion"] for s in r["samples"]],[s["token_ids"] for s in r["samples"]],[r["id"]]*4)
            require(all(all(a[k]==v for k,v in b.items()) for a,b in zip(r["samples"],scorer.samples,strict=True)),"Regrade differs")
    policies={}
    for label,archive in design["baseline_predictions"].items():
        p=PROJECT_ROOT/archive["path"];require(file_sha256(p)==archive["sha256"],"Archived predictions changed");policies[label]=read_predictions(p)
    policies[LABEL]=new;summaries={};pairs={}
    for domain in ("all","gsm8k","math"):
        subset={k:[r for r in rows if domain=="all" or r["domain"]==domain] for k,rows in policies.items()}
        summaries[domain]={k:mid.metrics(rows) for k,rows in subset.items()};pairs[domain]={f"{LABEL}_minus_{ref}":hold.compare(subset[ref],subset[LABEL],design["settings"]["seed"]) for ref in ("Base","GRPO200")}
    base=mid.read(scale.stage_dir(TARGET)/"status.json");base_windows=base["longitudinal_10_steps"][5:];branch_windows=status["longitudinal_10_steps"][5:]
    require(len(base_windows)==len(branch_windows)==15,"Unmatched trajectory")
    comparisons=[dict(step_end=a["step_end"],base_entropy=a["entropy_mean"],token_loss_entropy=b["entropy_mean"],base_zero=a["zero_variance_group_rate"],token_loss_zero=b["zero_variance_group_rate"],base_high_clip=a["clip_high_mean"],token_loss_high_clip=b["clip_high_mean"]) for a,b in zip(base_windows,branch_windows,strict=True)]
    base_rows,_=scale.committed_logs(scale.ROOT,TARGET);base_rows=[r for r in base_rows if r["step"]>=PARENT]
    token_rows,_=scale.committed_logs(ROOT,TARGET)
    lengths=dict(training={"GRPO200":length_diagnostics(base_rows,True),LABEL:length_diagnostics(token_rows,True)},
        development={k:length_diagnostics(rows,False) for k,rows in policies.items()})
    write_json(ROOT/"results.json",dict(training=status,development=summaries,paired=pairs,trajectory_comparison=comparisons,length_diagnostics=lengths,
        branch_comparison=dict(baseline_tokens=base["additional_generated_tokens"],token_loss_tokens=status["additional_generated_tokens"],baseline_mixed=base["additional_mixed_groups"],token_loss_mixed=status["additional_mixed_groups"],baseline_mean_high_clip=sum(r["clip_high_mean"] for r in base_windows)/15,token_loss_mean_high_clip=status["branch_metrics"]["mean_high_clip"]),scope=design["comparison"]+" Original 53-question development panel only."))
    print(json.dumps(dict(development=summaries,paired=pairs,branch_comparison=mid.read(ROOT/"results.json")["branch_comparison"]),indent=2),flush=True)


if __name__=="__main__":
    os.chdir(PROJECT_ROOT);parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=("plan","train","evaluate","report","run"));action=parser.parse_args().action
    design=prepare()
    if action=="plan":print(json.dumps(dict(shared_steps=50,branch_steps=150,total_steps=200,questions=450,answers=1800,epsilon_low=.2,epsilon_high=.2,baseline_loss="grpo",experiment_loss="dapo",dynamic_sampling=False,shaping=False,dev_questions=53,dev_answers=212),indent=2))
    elif action=="run":
        for stage in ("train","evaluate","report"):subprocess.run([sys.executable,str(Path(__file__).resolve()),stage],check=True)
    else:
        from filelock import FileLock
        with FileLock(str(ROOT/".run.lock"),timeout=0):{"train":train,"evaluate":evaluate,"report":report}[action](design)
