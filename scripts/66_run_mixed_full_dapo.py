"""E4 full DAPO continuation of GRPO50; same bounded stage100 as E2."""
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
from src.evaluation.storage import append_prediction, read_predictions
from src.rewards.mixed_math_bridge import MathBridge
from src.utils.artifacts import create_run_dir, file_sha256, write_json

scale = import_module("62_scale_mixed_grpo")
clip = import_module("63_run_mixed_clip_higher")
dynamic = import_module("64_run_mixed_dynamic_sampling")
from src.third_party.datawhale_dapo import soft_overlong_penalty
mid, hold, pool = scale.mid, scale.hold, scale.pool
ROOT = PROJECT_ROOT / "outputs/mixed_full_dapo_stage100_v1"
PARENT, TARGET = 50, 100
CAPACITY = 4 * 1024
SOFT_BUFFER = 128
require = mid.require


def stratum(row):
    return (row["domain"], row.get("level") if row["domain"] == "math" else None)


def controlled_config(settings, baseline):
    config = clip.controlled_config(settings, baseline["generation_kwargs"]["eos_token_id"])
    config.update(epsilon_high=.28, loss_type="dapo", max_steps=TARGET)
    differences={k:(baseline[k],v) for k,v in config.items() if baseline[k]!=v}
    require(differences=={"epsilon_high":(.2,.28),"loss_type":("grpo","dapo")},f"Unexpected full-DAPO treatment: {differences}")
    return config


def prepare():
    base=dynamic.prepare()
    status,result=(mid.read(dynamic.ROOT/name) for name in ("status.json","results.json"))
    require(status==result["training"] and status["steps"]==TARGET and status["gate"]=="comparison_ready","Dynamic100 not verified")
    require(all(status[k]==v for k,v in dynamic.audit(base,TARGET).items()),"Dynamic ledger changed")
    require(file_sha256(dynamic.ROOT/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"Dynamic adapter changed")
    require(scale.checkpoint_hashes(scale.BOOT)==base["bootstrap_sha256"],"Common checkpoint changed")
    archives=dict(base["baseline_predictions"])
    path=dynamic.ROOT/"evaluation/predictions.jsonl";rows=read_predictions(path)
    require([r["id"] for r in rows]==[r["id"] for r in base["development"]] and all(len(r["samples"])==4 for r in rows),"Dynamic evaluation incomplete")
    for domain in ("all","gsm8k","math"):
        require(mid.metrics([r for r in rows if domain=="all" or r["domain"]==domain])==result["development"][domain]["Dynamic100"],"Dynamic metric changed")
    archives["Dynamic100"]=dict(path=str(path.relative_to(PROJECT_ROOT)),sha256=file_sha256(path))
    design=dict(settings=dict(base["settings"],profile="mixed_full_dapo_stage100_v1"),schedule=base["schedule"],
        alternatives=base["alternatives"],development=base["development"],math_packages=base["math_packages"],
        bootstrap_sha256=base["bootstrap_sha256"],config=controlled_config(base["settings"],base["config"]),
        token_budget=base["token_budget"],soft_buffer=SOFT_BUFFER,
        dynamic_design_sha256=file_sha256(dynamic.ROOT/"design.json"),dynamic_results_sha256=file_sha256(dynamic.ROOT/"results.json"),
        dynamic_baseline_cost=dict(generated_tokens=status["generated_tokens"],mixed_groups=status["mixed_groups"]),
        base100_results_sha256=base["base100_results_sha256"],baseline_predictions=archives,
        source_hashes={p:file_sha256(PROJECT_ROOT/p) for p in ("scripts/66_run_mixed_full_dapo.py","src/training/mixed_group_dapo.py","src/training/mixed_group_grpo.py","src/third_party/datawhale_dapo.py")},
        comparison="Shared GRPO50 parent; planned 50 more updates. Full DAPO: same dynamic filtering and frozen alternatives as Dynamic100, .28 upper clip, token-level loss, 896–1024 overlong shaping. Same 597003-token cap.")
    pool.stable_file(ROOT/"design.json",design)
    return design


def sessions():
    return sorted((ROOT/"sessions").glob("*"))


def candidate_rows():
    return [r for session in sessions() for r in read_predictions(session/"candidates.jsonl")]


def audit(design, steps):
    from src.training.dapo_mechanisms import raw_group_status
    from src.training.group_rewards import relative_advantages
    require(PARENT <= steps <= TARGET and steps%2 == 0,"Invalid update boundary")
    spent = dropped = accepted_tokens = 0
    all_rows, active = [], []
    candidates_by_domain = defaultdict(Counter)
    for session in sessions():
        resume = mid.read(session/"resume.json"); start = resume["step"]
        require(PARENT <= start <= steps and start%2 == 0 and resume["prior_spend"] == spent,"Resume ledger mismatch")
        current = read_predictions(session/"candidates.jsonl")
        active = [r for r in active if r["step"] < start]
        if current:
            verified = mid.read(session/"resume_verified.json")
            require(verified["step"] == verified["scheduler_step"] == start and verified["optimizer_tensors"] == 224 and
                verified["first_questions"] == scale.expected_ids(design["schedule"],start),"Resume was not verified")
        exp_step, exp_slot, exp_attempt = start, 0, 1
        for r in current:
            require((r["step"],r["slot"],r["attempt"]) == (exp_step,exp_slot,exp_attempt) and exp_step < TARGET,"Candidate order differs")
            original = design["schedule"][exp_step//2*6+exp_slot]
            allowed = [original]+design["alternatives"][original["id"]]
            require(1 <= exp_attempt <= len(allowed) and r["initial_id"] == original["id"] and r["id"] == allowed[exp_attempt-1]["id"],"Unexpected candidate")
            candidate = allowed[exp_attempt-1]
            require(stratum(candidate) == stratum(original) and r["domain"] == candidate["domain"],"Candidate stratum differs")
            samples = r["samples"]; raw = [s["raw_reward"] for s in samples]; tokens = r["generated_tokens"]
            require(len(raw) == 4 and all(v in (0.,1.) for v in raw) and all(s["id"] == r["id"] and s["domain"] == r["domain"] and s["raw_reward"] == float(s["correct"]) for s in samples),"Raw identity differs")
            for sample in samples:
                penalty=soft_overlong_penalty(sample["length"],max_tokens=1024,overlong_cache=design["soft_buffer"])
                require(math.isclose(sample["penalty"],penalty) and math.isclose(sample["reward"],sample["raw_reward"]+penalty),"Shaped reward differs")
            shaped=[sample["reward"] for sample in samples]
            flags = raw_group_status(raw)
            require(all(r[k] == v for k,v in flags.items()) and r["accepted"] == flags["mixed"],"Filter differs")
            require(tokens == sum(s["length"] for s in samples) and 0 < tokens <= CAPACITY,"Candidate tokens differ")
            require(len(r["advantages"]) == 4 and all(math.isclose(a,b,abs_tol=1e-5) for a,b in zip(r["advantages"],relative_advantages(shaped)["advantages"],strict=True)),"Advantage differs")
            require(spent+CAPACITY <= design["token_budget"],"Candidate exceeded reserved budget")
            spent += tokens
            require(r["cumulative_generated_tokens"] == spent,"Cumulative generated token mismatch")
            candidates_by_domain[r["domain"]].update(candidates=1,accepted=int(r["accepted"]),all_correct=int(r["all_correct"]),all_wrong=int(r["all_wrong"]),tokens=tokens,penalized=sum(s["penalty"]<0 for s in samples),penalized_correct=sum(s["correct"] and s["penalty"]<0 for s in samples),truncated=sum(s["truncated"] for s in samples))
            if r["accepted"]:
                accepted_tokens += tokens; exp_slot += 1; exp_attempt = 1
                if exp_slot == 6: exp_slot = 0; exp_step += 2
            else:
                dropped += tokens; exp_attempt += 1
        all_rows.extend(current);active.extend(current)
    committed, trace = scale.committed_logs(ROOT,steps)
    require([r["step"] for r in committed] == list(range(PARENT,steps,2)) and [r["step"] for r in trace] == list(range(PARENT+1,steps+1)),"Committed steps differ")
    require(all(math.isfinite(r[k]) for r in trace for k in ("loss","entropy","kl","grad_norm")),"Nonfinite training trace")
    accepted = {(r["step"],r["slot"]):r for r in active if r["accepted"]}
    used = 0; by_domain = defaultdict(Counter); seen = set()
    for r in committed:
        groups = r["groups"]
        require(len(groups) == r["questions"] == 6 and [g["initial_id"] for g in groups] == scale.expected_ids(design["schedule"],r["step"]),"Wrong committed slot group")
        require(r["generated_tokens"] == sum(g["generated_tokens"] for g in groups),"Committed token mismatch")
        for slot,g in enumerate(groups):
            require(g == accepted.get((r["step"],slot)) and g["id"] not in seen,"Unaccepted or duplicate committed group")
            seen.add(g["id"]); used += g["generated_tokens"]
            by_domain[g["domain"]].update(groups=1,answers=4,correct=sum(s["correct"] for s in g["samples"]),tokens=g["generated_tokens"],truncated=sum(s["truncated"] for s in g["samples"]),
                penalized=sum(s["penalty"]<0 for s in g["samples"]),penalized_correct=sum(s["correct"] and s["penalty"]<0 for s in g["samples"]),penalty_sum=sum(s["penalty"] for s in g["samples"]))
    require(used <= accepted_tokens and spent == dropped+accepted_tokens,"Token accounting differs")
    n = len(committed)*6
    old_rows,old_trace = scale.committed_logs(mid.ROOT,PARENT)
    window_end = steps//10*10
    # Scale's trajectory names reward_mean as raw; pass raw rewards explicitly.
    raw_committed=[dict(r,groups=[dict(g,samples=[dict(s,reward=s["raw_reward"]) for s in g["samples"]]) for g in r["groups"]]) for r in committed]
    windows = scale.trajectory(old_rows+[r for r in raw_committed if r["step"] < window_end],old_trace+[r for r in trace if r["step"] <= window_end],window_end)
    for w in windows:
        if w["step_end"]<=PARENT:
            w["shaped_reward_mean"]=w["raw_reward_mean"]
        else:
            samples=[s for r in committed if w["step_start"]-1<=r["step"]<w["step_end"] for g in r["groups"] for s in g["samples"]]
            require(len(samples)==120,"Incomplete shaped monitoring window")
            w["shaped_reward_mean"]=sum(s["reward"] for s in samples)/len(samples)
    return dict(steps=steps,shared_steps=PARENT,additional_steps=steps-PARENT,planned_steps=TARGET,committed_rollouts=len(committed),
        candidate_groups=len(all_rows),candidates_mixed=sum(r["accepted"] for r in all_rows),mixed_groups=n,
        generated_tokens=spent,discarded_tokens=dropped,accepted_but_unused_tokens=accepted_tokens-used,committed_tokens=used,
        remaining_token_budget=design["token_budget"]-spent,tokens_per_committed_group=spent/n if n else None,
        candidate_by_domain={k:dict(v) for k,v in candidates_by_domain.items()},committed_by_domain={k:dict(v) for k,v in by_domain.items()},
        longitudinal_10_steps=windows)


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
    from src.training.mixed_group_grpo import MixedReward
    from src.training.mixed_group_dapo import MixedDAPOTrainer,ComputeBudget,ShapedMixedReward
    from src.training.dapo_mechanisms import DynamicSamplingBudgetExhausted

    status_path = ROOT/"status.json"
    if status_path.is_file():
        s = mid.read(status_path)
        require(s["gate"] in ("comparison_ready","no_new_updates") and all(s[k] == v for k,v in audit(design,s["steps"]).items()) and file_sha256(ROOT/"adapter/adapter_model.safetensors") == s["adapter_sha256"],"Existing full-DAPO result differs")
        print(json.dumps(s,indent=2));return
    ckpt = ROOT/"checkpoints"
    last = Path(get_last_checkpoint(str(ckpt)) or scale.BOOT) if ckpt.is_dir() else scale.BOOT
    start = mid.read(last/"trainer_state.json")["global_step"]; require(PARENT <= start <= TARGET and start%2 == 0,"Unexpected checkpoint")
    scale.checkpoint_hashes(last)
    start_weights = load_peft_weights(str(last),device="cpu"); parent_weights = load_peft_weights(str(scale.BOOT),device="cpu")
    spent = sum(r["generated_tokens"] for r in candidate_rows()); budget = ComputeBudget(design["token_budget"],spent)
    s = design["settings"];set_seed(s["seed"])
    model,tok = load_base(mid.verified_model_path(s));model = attach_lora(model,s["lora"]);model.enable_input_require_grads()
    require(tok.eos_token_id == design["config"]["generation_kwargs"]["eos_token_id"],"EOS changed")
    records = {r["id"]:r for r in design["schedule"]}
    for rows in design["alternatives"].values():records.update({r["id"]:r for r in rows})
    make = lambda r:dict(record_id=r["id"],prompt=prompt(tok,r,1024))
    data = Dataset.from_list([make(r) for r in design["schedule"]])
    alternatives = {k:[make(r) for r in rows] for k,rows in design["alternatives"].items()}
    args = GRPOConfig(output_dir=str(ckpt),**design["config"])
    session = create_run_dir(ROOT/"sessions","train")
    write_json(session/"resume.json",dict(step=start,checkpoint=str(last),prior_spend=spent))

    class ScheduledFullDAPOTrainer(MixedDAPOTrainer):
        checked_resume = False

        def _generate_and_score_completions(self,inputs):
            step = self.state.global_step; expected = scale.expected_ids(design["schedule"],step)
            require([x["record_id"] for x in inputs] == [k for k in expected for _ in range(4)],"Native resume schedule differs")
            if not self.checked_resume:
                live = get_peft_model_state_dict(self.accelerator.unwrap_model(self.model))
                require(step == start and live.keys() == start_weights.keys() and all(torch.equal(live[k].detach().cpu(),start_weights[k]) for k in live),"Parent adapter not restored")
                optim_steps = [float(o["step"]) for o in self.optimizer.state.values() if "step" in o]
                scheduler = getattr(self.lr_scheduler,"scheduler",self.lr_scheduler)
                require(len(optim_steps) == len(start_weights) == 224 and all(v == start for v in optim_steps) and scheduler.last_epoch == start,"Optimizer/scheduler not restored")
                write_json(session/"resume_verified.json",dict(step=step,optimizer_tensors=len(optim_steps),scheduler_step=scheduler.last_epoch,first_questions=expected,adapter_sha256=file_sha256(last/"adapter_model.safetensors")))
                self.checked_resume = True
            return super()._generate_and_score_completions(inputs)

    reason = "max_steps"
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge:
        scorer = ShapedMixedReward(records,tok.eos_token_id,bridge,maximum=1024,buffer=design["soft_buffer"])
        trainer = ScheduledFullDAPOTrainer(model=model,args=args,settings=s,arm="E4",session=session,train_dataset=data,
            processing_class=tok,reward_funcs=scorer,alternatives=alternatives,budget=budget,callbacks=[LocalTrainingCallback(session,float("inf"))])
        require(trainer.epsilon_low == .2 and trainer.epsilon_high == .28 and trainer.loss_type == "dapo","Native DAPO changed")
        write_json(ROOT/"recipe.json",dict(settings=s,trl=trainer.args.to_dict(),token_budget=design["token_budget"],design_sha256=file_sha256(ROOT/"design.json")))
        torch.cuda.reset_peak_memory_stats();began=time.perf_counter()
        try:
            if start < TARGET:
                trainer.train(resume_from_checkpoint=str(last));require(trainer.checked_resume,"No resume verification")
            else:
                trainer._load_from_checkpoint(str(last));trainer.state.global_step=start
        except DynamicSamplingBudgetExhausted as exc:
            reason = str(exc);require(trainer.checked_resume,"Budget stop before parent verification")
        steps = trainer.state.global_step
    require(steps%2 == 0 and (steps == TARGET or reason in ("token_budget","attempt_limit")),"Invalid termination")
    summary = audit(design,steps);require(summary["generated_tokens"] == budget.spent,"Budget changed")
    model.save_pretrained(ROOT/"adapter",save_embedding_layers=False)
    saved = load_peft_weights(str(ROOT/"adapter"),device="cpu");live = get_peft_model_state_dict(model)
    require(saved.keys() == live.keys() == parent_weights.keys() and all(torch.equal(saved[k],live[k].detach().cpu()) and torch.isfinite(saved[k]).all() for k in saved),"Adapter export differs")
    changed = sum(not torch.equal(saved[k],parent_weights[k]) for k in saved)
    require((steps == PARENT and changed == 0) or (steps > PARENT and changed > 0),"Adapter update does not match step count")
    status = dict(**summary,stop_reason=reason,token_budget=design["token_budget"],changed_tensors_since_parent=changed,
        adapter_sha256=file_sha256(ROOT/"adapter/adapter_model.safetensors"),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
        last_session_seconds=time.perf_counter()-began,gate="comparison_ready" if steps>PARENT else "no_new_updates")
    write_json(status_path,status);print(json.dumps(status,indent=2),flush=True)


def label(status):
    return f"FullDAPO{status['steps']}"


def identity(status):
    return dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=status["adapter_sha256"],draws=4,policy=label(status))


def evaluate(design):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base,prompt
    from src.training.mixed_group_grpo import MixedReward
    status = mid.read(ROOT/"status.json")
    if status["gate"] == "no_new_updates":return
    require(status["gate"] == "comparison_ready" and file_sha256(ROOT/"adapter/adapter_model.safetensors") == status["adapter_sha256"],"Missing verified adapter")
    dest = ROOT/"evaluation";dest.mkdir(parents=True,exist_ok=True);pool.stable_file(dest/"identity.json",identity(status))
    path = dest/"predictions.jsonl";rows = read_predictions(path,repair_partial_last_line=True);panel = design["development"]
    require([r["id"] for r in rows] == [r["id"] for r in panel[:len(rows)]] and all(len(r["samples"]) == 4 for r in rows),"Prediction prefix differs")
    if len(rows) == len(panel):return
    s = design["settings"];model,tok = load_base(mid.verified_model_path(s));model = PeftModel.from_pretrained(model,str(ROOT/"adapter"),is_trainable=False);model.eval();torch.cuda.reset_peak_memory_stats()
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge,torch.inference_mode():
        scorer = MixedReward({r["id"]:r for r in panel},tok.eos_token_id,bridge)
        for r in panel[len(rows):]:
            began = time.perf_counter();set_seed(int(hashlib.sha256(f"{s['seed']}:{r['id']}:0".encode()).hexdigest()[:8],16))
            ids = tok.encode(prompt(tok,r,1024),add_special_tokens=False,return_tensors="pt").cuda().repeat(4,1)
            generated = model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=True,temperature=s["temperature"],top_p=1.,top_k=0,min_p=0.,repetition_penalty=1.,max_new_tokens=1024,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True)[:,ids.shape[1]:]
            sequences = [seq[:seq.index(tok.eos_token_id)+1] if tok.eos_token_id in seq else seq for seq in generated.tolist()]
            scorer([tok.decode(seq,skip_special_tokens=True) for seq in sequences],sequences,[r["id"]]*4)
            append_prediction(path,dict(id=r["id"],domain=r["domain"],eos_token_id=tok.eos_token_id,samples=[dict(sample,token_ids=seq) for sample,seq in zip(scorer.samples,sequences,strict=True)],seconds=time.perf_counter()-began,peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r);print(f"{label(status)}: {len(rows)}/{len(panel)}",flush=True)


def report(design):
    from src.training.mixed_group_grpo import MixedReward
    status = mid.read(ROOT/"status.json");require(all(status[k] == v for k,v in audit(design,status["steps"]).items()),"Full-DAPO audit differs")
    # Match the exact completed update prefix for compute comparisons, even if capped.
    base_rows,_ = scale.committed_logs(scale.ROOT,status["steps"])
    base_rows = [r for r in base_rows if r["step"] >= PARENT]
    base_tokens = sum(r["generated_tokens"] for r in base_rows);base_mixed = sum(g["mixed"] for r in base_rows for g in r["groups"])
    full_cost = status["tokens_per_committed_group"];base_cost = base_tokens/base_mixed if base_mixed else None
    comparison = dict(equal_target_updates=status["steps"]==TARGET,matched_baseline_branch_steps=status["additional_steps"],
        baseline_generated_tokens=base_tokens,baseline_mixed_groups=base_mixed,baseline_tokens_per_mixed_group=base_cost,
        full_generated_tokens=status["generated_tokens"],full_committed_mixed_groups=status["mixed_groups"],full_tokens_per_mixed_group=full_cost,
        dynamic100_generated_tokens=design["dynamic_baseline_cost"]["generated_tokens"],dynamic100_mixed_groups=design["dynamic_baseline_cost"]["mixed_groups"],
        cost_reduction_fraction=1-full_cost/base_cost if base_cost and full_cost else None,
        candidate_acceptance_fraction=status["candidates_mixed"]/status["candidate_groups"] if status["candidate_groups"] else None,
        full_committed_group_mixed_fraction=1. if status["mixed_groups"] else None,
        baseline_committed_group_mixed_fraction=base_mixed/(len(base_rows)*6) if base_rows else None)
    summaries,pairs = {},{}
    if status["gate"] == "comparison_ready":
        panel = design["development"];records = {r["id"]:r for r in panel};dest = ROOT/"evaluation"
        require(mid.read(dest/"identity.json") == identity(status),"Evaluation identity differs")
        new = read_predictions(dest/"predictions.jsonl");require([r["id"] for r in new] == [r["id"] for r in panel],"Evaluation incomplete")
        with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge:
            for r in new:
                require(len(r["samples"]) == 4,"Missing draws")
                scorer = MixedReward(records,r["eos_token_id"],bridge);scorer([s["completion"] for s in r["samples"]],[s["token_ids"] for s in r["samples"]],[r["id"]]*4)
                require(all(all(a[k] == v for k,v in b.items()) for a,b in zip(r["samples"],scorer.samples,strict=True)),"Regrade differs")
        policies = {}
        for name,archive in design["baseline_predictions"].items():
            path = PROJECT_ROOT/archive["path"];require(file_sha256(path) == archive["sha256"],"Archived predictions changed");policies[name] = read_predictions(path)
        name = label(status);policies[name] = new
        for domain in ("all","gsm8k","math"):
            subset = {k:[r for r in rows if domain == "all" or r["domain"] == domain] for k,rows in policies.items()}
            summaries[domain] = {k:mid.metrics(rows) for k,rows in subset.items()}
            pairs[domain] = {f"{name}_minus_{ref}":hold.compare(subset[ref],subset[name],design["settings"]["seed"]) for ref in ("Base","GRPO100","Dynamic100")}
    result = dict(training=status,development=summaries,paired=pairs,compute_comparison=comparison,
        scope=design["comparison"]+" Accuracy vs GRPO100 and Dynamic100 is equal-update only when target reached. Original 53-question development panel; no official test.")
    write_json(ROOT/"results.json",result);print(json.dumps(dict(training_steps=status["steps"],stop_reason=status["stop_reason"],development=summaries,paired=pairs,compute_comparison=comparison),indent=2),flush=True)


if __name__ == "__main__":
    os.chdir(PROJECT_ROOT);parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=("plan","train","evaluate","report","run"));action=parser.parse_args().action
    design=prepare()
    if action == "plan":
        print(json.dumps(dict(shared_steps=PARENT,planned_steps=TARGET,new_updates=50,planned_mixed_groups=150,token_budget=design["token_budget"],reserves=sum(len(v) for v in design["alternatives"].values()),attempt_range=[min(len(v)+1 for v in design["alternatives"].values()),max(len(v)+1 for v in design["alternatives"].values())],loss="dapo",epsilon_high=.28,shaping=True,overlong_threshold=896,dev_questions=53),indent=2))
    elif action == "run":
        for stage in ("train","evaluate","report"):subprocess.run([sys.executable,str(Path(__file__).resolve()),stage],check=True)
    else:
        from filelock import FileLock
        with FileLock(str(ROOT/".run.lock"),timeout=0):{"train":train,"evaluate":evaluate,"report":report}[action](design)
