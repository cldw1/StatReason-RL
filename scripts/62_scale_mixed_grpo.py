"""Continue the verified 50-step GRPO-V1 checkpoint to 100/200 total updates."""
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
from src.data.schema import question_key
from src.evaluation.storage import append_prediction, read_predictions
from src.rewards.mixed_math_bridge import MathBridge
from src.utils.artifacts import create_run_dir, file_sha256, write_json

mid = import_module("58_train_mixed_mid")
hold = import_module("61_evaluate_mixed_holdout")
pool = import_module("56_prepare_mixed_pool")
dapo = import_module("59_run_mixed_dapo_budget")
ROOT = PROJECT_ROOT / "outputs/mixed_grpo_scaled_v1"
BOOT = mid.ROOT / "checkpoints/checkpoint-50"
TARGETS = (100, 200)
CHECKPOINT_FILES = ("adapter_model.safetensors", "adapter_config.json", "trainer_state.json", "optimizer.pt", "scheduler.pt", "rng_state.pth", "training_args.bin")
require = mid.require


def select_schedule(prefix, training, forbidden):
    """Keep the original epoch prefix; select fresh questions by stable train-only quotas."""
    require(len(prefix) == 150, "Expected original 150-question prefix")
    occupied = {question_key(r["question"]) for r in prefix} | set(forbidden)
    eligible = sorted(training, key=lambda r: hashlib.sha256(f"mixed-scale-v1:{r['id']}".encode()).hexdigest())
    rows = list(prefix)

    def take(domain, quota, level=None):
        out = []
        for r in eligible:
            key = question_key(r["question"])
            if r["domain"] != domain or (level is not None and r.get("level") != level) or key in occupied:
                continue
            occupied.add(key)
            out.append(r)
            if len(out) == quota:
                return out
        raise ValueError(f"Insufficient {domain} {level} reserve")

    # 50 more updates, then 100 more. Prefer level 2 at 60% of NEW MATH
    # questions; level 1 and level 3 remain represented. No score-based filtering.
    for gsm_count, quotas in ((100, (5, 30, 15)), (200, (10, 60, 30))):
        gsm = take("gsm8k", gsm_count)
        math_rows = [r for level, count in enumerate(quotas, 1) for r in take("math", count, f"Level {level}")]
        math_rows.sort(key=lambda r: hashlib.sha256(f"mixed-scale-order-v1:{r['id']}".encode()).hexdigest())
        for i in range(gsm_count // 4):
            rows.extend(gsm[4*i:4*i+4] + math_rows[2*i:2*i+2])
    require(len(rows) == len({question_key(r["question"]) for r in rows}) == len({r["id"] for r in rows}) == 600, "Schedule not unique")
    return rows


def expected_ids(schedule, step):
    require(0 <= step < 200 and step % 2 == 0, "Expected a complete two-update rollout boundary")
    return [r["id"] for r in schedule[step//2*6:step//2*6+6]]


def stage_dir(target):
    return ROOT / f"stage{target}"


def checkpoint_hashes(path):
    require(all((path/f).is_file() for f in CHECKPOINT_FILES), f"Incomplete checkpoint {path}")
    return {f: file_sha256(path/f) for f in CHECKPOINT_FILES}


def prepare():
    h = hold.prepare()
    h_result = mid.read(hold.ROOT / "results.json")
    require(h_result["design_sha256"] == file_sha256(hold.ROOT / "design.json"), "Holdout design changed")
    for label in hold.POLICIES:
        p = hold.ROOT / "evaluation" / label / "predictions.jsonl"
        require(file_sha256(p) == h_result["prediction_sha256"][label], "Holdout predictions changed")
        rows = read_predictions(p)
        require([r["id"] for r in rows] == [r["id"] for r in h["panel"]], "Holdout incomplete")
        require(mid.metrics(rows) == h_result["holdout"]["all"][label], "Holdout metric changed")
    base = mid.prepare()
    status = mid.read(mid.ROOT / "status.json")
    require(h_result["holdout"]["all"]["GRPO"]["pass_at_1"] > h_result["holdout"]["all"]["Base"]["pass_at_1"] and
            h_result["holdout"]["all"]["GRPO"]["pass_at_1"] > h_result["holdout"]["all"]["GRPO_V2"]["pass_at_1"], "Current branch selection not supported")
    boot_hashes = checkpoint_hashes(BOOT)
    require(boot_hashes["adapter_model.safetensors"] == status["adapter_sha256"] and mid.read(BOOT / "trainer_state.json")["global_step"] == 50, "Bootstrap does not match evaluated GRPO")
    training = read_predictions(mid.POOL / "rl.jsonl")
    smoke = mid.read(mid.SMOKE / "design.json")["questions"]
    probe = mid.read(pool.PROBE / "design.json")["questions"]
    excluded = {question_key(r["question"]) for r in smoke + probe + base["development"] + h["panel"]}
    sampled_ids = {r["id"] for r in dapo.all_candidate_rows()}
    excluded.update(question_key(r["question"]) for r in training if r["id"] in sampled_ids)
    schedule = select_schedule(base["schedule"], training, excluded)
    require(not {question_key(r["question"]) for r in schedule} & {question_key(r["question"]) for r in base["development"] + h["panel"]}, "Evaluation overlap")
    archives = {k: file_sha256(mid.ROOT / "evaluation" / k / "predictions.jsonl") for k in ("Base", "GRPO")}
    design = dict(settings=dict(base["settings"], profile="mixed_grpo_scaled_v1"), schedule=schedule, development=base["development"],
                  math_packages=base["math_packages"], bootstrap_sha256=boot_hashes,
                  baseline_design_sha256=file_sha256(mid.ROOT / "design.json"), holdout_results_sha256=file_sha256(hold.ROOT / "results.json"),
                  baseline_predictions=archives, baseline_tokens=status["generated_tokens"], baseline_mixed=status["mixed_groups"],
                  source_hashes={p: file_sha256(PROJECT_ROOT/p) for p in ("scripts/62_scale_mixed_grpo.py", "src/training/mixed_group_grpo.py")},
                  training_reward="Original GSM8K V1 + symbolic MATH; keep native GRPO unchanged",
                  continuation="Resume native adapter/optimizer/scheduler/RNG from verified 50-step checkpoint, deterministic 600-question schedule with identical 150-question prefix; no holdout evaluation for checkpoint selection")
    pool.stable_file(ROOT / "design.json", design)
    return design


def committed_logs(root, target):
    rows, trace = [], []
    for session in sorted((root/"sessions").glob("*")):
        start = mid.read(session/"resume.json")["step"]
        current = read_predictions(session/"multi_groups.jsonl")
        if current and root == ROOT:
            restored = mid.read(session/"resume_verified.json")
            require(restored["step"] == restored["scheduler_step"] == start and restored["optimizer_tensors"] > 0 and [g["id"] for g in current[0]["groups"]] == restored["first_questions"], "Missing native resume verification")
        rows = [r for r in rows if r["step"] < start] + current
        trace = [r for r in trace if r["step"] <= start] + [r for r in read_predictions(session/"train_metrics.jsonl") if "loss" in r and "entropy" in r]
    return [r for r in rows if r["step"]<target], [r for r in trace if r["step"]<=target]


def trajectory(rows, trace, target):
    """Exactly aligned 10-update bins; zero variance is computed from real groups."""
    require([r["step"] for r in rows] == list(range(0,target,2)) and [r["step"] for r in trace] == list(range(1,target+1)), "Incomplete longitudinal trace")
    result=[]
    for first in range(0,target,10):
        groups=[g for r in rows if first<=r["step"]<first+10 for g in r["groups"]]
        steps=[r for r in trace if first<r["step"]<=first+10]
        samples=[s for g in groups for s in g["samples"]]
        require(len(groups)==30 and len(samples)==120 and len(steps)==10,"Unexpected monitoring window")
        result.append(dict(step_start=first+1,step_end=first+10,entropy_mean=sum(s["entropy"] for s in steps)/10,
            entropy_min=min(s["entropy"] for s in steps),entropy_max=max(s["entropy"] for s in steps),
            kl_mean=sum(s["kl"] for s in steps)/10,clip_high_mean=sum(s["clip_ratio/high_mean"] for s in steps)/10,
            clip_low_mean=sum(s["clip_ratio/low_mean"] for s in steps)/10,
            zero_variance_group_rate=sum(not g["mixed"] for g in groups)/len(groups),
            raw_reward_mean=sum(s["reward"] for s in samples)/len(samples),
            generated_tokens=sum(s["length"] for s in samples),mean_completion_tokens=sum(s["length"] for s in samples)/len(samples),
            truncation_rate=sum(s["truncated"] for s in samples)/len(samples)))
    return result


def audit(design, target):
    from src.training.group_rewards import relative_advantages
    rows,trace=committed_logs(ROOT,target)
    require([r["step"] for r in rows] == list(range(50, target, 2)) and [r["step"] for r in trace] == list(range(51, target+1)), "Missing or replayed committed updates")
    require(all(math.isfinite(r[k]) for r in trace for k in ("loss", "entropy", "kl", "grad_norm")), "Nonfinite training log")
    records = {r["id"]: r for r in design["schedule"]}
    stats = {}
    for row in rows:
        groups = row["groups"]
        require(len(groups) == row["questions"] == 6 and [g["id"] for g in groups] == expected_ids(design["schedule"], row["step"]), "Rollout used wrong questions")
        require(row["generated_tokens"] == sum(g["generated_tokens"] for g in groups), "Rollout token mismatch")
        for g in groups:
            samples = g["samples"]
            raw = [s["reward"] for s in samples]
            require(len(raw) == 4 and all(v in (0., 1.) for v in raw) and all(s["id"] == g["id"] and s["domain"] == g["domain"] and s["reward"] == float(s["correct"]) for s in samples), "Bad raw reward trace")
            require(g["mixed"] == (min(raw) != max(raw)) and g["generated_tokens"] == sum(s["length"] for s in samples), "Group accounting mismatch")
            require(all(math.isclose(a, b, abs_tol=1e-5) for a, b in zip(g["advantages"], relative_advantages(raw)["advantages"], strict=True)), "Advantage differs")
            key = g["domain"] if g["domain"] == "gsm8k" else records[g["id"]]["level"]
            stats.setdefault(key, Counter()).update(groups=1, mixed=int(g["mixed"]), answers=4, correct=int(sum(raw)), truncated=sum(s["truncated"] for s in samples), tokens=g["generated_tokens"])
    new_tokens = sum(r["generated_tokens"] for r in rows)
    new_mixed = sum(s["mixed"] for s in stats.values())
    old_rows,old_trace=committed_logs(mid.ROOT,50)
    return dict(steps=target, additional_steps=target-50, additional_questions=(target-50)*3, total_questions=target*3,
                total_answers=target*12, additional_generated_tokens=new_tokens, total_generated_tokens=design["baseline_tokens"]+new_tokens,
                additional_mixed_groups=new_mixed, total_mixed_groups=design["baseline_mixed"]+new_mixed, added_by_stratum={k: dict(v) for k, v in stats.items()},
                log_summary=dict(first10_entropy=sum(r["entropy"] for r in trace[:10])/10, last10_entropy=sum(r["entropy"] for r in trace[-10:])/10,
                                 mean_kl=sum(r["kl"] for r in trace)/len(trace)),
                longitudinal_10_steps=trajectory(old_rows+rows,old_trace+trace,target))


def train(design, target):
    import torch
    from datasets import Dataset
    from peft import get_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights
    from transformers import set_seed
    from transformers.trainer_utils import get_last_checkpoint
    from trl import GRPOConfig
    from src.models.lora import attach_lora
    from src.training.callbacks import LocalTrainingCallback
    from src.training.gsm8k_reproduction import load_base, prompt
    from src.training.mixed_group_grpo import MixedGroupTrainer, MixedReward

    dest = stage_dir(target)
    status_path = dest/"status.json"
    if status_path.is_file():
        status = mid.read(status_path)
        require(status["gate"] == "comparison_ready" and all(status[k] == v for k,v in audit(design,target).items()) and file_sha256(dest/"adapter/adapter_model.safetensors") == status["adapter_sha256"], "Existing stage differs")
        return
    if target == 200:
        require((stage_dir(100)/"results.json").is_file(), "Complete and review the 100-step stage first")
    ckpt = ROOT/"checkpoints"
    last = Path(get_last_checkpoint(str(ckpt)) or BOOT) if ckpt.is_dir() else BOOT
    start = mid.read(last/"trainer_state.json")["global_step"]
    require(50 <= start <= target and start % 2 == 0, "Resume step is beyond target or off rollout boundary")
    checkpoint_hashes(last)
    start_weights = load_peft_weights(str(last), device="cpu")
    earlier_steps = 50 if target == 100 else 100
    parent_weights = load_peft_weights(str(BOOT if target == 100 else stage_dir(100)/"adapter"), device="cpu")
    s = design["settings"]
    path = mid.verified_model_path(s)
    set_seed(s["seed"])
    model, tok = load_base(path)
    model = attach_lora(model, s["lora"])
    model.enable_input_require_grads()
    records = {r["id"]: r for r in design["schedule"]}
    data = Dataset.from_list([dict(record_id=r["id"], prompt=prompt(tok,r,1024)) for r in design["schedule"]])
    args = GRPOConfig(output_dir=str(ckpt), per_device_train_batch_size=1,
        gradient_accumulation_steps=24, steps_per_generation=24, num_generations=4, num_iterations=2,
        epsilon=.2, epsilon_high=.2, loss_type="grpo", beta=s["beta"], scale_rewards="group",
        importance_sampling_level="token", mask_truncated_completions=False, max_prompt_length=1024, max_completion_length=1024,
        temperature=s["temperature"], top_p=1., top_k=0, min_p=0., repetition_penalty=1.,
        generation_kwargs={"eos_token_id":tok.eos_token_id,"use_cache":True}, shuffle_dataset=False,
        max_steps=target, save_steps=10, save_total_limit=2, bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant":False}, learning_rate=s["learning_rate"], lr_scheduler_type="constant",
        optim="adamw_torch", weight_decay=0., seed=s["seed"], data_seed=s["seed"], disable_dropout=True, logging_steps=1,
        logging_nan_inf_filter=False, report_to=[], disable_tqdm=True, remove_unused_columns=False, ignore_data_skip=False)
    session = create_run_dir(ROOT/"sessions", "train")
    write_json(session/"resume.json", dict(step=start,checkpoint=str(last),target=target))

    class ScheduledTrainer(MixedGroupTrainer):
        checked_resume = False

        def _generate_and_score_completions(self, inputs):
            step = self.state.global_step
            expected = [k for k in expected_ids(design["schedule"], step) for _ in range(4)]
            require([x["record_id"] for x in inputs] == expected, f"First/new rollout does not match native resumed schedule at step {step}")
            if not self.checked_resume:
                require(step == start, "Trainer did not restore global step")
                live = get_peft_model_state_dict(self.accelerator.unwrap_model(self.model))
                require(live.keys() == start_weights.keys() and all(torch.equal(live[k].detach().cpu(), start_weights[k]) for k in live), "Trainer did not restore parent adapter")
                steps = [float(o["step"]) for o in self.optimizer.state.values() if "step" in o]
                require(len(steps) == len(start_weights) and all(v == start for v in steps), "AdamW state not restored")
                scheduler = getattr(self.lr_scheduler, "scheduler", self.lr_scheduler)
                require(scheduler.last_epoch == start, "Scheduler state not restored")
                write_json(session/"resume_verified.json", dict(step=step, optimizer_tensors=len(steps), scheduler_step=scheduler.last_epoch, first_questions=expected_ids(design["schedule"],step), adapter_sha256=file_sha256(last/"adapter_model.safetensors")))
                self.checked_resume = True
            return super()._generate_and_score_completions(inputs)

    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge:
        scorer = MixedReward(records,tok.eos_token_id,bridge)
        trainer = ScheduledTrainer(model=model,args=args,settings=s,arm="E0",session=session,train_dataset=data,
            processing_class=tok,reward_funcs=scorer,callbacks=[LocalTrainingCallback(session,float("inf"))])
        write_json(dest/"recipe.json",dict(settings=s,trl=trainer.args.to_dict(),dataset_questions=len(data)))
        torch.cuda.reset_peak_memory_stats()
        began=time.perf_counter()
        if start < target:
            trainer.train(resume_from_checkpoint=str(last))
            require(trainer.checked_resume,"No verified resume rollout")
        else:
            trainer._load_from_checkpoint(str(last))
            trainer.state.global_step=start
        require(trainer.state.global_step == target,"Training incomplete")
    summary = audit(design,target)
    model.save_pretrained(dest/"adapter",save_embedding_layers=False)
    saved = load_peft_weights(str(dest/"adapter"),device="cpu")
    live = get_peft_model_state_dict(model)
    require(saved.keys() == live.keys() == parent_weights.keys() and all(torch.equal(saved[k],live[k].detach().cpu()) and torch.isfinite(saved[k]).all() for k in saved),"Adapter export differs")
    changed = sum(not torch.equal(saved[k],parent_weights[k]) for k in saved)
    require(changed > 0 and summary["additional_mixed_groups"] > 0,"No effective update")
    status=dict(**summary, parent_step=earlier_steps, changed_tensors_since_stage_parent=changed,adapter_sha256=file_sha256(dest/"adapter/adapter_model.safetensors"),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),last_session_seconds=time.perf_counter()-began,gate="comparison_ready")
    write_json(status_path,status)
    print(json.dumps(status,indent=2),flush=True)


def evaluate(design,target):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base,prompt
    from src.training.mixed_group_grpo import MixedReward
    dest=stage_dir(target);status=mid.read(dest/"status.json")
    require(status["gate"]=="comparison_ready" and file_sha256(dest/"adapter/adapter_model.safetensors")==status["adapter_sha256"],"Missing verified stage adapter")
    p=dest/"evaluation";p.mkdir(parents=True,exist_ok=True)
    pool.stable_file(p/"identity.json",dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=status["adapter_sha256"],target=target,draws=4))
    path=p/"predictions.jsonl";rows=read_predictions(path,repair_partial_last_line=True);panel=design["development"]
    require([r["id"] for r in rows]==[r["id"] for r in panel[:len(rows)]] and all(len(r["samples"])==4 for r in rows),"Invalid saved predictions")
    if len(rows)==len(panel):return
    s=design["settings"];model,tok=load_base(mid.verified_model_path(s));model=PeftModel.from_pretrained(model,str(dest/"adapter"),is_trainable=False);model.eval();torch.cuda.reset_peak_memory_stats()
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge,torch.inference_mode():
        scorer=MixedReward({r["id"]:r for r in panel},tok.eos_token_id,bridge)
        for r in panel[len(rows):]:
            began=time.perf_counter();set_seed(int(hashlib.sha256(f"{s['seed']}:{r['id']}:0".encode()).hexdigest()[:8],16))
            ids=tok.encode(prompt(tok,r,1024),add_special_tokens=False,return_tensors="pt").cuda().repeat(4,1)
            generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=True,temperature=s["temperature"],top_p=1.,top_k=0,min_p=0.,repetition_penalty=1.,max_new_tokens=1024,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True)[:,ids.shape[1]:]
            sequences=[seq[:seq.index(tok.eos_token_id)+1] if tok.eos_token_id in seq else seq for seq in generated.tolist()]
            scorer([tok.decode(seq,skip_special_tokens=True) for seq in sequences],sequences,[r["id"]]*4)
            append_prediction(path,dict(id=r["id"],domain=r["domain"],eos_token_id=tok.eos_token_id,samples=[dict(sample,token_ids=seq) for sample,seq in zip(scorer.samples,sequences,strict=True)],seconds=time.perf_counter()-began,peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r);print(f"{target} steps: {len(rows)}/{len(panel)}",flush=True)


def report(design,target):
    from src.training.mixed_group_grpo import MixedReward
    dest=stage_dir(target);status=mid.read(dest/"status.json");panel=design["development"];records={r["id"]:r for r in panel}
    require(status["gate"]=="comparison_ready" and all(status[k]==v for k,v in audit(design,target).items()),"Stage audit mismatch")
    path=dest/"evaluation";require(mid.read(path/"identity.json")==dict(design_sha256=file_sha256(ROOT/"design.json"),adapter_sha256=status["adapter_sha256"],target=target,draws=4),"Evaluation identity differs")
    new=read_predictions(path/"predictions.jsonl");require([r["id"] for r in new]==[r["id"] for r in panel],"Stage evaluation incomplete")
    with MathBridge(mid.PY,mid.WORKER,design["math_packages"]) as bridge:
        for r in new:
            require(len(r["samples"])==4,"Missing draws")
            scorer=MixedReward(records,r["eos_token_id"],bridge)
            scorer([s["completion"] for s in r["samples"]],[s["token_ids"] for s in r["samples"]],[r["id"]]*4)
            require(all(all(a[k]==v for k,v in b.items()) for a,b in zip(r["samples"],scorer.samples,strict=True)),"Regrade differs")
    policies={}
    for label,h in design["baseline_predictions"].items():
        p=mid.ROOT/"evaluation"/label/"predictions.jsonl";require(file_sha256(p)==h,"Archived predictions changed")
        policies["GRPO50" if label=="GRPO" else label]=read_predictions(p)
    label=f"GRPO{target}";policies[label]=new
    if target==200:policies["GRPO100"]=read_predictions(stage_dir(100)/"evaluation/predictions.jsonl")
    summaries={};pairs={}
    for domain in ("all","gsm8k","math"):
        subset={k:[r for r in rows if domain=="all" or r["domain"]==domain] for k,rows in policies.items()}
        summaries[domain]={k:mid.metrics(rows) for k,rows in subset.items()}
        pairs[domain]={f"{label}_minus_{ref}":hold.compare(rows,subset[label],design["settings"]["seed"]) for ref,rows in subset.items() if ref!=label}
    result=dict(training=status,development=summaries,paired=pairs,scope="Original development panel for stage monitoring only; reserve holdout and official test not reused")
    write_json(dest/"results.json",result);print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    os.chdir(PROJECT_ROOT)
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("action",choices=("plan","train","evaluate","report","run"));parser.add_argument("--target",type=int,choices=TARGETS,default=100);args=parser.parse_args()
    design=prepare();target=args.target
    if args.action=="plan":
        selected=design["schedule"][:target*3];new=selected[150:]
        print(json.dumps(dict(start_step=50,target_step=target,new_updates=target-50,total_questions=len(selected),new_questions=len(new),new_gsm=sum(r["domain"]=="gsm8k" for r in new),new_math_levels=dict(Counter(r["level"] for r in new if r["domain"]=="math")),new_answers=len(new)*4,first_new_ids=expected_ids(design["schedule"],50),full_schedule_questions=600),indent=2))
    elif args.action=="run":
        for stage in ("train","evaluate","report"):subprocess.run([sys.executable,str(Path(__file__).resolve()),stage,"--target",str(target)],check=True)
    else:
        from filelock import FileLock
        with FileLock(str(ROOT/".run.lock"),timeout=0):{"train":train,"evaluate":evaluate,"report":report}[args.action](design,target)
