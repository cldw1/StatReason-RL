"""Frozen-policy MATH official test: 2 questions per subject/level, 8 draws each."""
import argparse
from collections import Counter, defaultdict
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import PROJECT_ROOT
from src.data.reference_competition_math import REPOSITORY, REVISION, TRAIN_COUNTS, inspect_gold
from src.data.schema import question_key
from src.evaluation.storage import append_prediction, read_predictions
from src.rewards.mixed_math_bridge import MathBridge
from src.utils.artifacts import file_sha256, write_json

gsm=import_module("67_evaluate_frozen_gsm8k")
scale,mid,pool=gsm.scale,gsm.mid,gsm.pool
ROOT=PROJECT_ROOT/"outputs/frozen_math_test_v1"
LEVELS=tuple(f"Level {i}" for i in range(1,6))
SUBJECTS=tuple(TRAIN_COUNTS)
PER_STRATUM=2
QUESTIONS=len(SUBJECTS)*len(LEVELS)*PER_STRATUM
DRAWS,BATCH=gsm.DRAWS,gsm.BATCH
CORE,ABLATIONS,POLICIES,PAIRS=gsm.CORE,gsm.ABLATIONS,gsm.POLICIES,gsm.PAIRS
require=mid.require


def freeze():
    g=gsm.freeze();result=mid.read(gsm.ROOT/"results.json")
    require(result["all_complete"] and result["frozen_policies_sha256"]==file_sha256(gsm.ROOT/"frozen_policies.json"),"GSM8K frozen evaluation incomplete")
    require(result["panel_manifest_sha256"]==file_sha256(gsm.ROOT/"panel_manifest.json"),"GSM8K panel identity changed")
    base=scale.prepare()
    identity=dict(policies=g["policies"],base=g["base"],settings=g["settings"],versions=g["versions"],
        gsm_frozen_policies_sha256=file_sha256(gsm.ROOT/"frozen_policies.json"),gsm_results_sha256=file_sha256(gsm.ROOT/"results.json"),
        math_packages=base["math_packages"],repository=REPOSITORY,revision=REVISION,official_split="test",
        subjects=list(SUBJECTS),levels=list(LEVELS),per_stratum=PER_STRATUM,questions=QUESTIONS,draws=DRAWS,batch=BATCH,
        max_new_tokens=1024,max_prompt_tokens=1024,temperature=g["settings"]["temperature"],comparisons=[list(p) for p in PAIRS],
        selection="2 per subject x Level1-5, fixed SHA256('42:'+official row ID) ranking; exclude exact train/GSM-eval duplicates, non-unique/invalid gold boxes, prompt >1024, gold self-check failures; no model outcomes used",
        metrics="Strict terminal boxed symbolic Math-Verify; Pass@1 mean of 8 draws, Pass@4 first 4, Pass@8 any of 8; equal stratum weights, question-level paired intervals",
        decisions="Same seven policies frozen before GSM test; no policy or hyperparameter selection from either official test. MATH stratified eligible subset, not full 5000 benchmark.",
        sources={p:file_sha256(PROJECT_ROOT/p) for p in ("scripts/68_evaluate_frozen_math.py","scripts/57_smoke_mixed_grpo.py",
            "src/data/reference_competition_math.py","src/rewards/math_verify_candidate.py","src/rewards/mixed_math_bridge.py","src/training/mixed_group_grpo.py")})
    pool.stable_file(ROOT/"frozen_policies.json",identity)
    return identity


def rank(row):
    return hashlib.sha256(f"42:{row['id']}".encode()).hexdigest()


def select_panel(rows_by_subject,blocked,prompt_fits,self_check,subjects=SUBJECTS,levels=LEVELS,per_stratum=PER_STRATUM):
    """Only fixed source/filter rules; neither sampling outputs nor policy scores are inputs."""
    candidates=[];counts=Counter();seen=set(blocked);rejected=[]
    for subject in subjects:
        for index,r in enumerate(rows_by_subject[subject]):
            require(all(isinstance(r.get(k),str) and r[k].strip() for k in ("problem","solution","level","type")),"Malformed official MATH row")
            gold=inspect_gold(r["solution"])
            candidates.append(dict(id=f"math-test-{subject}-{index:04d}",domain="math",source=REPOSITORY,source_revision=REVISION,
                source_split="test",source_row=index,split="official_test",subject=subject,level=r["level"],question=r["problem"].strip(),
                original_solution=r["solution"],original_type=r["type"],**gold))
    buckets=defaultdict(list)
    for r in sorted(candidates,key=rank):
        key=question_key(r["question"])
        if key in seen:counts["duplicate_or_overlap"]+=1;continue
        # Mark the normalized question even if ineligible: do not cherry-pick an alternate gold.
        seen.add(key)
        if r["level"] not in levels:counts["unknown_level"]+=1;continue
        if r["gold_status"]!="unique_box" or not 0<len(r["gold_latex"] or "")<=2048:
            counts["ineligible_gold"]+=1;continue
        buckets[r["subject"],r["level"]].append(r)
    selected=[];strata={}
    for subject in subjects:
        for level in levels:
            found=[]
            for r in buckets[subject,level]:
                if not prompt_fits(r):counts["prompt_too_long"]+=1;continue
                ok,status=self_check(r)
                if not ok:
                    counts["gold_self_check_failed"]+=1;rejected.append(dict(id=r["id"],status=status));continue
                found.append(r)
                if len(found)==per_stratum:break
            require(len(found)==per_stratum,f"Insufficient eligible official test golds: {subject}/{level}")
            selected.extend(found);strata[f"{subject}:{level}"]=len(found)
    selected.sort(key=rank)
    require(len({question_key(r["question"]) for r in selected})==len(selected)==len(subjects)*len(levels)*per_stratum,"Panel leakage or quota differs")
    return selected,dict(raw_rows=len(candidates),selected=len(selected),strata=strata,excluded=dict(counts),gold_rejections=rejected)


def check_gold(bridge,r):
    # A source gold that cannot be parsed is an eligibility failure; infrastructure errors are not.
    try:
        result=bridge.check(r["gold_latex"],r"\boxed{"+r["gold_latex"]+"}",False)
    except RuntimeError as exc:
        prefix="Unreliable symbolic verdict: "
        if str(exc) in {prefix+s for s in ("gold_unparsed","gold_ineligible","gold_error")}:
            return False,str(exc)[len(prefix):]
        raise
    return result["correct"],result["status"]


def prepare(identity):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from src.training.gsm8k_reproduction import prompt
    path=ROOT/"panel.jsonl";manifest=ROOT/"panel_manifest.json"
    if manifest.is_file():
        m=mid.read(manifest);require(m["frozen_policies_sha256"]==file_sha256(ROOT/"frozen_policies.json") and m["panel_sha256"]==file_sha256(path),"Frozen MATH panel changed")
        rows=read_predictions(path)
        require(len(rows)==QUESTIONS and Counter((r["subject"],r["level"]) for r in rows)==Counter({(s,l):PER_STRATUM for s in SUBJECTS for l in LEVELS}),"Panel quota differs")
        return rows
    train_path=gsm.CACHE/"datasets--openai--gsm8k"/"snapshots"/gsm.REVISION/"main/train-00000-of-00001.parquet"
    train_sha=file_sha256(train_path)
    require(train_sha==mid.read(gsm.GSM/"manifest.json")["metadata"]["raw_sha256"],"GSM train changed")
    train=pq.read_table(train_path,columns=["question"]).to_pylist();require(len(train)==7473,"Unexpected train count")
    math_sha=file_sha256(gsm.MATH_TRAIN)
    require(math_sha==mid.read(gsm.MATH_TRAIN.parent/"manifest.json")["candidate_sha256"],"MATH train changed")
    math_train=read_predictions(gsm.MATH_TRAIN);require(len(math_train)==7500,"MATH train count differs")
    gsm_panel=read_predictions(gsm.ROOT/"panel.jsonl")
    require(file_sha256(gsm.ROOT/"panel.jsonl")==mid.read(gsm.ROOT/"panel_manifest.json")["panel_sha256"],"GSM evaluation panel changed")
    blocked={question_key(r["question"]) for r in train+math_train+gsm_panel}
    raw,sources={},{}
    for subject in SUBJECTS:
        filename=f"{subject}/test-00000-of-00001.parquet"
        source=Path(hf_hub_download(REPOSITORY,filename,repo_type="dataset",revision=REVISION,cache_dir=gsm.CACHE,token=False,etag_timeout=15))
        raw[subject]=pq.read_table(source,columns=["problem","solution","level","type"]).to_pylist()
        sources[subject]=dict(filename=filename,rows=len(raw[subject]),sha256=file_sha256(source))
    require(sum(len(v) for v in raw.values())==5000,"Unexpected official MATH test size")
    tok=AutoTokenizer.from_pretrained(mid.verified_model_path(identity["settings"]),local_files_only=True,padding_side="left")
    def fits(r):
        try:prompt(tok,r,identity["max_prompt_tokens"]);return True
        except ValueError as exc:
            if str(exc).startswith("Prompt exceeds the protocol limit:"):return False
            raise
    with MathBridge(mid.PY,mid.WORKER,identity["math_packages"]) as bridge:
        require(bridge.check(r"\frac{1}{2}",r"\boxed{0.5}",False)["correct"],"Math verifier preflight failed")
        rows,stats=select_panel(raw,blocked,fits,lambda r:check_gold(bridge,r))
    digest=pool.stable_file(path,rows,jsonl=True)
    pool.stable_file(manifest,dict(frozen_policies_sha256=file_sha256(ROOT/"frozen_policies.json"),panel_sha256=digest,
        train_sha256=train_sha,math_train_sha256=math_sha,gsm_panel_sha256=file_sha256(gsm.ROOT/"panel.jsonl"),sources=sources,**stats))
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)
    return rows


def eval_identity(info,policy):
    return dict(frozen_policies_sha256=file_sha256(ROOT/"frozen_policies.json"),panel_manifest_sha256=file_sha256(ROOT/"panel_manifest.json"),
                policy=policy,adapter_sha256=info["adapter_sha256"],draws=DRAWS,batch=BATCH)


def evaluate(identity,panel,policy):
    import torch
    from peft import PeftModel
    from transformers import set_seed
    from src.training.gsm8k_reproduction import load_base,prompt
    from src.training.mixed_group_grpo import MixedReward
    info=identity["policies"][policy];dest=ROOT/"evaluation"/policy;dest.mkdir(parents=True,exist_ok=True)
    pool.stable_file(dest/"identity.json",eval_identity(info,policy))
    path=dest/"predictions.jsonl";rows=read_predictions(path,repair_partial_last_line=True)
    require([r["id"] for r in rows]==[r["id"] for r in panel[:len(rows)]] and all(len(r["samples"])==DRAWS for r in rows),"Invalid saved prefix")
    if len(rows)==len(panel):print(f"{policy} already complete");return
    s=identity["settings"];model,tok=load_base(mid.verified_model_path(s))
    if info["adapter"]:
        adapter=PROJECT_ROOT/info["adapter"]
        require(file_sha256(adapter/"adapter_model.safetensors")==info["adapter_sha256"] and file_sha256(adapter/"adapter_config.json")==info["adapter_config_sha256"],"Adapter changed")
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False)
    model.eval();torch.cuda.reset_peak_memory_stats()
    with MathBridge(mid.PY,mid.WORKER,identity["math_packages"]) as bridge,torch.inference_mode():
        scorer=MixedReward({r["id"]:r for r in panel},tok.eos_token_id,bridge)
        for r in panel[len(rows):]:
            began=time.perf_counter();samples=[];seeds=[]
            ids=tok.encode(prompt(tok,r,1024),add_special_tokens=False,return_tensors="pt").cuda().repeat(BATCH,1)
            for group in range(DRAWS//BATCH):
                seed=int(hashlib.sha256(f"{s['seed']}:{r['id']}:{group}".encode()).hexdigest()[:8],16);set_seed(seed);seeds.append(seed)
                generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=True,temperature=s["temperature"],
                    top_p=1.,top_k=0,min_p=0.,repetition_penalty=1.,max_new_tokens=1024,eos_token_id=tok.eos_token_id,pad_token_id=tok.pad_token_id,use_cache=True)[:,ids.shape[1]:]
                sequences=[seq[:seq.index(tok.eos_token_id)+1] if tok.eos_token_id in seq else seq for seq in generated.tolist()]
                scorer([tok.decode(seq,skip_special_tokens=True) for seq in sequences],sequences,[r["id"]]*BATCH)
                samples.extend(dict(sample,token_ids=seq) for sample,seq in zip(scorer.samples,sequences,strict=True))
            append_prediction(path,dict(id=r["id"],domain="math",subject=r["subject"],level=r["level"],eos_token_id=tok.eos_token_id,seeds=seeds,
                samples=samples,seconds=time.perf_counter()-began,peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r);print(f"{policy}: {len(rows)}/{len(panel)}",flush=True)


def metrics(rows):
    samples=[s for r in rows for s in r["samples"]];main=gsm.scores(rows,"correct")
    return dict(questions=len(rows),answers=len(samples),correct=sum(s["correct"] for s in samples),
        generated_tokens=sum(s["length"] for s in samples),truncated=sum(s["truncated"] for s in samples),
        verdict_counts=dict(Counter(s["reason"] for s in samples)),mean_response_tokens=sum(s["length"] for s in samples)/len(samples),
        solved_at_8=int(main["pass_at_8"].sum()),**{k:float(v.mean()) for k,v in main.items()})


def paired(a,b):
    """Resample within each of 35 equally weighted strata to preserve the design."""
    import numpy as np
    require([r["id"] for r in a]==[r["id"] for r in b],"Pairing differs")
    require([(r["subject"],r["level"]) for r in a]==[(r["subject"],r["level"]) for r in b],"Pair strata differ")
    buckets=defaultdict(list)
    for i,r in enumerate(a):buckets[r["subject"],r["level"]].append(i)
    rng=np.random.default_rng(42)
    idx=np.concatenate([rng.choice(v,size=(10000,len(v)),replace=True) for v in buckets.values()],axis=1)
    aa,bb=gsm.scores(a,"correct"),gsm.scores(b,"correct");result={}
    for k in aa:
        delta=(aa[k]-bb[k])*100.;lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
        result[k]=dict(delta_pp=float(delta.mean()),paired_bootstrap95_pp=[float(lo),float(hi)])
    return result


def report(identity,panel):
    from src.training.mixed_group_grpo import MixedReward
    predictions={};progress={};records={r["id"]:r for r in panel}
    with MathBridge(mid.PY,mid.WORKER,identity["math_packages"]) as bridge:
        for policy in POLICIES:
            dest=ROOT/"evaluation"/policy;rows=read_predictions(dest/"predictions.jsonl");progress[policy]=len(rows)
            if not rows:continue
            require(mid.read(dest/"identity.json")==eval_identity(identity["policies"][policy],policy),"Policy evaluation identity differs")
            require([r["id"] for r in rows]==[r["id"] for r in panel[:len(rows)]] and all(len(r["samples"])==DRAWS for r in rows),"Question sequence differs")
            if len(rows)!=QUESTIONS:continue
            scorer=MixedReward(records,rows[0]["eos_token_id"],bridge)
            for r in rows:
                require(r["eos_token_id"]==rows[0]["eos_token_id"] and r["subject"]==records[r["id"]]["subject"] and r["level"]==records[r["id"]]["level"],"Record identity differs")
                scorer([s["completion"] for s in r["samples"]],[s["token_ids"] for s in r["samples"]],[r["id"]]*DRAWS)
                require(all(all(a[k]==v for k,v in b.items()) for a,b in zip(r["samples"],scorer.samples,strict=True)),"Independent regrade differs")
            predictions[policy]=rows
    result=dict(panel="70 eligible official MATH test questions, 2 per subject/level; balanced diagnostic subset, not full MATH benchmark",draws=DRAWS,
        frozen_policies_sha256=file_sha256(ROOT/"frozen_policies.json"),panel_manifest_sha256=file_sha256(ROOT/"panel_manifest.json"),
        completed={k:metrics(v) for k,v in predictions.items()},progress=progress,all_complete=len(predictions)==len(POLICIES),
        by_level={k:{l:metrics([r for r in v if r["level"]==l]) for l in LEVELS} for k,v in predictions.items()},
        by_subject={k:{s:metrics([r for r in v if r["subject"]==s]) for s in SUBJECTS} for k,v in predictions.items()},
        paired={f"{a}_minus_{b}":paired(predictions[a],predictions[b]) for a,b in PAIRS if a in predictions and b in predictions},
        scope="Frozen before MATH test; no training or test-outcome selection. Strict symbolic verdict including format/truncation failures; technical verification errors halt rather than silently score wrong.")
    write_json(ROOT/"results.json",result);print(json.dumps(dict(completed=result["completed"],progress=progress,paired=result["paired"]),indent=2),flush=True)


if __name__=="__main__":
    from filelock import FileLock
    os.chdir(PROJECT_ROOT);parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","prepare","evaluate","report","run"));parser.add_argument("--policy",choices=POLICIES)
    parser.add_argument("--suite",choices=("core","ablations","all"),default="core");args=parser.parse_args();ROOT.mkdir(parents=True,exist_ok=True)
    if args.action=="run":
        chosen=CORE if args.suite=="core" else (ABLATIONS if args.suite=="ablations" else POLICIES)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"prepare"],check=True)
        for policy in chosen:subprocess.run([sys.executable,str(Path(__file__).resolve()),"evaluate","--policy",policy],check=True)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"report"],check=True)
    else:
        with FileLock(str(ROOT/".run.lock"),timeout=0):
            identity=freeze()
            if args.action=="plan":
                print(json.dumps(dict(questions=QUESTIONS,draws=DRAWS,subjects=list(SUBJECTS),levels=list(LEVELS),core=list(CORE),
                    core_answers=QUESTIONS*DRAWS*len(CORE),all_answers=QUESTIONS*DRAWS*len(POLICIES),panel_already_frozen=(ROOT/"panel_manifest.json").is_file()),indent=2))
            else:
                panel=prepare(identity)
                if args.action=="evaluate":require(args.policy is not None,"--policy required");evaluate(identity,panel,args.policy)
                elif args.action=="report":report(identity,panel)
