"""Freeze all trained policies, then evaluate a deterministic 128-question official GSM8K test subset."""
import argparse
import hashlib
from importlib import import_module
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from _bootstrap import PROJECT_ROOT
from src.data.gsm8k import extract_answer
from src.data.schema import question_key
from src.evaluation.storage import append_prediction, read_predictions
from src.utils.artifacts import file_sha256, write_json

full = import_module("66_run_mixed_full_dapo")
scale, mid, pool, dynamic, clip = full.scale, full.mid, full.pool, full.dynamic, full.clip
token_loss = import_module("65_run_mixed_token_loss")
ROOT = PROJECT_ROOT/"outputs/frozen_gsm8k_test_v1"
GSM = PROJECT_ROOT/"data/processed/statreason-v1/gsm8k"
MATH_TRAIN = PROJECT_ROOT/"data/processed/statreason-reference-math-v1/candidates.jsonl"
CACHE = PROJECT_ROOT/"data/raw/huggingface"
REVISION = "740312add88f781978c0658806c59bc2815b9866"
TEST_FILE = "main/test-00000-of-00001.parquet"
QUESTIONS, DRAWS, BATCH = 128, 8, 4
CORE = ("Base","GRPO100","FullDAPO100","GRPO200")
ABLATIONS = ("Dynamic100","ClipHigher200","TokenLoss200")
POLICIES = CORE+ABLATIONS
PAIRS = (("GRPO100","Base"),("GRPO200","Base"),("FullDAPO100","GRPO100"),("Dynamic100","GRPO100"),
         ("FullDAPO100","Dynamic100"),("ClipHigher200","GRPO200"),("TokenLoss200","GRPO200"))
require = mid.require


def freeze():
    """No test download or access in this function; freeze every policy and comparison first."""
    d=full.prepare();b=scale.prepare();t=token_loss.prepare();c=clip.prepare()
    specs={
        "GRPO100":(scale.stage_dir(100),100,lambda:scale.audit(b,100)),
        "GRPO200":(scale.stage_dir(200),200,lambda:scale.audit(b,200)),
        "Dynamic100":(dynamic.ROOT,100,lambda:dynamic.audit(dynamic.prepare(),100)),
        "FullDAPO100":(full.ROOT,100,lambda:full.audit(d,100)),
        "ClipHigher200":(clip.ROOT,200,lambda:clip.audit(c)),
        "TokenLoss200":(token_loss.ROOT,200,lambda:token_loss.audit(t)),
    }
    models={"Base":dict(steps=0,adapter=None,adapter_sha256=None)}
    for label,(root,steps,audit) in specs.items():
        s,r=(mid.read(root/p) for p in ("status.json","results.json"))
        require(s==r["training"] and s["steps"]==steps and s["gate"]=="comparison_ready",f"Unverified policy: {label}")
        require(all(s[k]==v for k,v in audit().items()),f"Training trace differs: {label}")
        adapter=root/"adapter"
        require(file_sha256(adapter/"adapter_model.safetensors")==s["adapter_sha256"],f"Adapter differs: {label}")
        models[label]=dict(steps=steps,adapter=str(adapter.relative_to(PROJECT_ROOT)),adapter_sha256=s["adapter_sha256"],
                         adapter_config_sha256=file_sha256(adapter/"adapter_config.json"),status_sha256=file_sha256(root/"status.json"),
                         development_results_sha256=file_sha256(root/"results.json"),development_pass_at_1=r["development"]["all"][label]["pass_at_1"])
    settings=b["settings"]
    path=mid.verified_model_path(settings)
    identity=dict(policies=models,core=list(CORE),ablations=list(ABLATIONS),comparisons=[list(p) for p in PAIRS],
        base=dict(model=settings["model"],revision=settings["revision"],sha256=file_sha256(path/"model.safetensors"),
                  config_sha256=file_sha256(path/"config.json"),tokenizer_sha256=file_sha256(path/"tokenizer.json"),
                  tokenizer_config_sha256=file_sha256(path/"tokenizer_config.json")),
        settings=settings,repository="openai/gsm8k",revision=REVISION,test_filename=TEST_FILE,questions=QUESTIONS,draws=DRAWS,batch=BATCH,
        max_new_tokens=1024,max_prompt_tokens=1024,panel_seed=42,temperature=settings["temperature"],
        selection="sha256('42:'+official row ID), reject normalized exact duplicates of full GSM8K train and MATH train, then first 128; no score-based filtering",
        metrics="Primary V2 numeric protocol; V1 strict format also reported. Pass@1 averages 8 draws, pass@4 first 4, pass@8 any of 8; question-level paired bootstrap.",
        decision="Freeze policies before first official test access; results must not determine further training or panel selection.",
        sources={p:file_sha256(PROJECT_ROOT/p) for p in ("scripts/67_evaluate_frozen_gsm8k.py","src/training/gsm8k_reproduction.py",
                    "src/training/mixed_group_grpo.py","src/rewards/reference_math.py","src/rewards/reference_math_v2.py","src/rewards/numeric.py")},
        versions={k:version(k) for k in ("torch","transformers","trl","peft","accelerate","datasets","pyarrow")})
    pool.stable_file(ROOT/"frozen_policies.json",identity)
    return identity


def select_panel(raw,blocked,count=QUESTIONS):
    """Select by ID before model scoring; use no label or predicted correctness in ranking."""
    candidates=[];seen=set(blocked);excluded=0
    # Rank first so duplicates always retain the same representative.
    order=sorted(enumerate(raw),key=lambda x:hashlib.sha256(f"42:gsm8k-test-{x[0]:04d}".encode()).hexdigest())
    for i,r in order:
        key=question_key(r["question"])
        if key in seen:
            excluded+=1;continue
        seen.add(key);_,gold=extract_answer(r["answer"])
        candidates.append(dict(id=f"gsm8k-test-{i:04d}",domain="gsm8k",source="openai/gsm8k",source_revision=REVISION,split="official_test",
            source_row=i,question=r["question"],answer=gold,original_solution=r["answer"],absolute_tolerance=0.,relative_tolerance=0.,
            allow_percentage=False,answer_type="scalar"))
    require(len(candidates)>=count,"Insufficient unique test questions")
    return candidates[:count],dict(eligible=len(candidates),excluded_duplicate_or_train_overlap=excluded)


def prepare(identity):
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer
    from src.training.gsm8k_reproduction import prompt
    path=ROOT/"panel.jsonl";manifest=ROOT/"panel_manifest.json"
    if manifest.is_file():
        m=mid.read(manifest);require(m["frozen_policies_sha256"]==file_sha256(ROOT/"frozen_policies.json") and m["panel_sha256"]==file_sha256(path),"Frozen test panel changed")
        rows=read_predictions(path);require(len(rows)==QUESTIONS and len({r["id"] for r in rows})==QUESTIONS,"Panel incomplete")
        return rows
    train_path=CACHE/"datasets--openai--gsm8k"/"snapshots"/REVISION/"main/train-00000-of-00001.parquet"
    train_sha=file_sha256(train_path)
    require(train_sha==mid.read(GSM/"manifest.json")["metadata"]["raw_sha256"],"Official train changed")
    train=pq.read_table(train_path,columns=["question"]).to_pylist();require(len(train)==7473,"Unexpected train count")
    math_sha=file_sha256(MATH_TRAIN)
    require(math_sha==mid.read(MATH_TRAIN.parent/"manifest.json")["candidate_sha256"],"MATH train changed")
    blocked={question_key(r["question"]) for r in train+read_predictions(MATH_TRAIN)}
    test_path=Path(hf_hub_download("openai/gsm8k",TEST_FILE,repo_type="dataset",revision=REVISION,cache_dir=CACHE,token=False,etag_timeout=15))
    raw=pq.read_table(test_path,columns=["question","answer"]).to_pylist();require(len(raw)==1319,"Unexpected official test count")
    rows,stats=select_panel(raw,blocked)
    tok=AutoTokenizer.from_pretrained(mid.verified_model_path(identity["settings"]),local_files_only=True,padding_side="left")
    # Fail explicitly rather than changing the predeclared panel if a prompt exceeds the limit.
    for r in rows:prompt(tok,r,identity["max_prompt_tokens"])
    digest=pool.stable_file(path,rows,jsonl=True)
    pool.stable_file(manifest,dict(frozen_policies_sha256=file_sha256(ROOT/"frozen_policies.json"),panel_sha256=digest,
        test_sha256=file_sha256(test_path),test_rows=1319,selected=len(rows),train_sha256=train_sha,math_train_sha256=math_sha,**stats))
    print(f"Frozen official GSM8K test subset: {len(rows)} questions",flush=True)
    return rows


def eval_identity(model,policy):
    return dict(frozen_policies_sha256=file_sha256(ROOT/"frozen_policies.json"),panel_manifest_sha256=file_sha256(ROOT/"panel_manifest.json"),
                policy=policy,adapter_sha256=model["adapter_sha256"],draws=DRAWS,batch=BATCH)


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
    scorer=MixedReward({r["id"]:r for r in panel},tok.eos_token_id,None)
    with torch.inference_mode():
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
            append_prediction(path,dict(id=r["id"],domain="gsm8k",eos_token_id=tok.eos_token_id,seeds=seeds,samples=samples,
                                       seconds=time.perf_counter()-began,peak_allocated=torch.cuda.max_memory_allocated()))
            rows.append(r);print(f"{policy}: {len(rows)}/{len(panel)}",flush=True)


def scores(rows,key="v2_correct"):
    import numpy as np
    require(bool(rows) and len({r["id"] for r in rows})==len(rows) and all(len(r["samples"])==DRAWS for r in rows),"Pass@8 requires eight draws per unique question")
    a=np.array([[bool(s[key]) for s in r["samples"]] for r in rows],dtype=float)
    return {"pass_at_1":a.mean(axis=1),"pass_at_4":a[:,:4].max(axis=1),"pass_at_8":a.max(axis=1)}


def metrics(rows):
    samples=[s for r in rows for s in r["samples"]];main=scores(rows);strict=scores(rows,"v1_correct")
    return dict(questions=len(rows),answers=len(samples),correct=sum(s["v2_correct"] for s in samples),
                generated_tokens=sum(s["length"] for s in samples),truncated=sum(s["truncated"] for s in samples),
                mean_response_tokens=sum(s["length"] for s in samples)/len(samples),solved_at_8=int(main["pass_at_8"].sum()),
                **{k:float(v.mean()) for k,v in main.items()},v1_strict={k:float(v.mean()) for k,v in strict.items()})


def paired(a,b):
    """Question-clustered paired intervals; do not treat 8 draws as independent questions."""
    import numpy as np
    require([r["id"] for r in a]==[r["id"] for r in b],"Pairing differs")
    aa,bb=scores(a),scores(b);idx=np.random.default_rng(42).integers(0,len(a),(10000,len(a)))
    result={}
    for key in aa:
        delta=(aa[key]-bb[key])*100.;lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
        result[key]=dict(delta_pp=float(delta.mean()),paired_bootstrap95_pp=[float(lo),float(hi)])
    return result


def report(identity,panel):
    from src.training.mixed_group_grpo import MixedReward
    predictions={};progress={};records={r["id"]:r for r in panel}
    for policy in POLICIES:
        dest=ROOT/"evaluation"/policy;rows=read_predictions(dest/"predictions.jsonl")
        progress[policy]=len(rows)
        if not rows:continue
        require(mid.read(dest/"identity.json")==eval_identity(identity["policies"][policy],policy),"Policy evaluation identity differs")
        require([r["id"] for r in rows]==[r["id"] for r in panel[:len(rows)]] and all(len(r["samples"])==DRAWS for r in rows),"Question sequence differs")
        if len(rows)!=QUESTIONS:continue
        for r in rows:
            scorer=MixedReward(records,r["eos_token_id"],None);scorer([s["completion"] for s in r["samples"]],[s["token_ids"] for s in r["samples"]],[r["id"]]*DRAWS)
            require(all(all(a[k]==v for k,v in b.items()) for a,b in zip(r["samples"],scorer.samples,strict=True)),"Independent regrade differs")
        predictions[policy]=rows
    result=dict(panel="128-question deterministic subset of official GSM8K test (not full 1319-question benchmark)",draws=DRAWS,
        frozen_policies_sha256=file_sha256(ROOT/"frozen_policies.json"),panel_manifest_sha256=file_sha256(ROOT/"panel_manifest.json"),
        completed={k:metrics(v) for k,v in predictions.items()},progress=progress,all_complete=len(predictions)==len(POLICIES),
        paired={f"{a}_minus_{b}":paired(predictions[a],predictions[b]) for a,b in PAIRS if a in predictions and b in predictions},
        scope="All policies frozen before test. No training, no selection based on test; 100-step and 200-step comparisons reported separately.")
    write_json(ROOT/"results.json",result);print(json.dumps(result,indent=2),flush=True)


if __name__=="__main__":
    from filelock import FileLock
    os.chdir(PROJECT_ROOT);parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","prepare","evaluate","report","run"));parser.add_argument("--policy",choices=POLICIES)
    parser.add_argument("--suite",choices=("core","ablations","all"),default="core");args=parser.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    if args.action=="run":
        chosen=CORE if args.suite=="core" else (ABLATIONS if args.suite=="ablations" else POLICIES)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"prepare"],check=True)
        for policy in chosen:subprocess.run([sys.executable,str(Path(__file__).resolve()),"evaluate","--policy",policy],check=True)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),"report"],check=True)
    else:
        with FileLock(str(ROOT/".run.lock"),timeout=0):
            identity=freeze()
            if args.action=="plan":
                print(json.dumps(dict(questions=QUESTIONS,draws=DRAWS,core=list(CORE),core_answers=QUESTIONS*DRAWS*len(CORE),
                    ablations=list(ABLATIONS),all_answers=QUESTIONS*DRAWS*len(POLICIES),official_test_read=False),indent=2))
            else:
                panel=prepare(identity)
                if args.action=="evaluate":require(args.policy is not None,"--policy required");evaluate(identity,panel,args.policy)
                elif args.action=="report":report(identity,panel)
