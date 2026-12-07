import importlib
from pathlib import Path

import pytest

from src.evaluation.storage import append_prediction
from src.third_party.datawhale_dapo import soft_overlong_penalty
from src.training.dapo_mechanisms import raw_group_status
from src.training.group_rewards import relative_advantages
from src.utils.artifacts import write_json


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("66_run_mixed_full_dapo")


def test_full_dapo_config_preserves_other_native_settings(monkeypatch):
    m=entry(monkeypatch);s=dict(beta=.04,temperature=.8,learning_rate=1e-5,seed=42)
    base=m.clip.controlled_config(s,99);base.update(epsilon_high=.2,loss_type="grpo",max_steps=100)
    candidate=m.controlled_config(s,base)
    assert {k:(base[k],v) for k,v in candidate.items() if base[k]!=v}=={"epsilon_high":(.2,.28),"loss_type":("grpo","dapo")}
    with pytest.raises(ValueError,match="Unexpected full-DAPO treatment"):
        m.controlled_config(s,dict(base,learning_rate=2e-5))


def test_audit_raw_selection_shaped_advantage_and_cost(monkeypatch,tmp_path):
    m=entry(monkeypatch);monkeypatch.setattr(m,"ROOT",tmp_path);monkeypatch.setattr(m.mid,"ROOT",tmp_path/"parent")
    monkeypatch.setattr(m.scale,"trajectory",lambda rows,trace,target:[])
    schedule=[dict(id=f"g{i}",domain="gsm8k",question=f"question {i}") for i in range(600)]
    alternatives={r["id"]:[dict(id=f"a{i}",domain="gsm8k",question=f"reserve {i}")] for i,r in enumerate(schedule)}
    design=dict(schedule=schedule,alternatives=alternatives,token_budget=100000,soft_buffer=128)
    session=tmp_path/"sessions"/"first";session.mkdir(parents=True)
    write_json(session/"resume.json",dict(step=50,prior_spend=0))
    write_json(session/"resume_verified.json",dict(step=50,scheduler_step=50,optimizer_tensors=224,first_questions=m.scale.expected_ids(schedule,50)))
    spent=0
    def record(step,slot,attempt,raw,lengths):
        nonlocal spent
        original=schedule[step//2*6+slot];r=([original]+alternatives[original["id"]])[attempt-1]
        samples=[]
        for v,n in zip(raw,lengths,strict=True):
            penalty=soft_overlong_penalty(n,max_tokens=1024,overlong_cache=128)
            samples.append(dict(id=r["id"],domain="gsm8k",length=n,correct=bool(v),raw_reward=v,penalty=penalty,reward=v+penalty,truncated=False))
        tokens=sum(lengths);spent+=tokens;flags=raw_group_status(raw)
        out=dict(step=step,slot=slot,initial_id=original["id"],id=r["id"],domain="gsm8k",attempt=attempt,accepted=flags["mixed"],**flags,
                 samples=samples,generated_tokens=tokens,advantages=relative_advantages([s["reward"] for s in samples])["advantages"],cumulative_generated_tokens=spent)
        append_prediction(session/"candidates.jsonl",out);return out
    rejected=record(50,0,1,[0.,0.,0.,0.],[960,10,10,10])
    assert not rejected["accepted"] and len(set(s["reward"] for s in rejected["samples"]))==2
    groups=[record(50,0,2,[0.,1.,0.,1.],[10,960,10,10])]
    groups.extend(record(50,slot,1,[0.,1.,0.,1.],[10]*4) for slot in range(1,6))
    used=sum(r["generated_tokens"] for r in groups)
    append_prediction(session/"multi_groups.jsonl",dict(step=50,groups=groups,questions=6,generated_tokens=used))
    for step in (51,52):append_prediction(session/"train_metrics.jsonl",dict(step=step,loss=0.,entropy=.1,kl=.01,grad_norm=1.))
    record(52,0,1,[0.,1.,0.,1.],[10]*4)
    result=m.audit(design,52)
    assert result["mixed_groups"]==6 and result["candidate_groups"]==8
    assert result["discarded_tokens"]==990 and result["accepted_but_unused_tokens"]==40
    assert result["committed_tokens"]==used and result["generated_tokens"]==spent
    assert result["candidate_by_domain"]["gsm8k"]["penalized"]==2
    assert result["committed_by_domain"]["gsm8k"]["penalized_correct"]==1
    assert result["committed_by_domain"]["gsm8k"]["penalty_sum"]==pytest.approx(-.5)
