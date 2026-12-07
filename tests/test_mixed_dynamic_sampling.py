import importlib
from pathlib import Path

import pytest

from src.data.schema import question_key
from src.evaluation.storage import append_prediction
from src.training.dapo_mechanisms import raw_group_status
from src.training.group_rewards import relative_advantages
from src.utils.artifacts import write_json


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("64_run_mixed_dynamic_sampling")


def test_reserves_are_disjoint_deterministic_and_matched(monkeypatch):
    m=entry(monkeypatch)
    g=[dict(id=f"g{i}",domain="gsm8k",question=f"gsm question {i}") for i in range(12)]
    a=[dict(id=f"m{i}",domain="math",level="Level 2",question=f"math question {i}") for i in range(8)]
    b=[dict(id=f"n{i}",domain="math",level="Level 3",question=f"other math question {i}") for i in range(5)]
    slots=[g[0],g[1],a[0],b[0]];blocked={question_key(g[2]["question"]),question_key(a[1]["question"])}
    reserves=m.allocate_reserves(slots,g+a+b,blocked,used_ids={g[3]["id"]},max_reserves=3,min_reserves=2)
    assert reserves==m.allocate_reserves(slots,list(reversed(g+a+b)),blocked,used_ids={g[3]["id"]},max_reserves=3,min_reserves=2)
    selected=[r for rs in reserves.values() for r in rs]
    assert len({r["id"] for r in selected})==len(selected)==12
    assert not {r["id"] for r in selected}&{r["id"] for r in slots+[g[2],g[3],a[1]]}
    assert all(m.stratum(r)==m.stratum(s) for s in slots for r in reserves[s["id"]])


def test_dynamic_only_does_not_change_native_grpo(monkeypatch):
    m=entry(monkeypatch);s=dict(beta=.04,temperature=.8,learning_rate=1e-5,seed=42)
    baseline=m.clip.controlled_config(s,99);baseline.update(epsilon_high=.2,max_steps=100)
    assert m.controlled_config(s,baseline)==baseline
    with pytest.raises(ValueError,match="changed a native GRPO setting"):
        m.controlled_config(s,dict(baseline,loss_type="dapo"))


def test_ledger_charges_rejected_and_incomplete_rollouts(monkeypatch,tmp_path):
    m=entry(monkeypatch);monkeypatch.setattr(m,"ROOT",tmp_path);monkeypatch.setattr(m.mid,"ROOT",tmp_path/"parent")
    monkeypatch.setattr(m.scale,"trajectory",lambda rows,trace,target:[])
    schedule=[dict(id=f"g{i}",domain="gsm8k",question=f"question {i}") for i in range(600)]
    alternatives={r["id"]:[dict(id=f"a{i}",domain="gsm8k",question=f"reserve {i}")] for i,r in enumerate(schedule)}
    design=dict(schedule=schedule,alternatives=alternatives,token_budget=100000)
    session=tmp_path/"sessions"/"first";session.mkdir(parents=True)
    write_json(session/"resume.json",dict(step=50,prior_spend=0))
    write_json(session/"resume_verified.json",dict(step=50,scheduler_step=50,optimizer_tensors=224,first_questions=m.scale.expected_ids(schedule,50)))
    spent=0
    def record(step,slot,attempt,raw):
        nonlocal spent
        original=schedule[step//2*6+slot];r=([original]+alternatives[original["id"]])[attempt-1]
        samples=[dict(id=r["id"],domain="gsm8k",length=10,correct=bool(v),raw_reward=v,reward=v,truncated=False) for v in raw]
        spent+=40;flags=raw_group_status(raw)
        out=dict(step=step,slot=slot,initial_id=original["id"],id=r["id"],domain="gsm8k",attempt=attempt,accepted=flags["mixed"],**flags,
                 samples=samples,generated_tokens=40,advantages=relative_advantages(raw)["advantages"],cumulative_generated_tokens=spent)
        append_prediction(session/"candidates.jsonl",out);return out
    record(50,0,1,[0.,0.,0.,0.]);groups=[record(50,0,2,[0.,1.,0.,1.])]
    groups.extend(record(50,slot,1,[0.,1.,0.,1.]) for slot in range(1,6))
    append_prediction(session/"multi_groups.jsonl",dict(step=50,groups=groups,questions=6,generated_tokens=240))
    for step in (51,52):append_prediction(session/"train_metrics.jsonl",dict(step=step,loss=0.,entropy=.1,kl=.01,grad_norm=1.))
    record(52,0,1,[0.,1.,0.,1.]) # Accepted but no full rollout and no optimizer update.
    result=m.audit(design,52)
    assert result["mixed_groups"]==6 and result["candidate_groups"]==8
    assert result["generated_tokens"]==320 and result["discarded_tokens"]==40
    assert result["committed_tokens"]==240 and result["accepted_but_unused_tokens"]==40
    assert result["tokens_per_committed_group"]==320/6
