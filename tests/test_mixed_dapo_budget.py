import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from trl import GRPOTrainer

from src.evaluation.storage import read_predictions
from src.training.dapo_mechanisms import DynamicSamplingBudgetExhausted
from src.training.group_rewards import relative_advantages
from src.training.mixed_group_dapo import ComputeBudget, MixedDAPOTrainer, ShapedMixedReward


def test_budget_reserves_worst_case_and_counts_rejected_tokens():
    b=ComputeBudget(100,40)
    b.reserve(50);b.record(30,50)
    assert b.spent==70
    with pytest.raises(DynamicSamplingBudgetExhausted,match="token_budget"):
        b.reserve(31)


def test_reward_keeps_raw_correctness_separate_from_length_penalty():
    records={"a":dict(domain="gsm8k",question="What is ten?",answer="10",absolute_tolerance=0,relative_tolerance=0)}
    r=ShapedMixedReward(records,99,None)
    assert r([r"\boxed{10}"],[[1]*1023+[99]],["a"])==[0.]
    assert r.samples[0]["raw_reward"]==1. and r.samples[0]["penalty"]==-1.


def mocked_rollout(monkeypatch,tmp_path,limit):
    def native(self,group):
        key=group[0]["record_id"]
        raw=[0.,0.] if key=="a" else [0.,1.]
        # The all-wrong group has shaped variance; it must still be rejected.
        rewards=[0.,-.5] if key=="a" else raw
        self.scorer.samples=[dict(id=key,domain="gsm8k",length=2,correct=bool(v),raw_reward=v,reward=w)
                             for v,w in zip(raw,rewards)]
        return dict(prompt_ids=torch.ones(2,1,dtype=torch.long),prompt_mask=torch.ones(2,1,dtype=torch.long),
                    completion_ids=torch.ones(2,2,dtype=torch.long),completion_mask=torch.ones(2,2,dtype=torch.long),
                    num_items_in_batch=torch.tensor(4),advantages=torch.tensor(relative_advantages(rewards)["advantages"]),
                    old_per_token_logps=torch.zeros(2,2),ref_per_token_logps=torch.zeros(2,2))
    monkeypatch.setattr(GRPOTrainer,"_generate_and_score_completions",native)
    t=object.__new__(MixedDAPOTrainer);t.settings=dict(group_size=2,questions_per_rollout=2,max_tokens=2)
    t.alternatives={"a":[{"record_id":"a2"}],"b":[]};t.budget=ComputeBudget(limit)
    t.session=tmp_path;t.scorer=SimpleNamespace();t.state=SimpleNamespace(global_step=0)
    t.processing_class=SimpleNamespace(pad_token_id=0)
    return t,[{"record_id":"a"}]*2+[{"record_id":"b"}]*2


def test_full_rollout_merges_only_mixed_groups(monkeypatch,tmp_path):
    t,inputs=mocked_rollout(monkeypatch,tmp_path,12)
    merged=t._generate_and_score_completions(inputs)
    assert int(merged["num_items_in_batch"])==8 and t.budget.spent==12
    assert [x["accepted"] for x in read_predictions(tmp_path/"candidates.jsonl")]==[False,True,True]
    assert [x["id"] for x in read_predictions(tmp_path/"multi_groups.jsonl")[0]["groups"]]==["a2","b"]


def test_budget_exhaustion_does_not_return_partial_optim_batch(monkeypatch,tmp_path):
    t,inputs=mocked_rollout(monkeypatch,tmp_path,8)
    with pytest.raises(DynamicSamplingBudgetExhausted,match="token_budget"):
        t._generate_and_score_completions(inputs)
    assert t.budget.spent==8 and not (tmp_path/"multi_groups.jsonl").exists()


def test_reserve_is_disjoint_and_domain_level_matched(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    m=importlib.import_module("59_run_mixed_dapo_budget");monkeypatch.setattr(m,"MAX_ATTEMPTS",3)
    pool=[dict(id=f"g{i}",domain="gsm8k",question=f"g question {i}") for i in range(7)]
    pool += [dict(id=f"m{i}",domain="math",level="Level 2",question=f"m question {i}") for i in range(4)]
    schedule=[pool[0],pool[1],pool[7]]
    reserves=m.allocate_reserves(schedule,pool,set())
    assert reserves==m.allocate_reserves(schedule,pool[::-1],set())
    ids=[r["id"] for group in reserves.values() for r in group]
    assert len(set(ids))==6 and not set(ids)&{r["id"] for r in schedule}
    assert all(r["domain"]=="math" and r["level"]=="Level 2" for r in reserves["m0"])
