import importlib
from pathlib import Path

import pytest
import torch

from src.training.mixed_group_grpo import merge_group_outputs
from trl.trainer.utils import shuffle_sequence_dict, split_tensor_dict


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("65_run_mixed_token_loss")


def test_only_loss_type_changes(monkeypatch):
    m=entry(monkeypatch);s=dict(beta=.04,temperature=.8,learning_rate=1e-5,seed=42)
    treatment=m.controlled_config(s,99);baseline=dict(treatment,loss_type="grpo")
    assert m.check_config(s,baseline)==treatment
    assert treatment["loss_type"]=="dapo" and treatment["epsilon"]==treatment["epsilon_high"]==.2
    with pytest.raises(ValueError,match="Unexpected treatment"):
        m.check_config(s,dict(baseline,epsilon_high=.28))


def test_native_shuffle_and_microbatch_retain_entire_rollout_normalizer():
    groups=[]
    for width in range(2,8):
        groups.append(dict(prompt_ids=torch.ones(4,1,dtype=torch.long),prompt_mask=torch.ones(4,1,dtype=torch.long),
            completion_ids=torch.ones(4,width,dtype=torch.long),completion_mask=torch.ones(4,width,dtype=torch.long),
            advantages=torch.zeros(4),num_items_in_batch=torch.tensor(4*width)))
    merged=merge_group_outputs(groups,0);total=int(merged["completion_mask"].sum())
    assert total==108
    chunks=split_tensor_dict(shuffle_sequence_dict(merged),24)
    assert len(chunks)==24 and all(int(c["num_items_in_batch"])==total for c in chunks)
    assert sum(int(c["completion_mask"].sum()) for c in chunks)==total
    # Summing per-microbatch token losses divided by the shared normalizer
    # equals the full rollout's token mean, not the mean of rollout lengths.
    assert sum((c["completion_mask"].float().sum()/c["num_items_in_batch"]).item() for c in chunks)==pytest.approx(1.)


def test_length_weight_diagnostics_and_frozen_eval_judge(monkeypatch):
    m=entry(monkeypatch)
    a=dict(domain="gsm8k",length=200,correct=False,v2_correct=True,truncated=False)
    b=dict(domain="gsm8k",length=600,correct=True,v2_correct=True,truncated=False)
    data=m.length_diagnostics([dict(groups=[dict(samples=[a,b])])],True)["all"]
    assert data["1–256"]["relative_token_to_sequence_weight"]==pytest.approx(.5)
    assert data["513–896"]["relative_token_to_sequence_weight"]==pytest.approx(1.5)
    assert data["1–256"]["accuracy"]==0
    evaluated=m.length_diagnostics([dict(samples=[a,b])],False)["all"]
    assert evaluated["1–256"]["accuracy"]==1
    assert "relative_token_to_sequence_weight" not in evaluated["1–256"]
