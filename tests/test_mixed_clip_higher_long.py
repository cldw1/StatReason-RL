import importlib
from pathlib import Path

import pytest


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("63_run_mixed_clip_higher")


def test_single_changed_config_field(monkeypatch):
    m=entry(monkeypatch)
    s=dict(beta=.04,temperature=.8,learning_rate=1e-5,seed=42)
    target=m.controlled_config(s,99)
    baseline=dict(target,epsilon_high=.2)
    assert m.check_config(s,baseline)==target
    assert target["epsilon"]==.2 and target["epsilon_high"]==.28
    assert target["max_steps"]==200 and target["num_iterations"]==2
    assert target["loss_type"]=="grpo" and target["shuffle_dataset"] is False
    with pytest.raises(ValueError,match="Unexpected treatment"):
        m.check_config(s,dict(baseline,learning_rate=2e-5))


def test_installed_native_config_preserves_asymmetric_clip(monkeypatch,tmp_path):
    from trl import GRPOConfig
    m=entry(monkeypatch)
    s=dict(beta=.04,temperature=.8,learning_rate=1e-5,seed=42)
    kwargs=m.controlled_config(s,99)
    # Build config on CPU; GPU-specific BF16 is already verified in the real plan.
    kwargs.update(bf16=False,use_cpu=True)
    args=GRPOConfig(output_dir=str(tmp_path),**kwargs)
    assert args.epsilon==.2 and args.epsilon_high==.28
    assert args.generation_batch_size==24 and args.max_steps==200
