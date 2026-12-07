import importlib
from pathlib import Path


def probe_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("55_probe_mixed_rollouts")


def test_paired_prefix_counts_eos_at_boundary(monkeypatch):
    p = probe_module(monkeypatch)
    seq = [1, 2, 9]
    assert p.prefix_view(seq, 2, 9, str) == dict(tokens=2, truncated=True, completion="[1, 2]")
    assert p.prefix_view(seq, 3, 9, str)["truncated"] is False
    assert p.prefix_view(seq + [0, 0], 5, 9, str)["tokens"] == 3


def test_group_counterfactual_cost_and_metric_denominators(monkeypatch):
    p = probe_module(monkeypatch)
    samples = [{"512": dict(correct=i < 4, tokens=2, truncated=False, status="correct" if i < 4 else "wrong")}
               for i in range(8)]
    result = p.summarize([{"id": "a", "samples": samples}], 512)
    assert result["pass_at_1"] == .5 and result["pass_at_8"] == 1
    assert result["group_sizes"]["G4_first"]["mixed"] == 0
    assert result["group_sizes"]["G4_two"]["mixed"] == 0
    assert result["group_sizes"]["G8"]["mixed"] == 1
    assert result["group_sizes"]["G8"]["tokens_per_mixed_group"] == 16
