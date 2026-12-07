import importlib
from pathlib import Path

import pytest

from src.data.schema import question_key


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("61_evaluate_mixed_holdout")


def fixture():
    rows = [dict(id=f"g{i}", question=f"gsm question {i}", domain="gsm8k") for i in range(64)]
    math = [dict(id=f"m{s}-{l}-{i}", question=f"math question {s} {l} {i}", domain="math", subject=f"s{s}", level=f"Level {l}")
            for i in range(2) for s in range(7) for l in range(1, 4)]
    return rows+math, rows[:32]+math[:21]


def test_reserve_complement_is_deterministic_and_disjoint(monkeypatch):
    m = entry(monkeypatch)
    val, dev = fixture()
    hold = m.reserve_panel(val, dev, {"other"})
    assert hold == m.reserve_panel(val[::-1], dev[::-1], set())
    assert len(hold) == 53
    assert {r["id"] for r in hold}.isdisjoint(r["id"] for r in dev)
    assert {r["id"] for r in hold+dev} == {r["id"] for r in val}
    with pytest.raises(ValueError, match="overlaps"):
        m.reserve_panel(val, dev, {question_key(hold[0]["question"])})


def test_bootstrap_pairs_whole_questions(monkeypatch):
    m = entry(monkeypatch)

    def row(key, n):
        return dict(id=key, samples=[dict(domain="gsm8k", v2_correct=i<n) for i in range(4)])

    ref = [row("x", 1), row("y", 0)]
    candidate = [row("x", 2), row("y", 1)]
    result = m.compare(ref, candidate, 42)
    assert result["pass_at_1"]["delta_pp"] == 25.
    assert result["pass_at_1"]["paired_bootstrap95_pp"] == [25., 25.]
    assert result["pass_at_4"]["delta_pp"] == 50.
    with pytest.raises(ValueError, match="Unpaired"):
        m.compare(ref, candidate[::-1], 42)
