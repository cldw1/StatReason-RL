import importlib
from pathlib import Path
from collections import Counter

import pytest

from src.data.schema import question_key


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("62_scale_mixed_grpo")


def test_scale_schedule_preserves_prefix_and_new_quotas(monkeypatch):
    m = entry(monkeypatch)
    g = [dict(id=f"g{i}", question=f"GSM problem {i}", domain="gsm8k") for i in range(500)]
    math = [[dict(id=f"m{level}-{i}", question=f"MATH {level} question {i}", domain="math", level=f"Level {level}") for i in range(160)] for level in (1, 2, 3)]
    prefix = []
    for i in range(25):
        prefix.extend(g[i*4:i*4+4] + math[0][i*2:i*2+2])
    pool = g + sum(math, [])
    blocked = {question_key(g[105]["question"]), question_key(math[1][7]["question"])}
    rows = m.select_schedule(prefix, pool, blocked)
    assert rows == m.select_schedule(prefix, pool[::-1], blocked)
    assert rows[:150] == prefix and len(rows) == 600
    assert len({r["id"] for r in rows}) == 600
    assert not {question_key(r["question"]) for r in rows[150:]} & blocked
    for start, end, expected in ((150, 300, {"Level 1":5, "Level 2":30, "Level 3":15}), (300, 600, {"Level 1":10,"Level 2":60,"Level 3":30})):
        assert Counter(r["level"] for r in rows[start:end] if r["domain"] == "math") == expected
    for start in range(0, 600, 6):
        assert [r["domain"] for r in rows[start:start+6]] == ["gsm8k"]*4+["math"]*2
    assert m.expected_ids(rows, 50) == [r["id"] for r in rows[150:156]]
    with pytest.raises(ValueError):
        m.expected_ids(rows, 51)


def test_native_resume_skip_points_to_fresh_group():
    from accelerate import skip_first_batches
    from torch.utils.data import DataLoader
    from trl.trainer.utils import RepeatSampler
    data = list(range(600))
    sampler = RepeatSampler(data, mini_repeat_count=4, batch_size=6, repeat_count=48, shuffle=False, seed=42)
    loader = DataLoader(data, sampler=sampler, batch_size=24)
    # Transformers skips global_step * gradient_accumulation_steps batches
    # in the current epoch; TRL yields one generation batch of 24 here.
    assert len(loader) == 200*24
    for step in (50, 60, 100, 198):
        first = next(iter(skip_first_batches(loader, step*24))).tolist()
        assert first == [i for i in range(step*3, step*3+6) for _ in range(4)]
