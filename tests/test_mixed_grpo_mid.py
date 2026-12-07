import importlib
from pathlib import Path
from itertools import islice


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("58_train_mixed_mid")


def test_schedule_is_deterministic_and_balanced(monkeypatch):
    m=entry(monkeypatch)
    rows=[dict(id=f"g{i}",question=f"gsm question {i}",domain="gsm8k") for i in range(110)]
    for level in range(1,4):
        rows.extend(dict(id=f"m{level}-{i}",question=f"math question {level}-{i}",domain="math",level=f"Level {level}") for i in range(25))
    schedule=m.select_schedule(rows,{"g0"})
    assert schedule==m.select_schedule(rows[::-1],{"g0"})
    assert len(schedule)==150 and "g0" not in {r["id"] for r in schedule}
    for start in range(0,150,6):
        assert [r["domain"] for r in schedule[start:start+6]]==["gsm8k"]*4+["math"]*2


def test_native_sampler_repeats_each_six_group_rollout(monkeypatch):
    from trl.trainer.utils import RepeatSampler
    m=entry(monkeypatch)
    sampler=RepeatSampler(list(range(150)),mini_repeat_count=m.GROUP,batch_size=m.QUESTIONS,
                          repeat_count=24*m.REUSE,shuffle=False,seed=42)
    # 24 prompt/completion slots, reused for two 24-microstep updates.
    first=list(islice(iter(sampler),24*48+24))
    expected=[i for i in range(6) for _ in range(4)]
    assert first[:24*48]==expected*48
    assert first[-24:]==[i for i in range(6,12) for _ in range(4)]


def test_primary_metrics_are_per_question_not_fake_pass8(monkeypatch):
    m=entry(monkeypatch)
    rows=[{"domain":"gsm8k","samples":[dict(domain="gsm8k",v2_correct=i<1,v1_correct=False,truncated=False,length=5) for i in range(4)]},
          {"domain":"gsm8k","samples":[dict(domain="gsm8k",v2_correct=False,v1_correct=False,truncated=True,length=5) for _ in range(4)]}]
    result=m.metrics(rows)
    assert result["pass_at_1"]==1/8 and result["pass_at_4"]==.5 and result["truncated_rate"]==.5
    assert result["v1_pass_at_1"]==0 and "pass_at_8" not in result
