import importlib
from pathlib import Path

import pytest

from src.data.schema import question_key


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("67_evaluate_frozen_gsm8k")


def test_deterministic_panel_excludes_training_and_duplicate_questions(monkeypatch):
    m=entry(monkeypatch)
    raw=[dict(question=q,answer="reasoning\n#### 10") for q in ("First question","Second question","First question","Train overlap","Third question")]
    blocked={question_key("Train overlap")}
    rows,stats=m.select_panel(raw,blocked,count=3)
    assert rows==m.select_panel(raw,blocked,count=3)[0]
    assert len({question_key(r["question"]) for r in rows})==3
    assert all(r["split"]=="official_test" and question_key(r["question"]) not in blocked for r in rows)
    assert stats==dict(eligible=3,excluded_duplicate_or_train_overlap=2)


def test_eight_draw_metrics_keep_primary_and_strict_separate(monkeypatch):
    m=entry(monkeypatch)
    def row(key,correct,strict):
        return dict(id=key,samples=[dict(v2_correct=v,v1_correct=w,length=10,truncated=False) for v,w in zip(correct,strict,strict=True)])
    a=row("a",[1,0,0,0,0,0,0,0],[0]*8)
    b=row("b",[0,0,0,0,1,0,0,0],[0,0,0,0,1,0,0,0])
    metrics=m.metrics([a,b])
    assert metrics["pass_at_1"]==.125 and metrics["pass_at_4"]==.5 and metrics["pass_at_8"]==1.
    assert metrics["v1_strict"]["pass_at_1"]==1/16
    assert metrics["generated_tokens"]==160 and metrics["answers"]==16
    with pytest.raises(ValueError,match="eight draws"):
        m.scores([dict(id="x",samples=[dict(v2_correct=True)]*4)])


def test_paired_comparison_uses_question_clusters_and_checks_order(monkeypatch):
    m=entry(monkeypatch)
    a=[dict(id=k,samples=[dict(v2_correct=True)]*8) for k in ("one","two")]
    b=[dict(id=k,samples=[dict(v2_correct=False)]*8) for k in ("one","two")]
    for item in m.paired(a,b).values():
        assert item==dict(delta_pp=100.,paired_bootstrap95_pp=[100.,100.])
    with pytest.raises(ValueError,match="Pairing differs"):
        m.paired(a,b[::-1])
