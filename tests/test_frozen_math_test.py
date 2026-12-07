import importlib
from pathlib import Path

import pytest

from src.data.schema import question_key


def entry(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    return importlib.import_module("68_evaluate_frozen_math")


def test_stratified_panel_and_eligibility_are_deterministic(monkeypatch):
    m=entry(monkeypatch)
    subjects=("algebra","geometry");levels=("Level 1","Level 5")
    raw={s:[dict(problem=f"{s} {level} question {i}",solution=r"result \boxed{10}",level=level,type=s) for level in levels for i in range(6)] for s in subjects}
    blocked={question_key(raw["algebra"][0]["problem"])}
    raw["algebra"][1]["solution"]="No box"
    rows,stats=m.select_panel(raw,blocked,lambda r:True,lambda r:(True,"correct"),subjects,levels,2)
    assert len(rows)==8 and len({question_key(r["question"]) for r in rows})==8
    assert stats["strata"]=={f"{s}:{l}":2 for s in subjects for l in levels}
    assert stats["excluded"]=={"duplicate_or_overlap":1,"ineligible_gold":1}
    assert rows==m.select_panel(raw,blocked,lambda r:True,lambda r:(True,"correct"),subjects,levels,2)[0]
    with pytest.raises(ValueError,match="Insufficient eligible"):
        m.select_panel(raw,blocked,lambda r:False,lambda r:(True,"correct"),subjects,levels,2)


def test_gold_eligibility_does_not_hide_worker_failure(monkeypatch):
    m=entry(monkeypatch)
    class Bridge:
        def __init__(self,msg):self.msg=msg
        def check(self,*args):raise RuntimeError(self.msg)
    assert m.check_gold(Bridge("Unreliable symbolic verdict: gold_unparsed"),dict(gold_latex="x"))==(False,"gold_unparsed")
    with pytest.raises(RuntimeError,match="timed out"):
        m.check_gold(Bridge("Independent math reward worker timed out"),dict(gold_latex="x"))


def test_math_metrics_and_stratified_paired_intervals(monkeypatch):
    m=entry(monkeypatch)
    def row(key,level,correct):
        return dict(id=key,subject="algebra",level=level,samples=[dict(correct=v,reason="correct" if v else "wrong",length=10,truncated=False) for v in correct])
    a=[row("a","Level 1",[True]*8),row("b","Level 5",[False]*8)]
    b=[row("a","Level 1",[False]*8),row("b","Level 5",[False]*8)]
    assert m.metrics(a)["pass_at_1"]==m.metrics(a)["pass_at_8"]==.5
    assert m.metrics(a)["verdict_counts"]=={"correct":8,"wrong":8}
    for pair in m.paired(a,b).values():assert pair==dict(delta_pp=50.,paired_bootstrap95_pp=[50.,50.])
    with pytest.raises(ValueError,match="Pairing differs"):
        m.paired(a,b[::-1])
