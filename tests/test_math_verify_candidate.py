import pytest

from src.rewards.math_verify_candidate import final_box, SymbolicWorker


@pytest.mark.parametrize("text,expected", [(r"\boxed{\frac{1}{2}}.", r"\frac{1}{2}"),
    (r"\[\boxed{\{1,2\}}\].", r"\{1,2\}"), (r"Therefore \boxed{2x+1}", "2x+1")])
def test_balanced_terminal_box(text, expected):
    assert final_box(text) == expected


@pytest.mark.parametrize("text", [r"\boxed{12} or \boxed{13}", r"\boxed{12} actually 13",
    r"\boxed{12", r"\boxed{12} \fbox{13}", r"\boxed{12} FINAL_ANSWER: 13",
    r"\boxed{}", "The last number is 12", "\\boxed{12}\u200b"])
def test_reject_ambiguous_or_malformed_formats(text):
    assert final_box(text) is None


def test_rejected_prediction_does_not_start_worker():
    with SymbolicWorker() as worker:
        assert worker.check("12", r"\boxed{12}", truncated=True).status == "format_rejected"
        assert worker.proc is None
