import pytest

from src.rewards.reference_math import verify_boxed_completion
from src.rewards.reference_math_v2 import (ReferenceMathRewardV2, assess_boxed_completion_v2,
                                           verify_boxed_completion_v2)


def gold(question="How many toy cars does Mia have?", answer="10"):
    return {"question": question, "answer": answer, "allow_percentage": False,
            "absolute_tolerance": 0, "relative_tolerance": 0}


@pytest.mark.parametrize("suffix", [" dollars.", r"\) minutes.", r"\] kg.",
                                    " toy cars.", " more toy cars", " °F.", " square meters."])
def test_unit_suffix_has_separate_math_and_format_verdicts(suffix):
    text = r"\boxed{10}" + suffix
    result = assess_boxed_completion_v2(text, gold())
    assert result.original == verify_boxed_completion(text, gold())
    assert not result.original.format_valid and not result.original.strict_correct
    assert result.relaxed.strict_correct and result.relaxed.reward == 1
    assert result.unit_suffix and result.unit_rule


@pytest.mark.parametrize("text", [
    r"\boxed{10} or 12", r"\boxed{10} dollars. Actually 12.", r"\boxed{10} dollars but wrong",
    r"\boxed{10} not correct", r"\boxed{10} is wrong", r"\boxed{10} \boxed{12}",
    r"\boxed{10} FINAL_ANSWER: 12", r"\boxed{10} 5 dollars", r"\boxed{10} dollars = 12",
    r"\boxed{10} nonsense", r"\boxed{10} marbles", r"\boxed{10 dollars.",
    r"\boxed{10} percent", r"\boxed{10%} dollars", r"\boxed{10} dollars to buy 3 books",
    r"\boxed{2*5} dollars", r"\boxed{1/0} dollars", r"\boxed{nan} dollars",
    r"\boxed{10} \boxed", r"\boxed{10} dollars </think>", r"\boxed{10} dollars extra text",
    "\\boxed{10} dollars\u200b", "\\boxed{10} dollars\n12", "\\boxed{10}\nnot correct",
])
def test_ambiguous_or_invalid_answers_stay_rejected(text):
    result = assess_boxed_completion_v2(text, gold())
    assert result.relaxed.reward == 0
    assert result.original == verify_boxed_completion(text, gold())


def test_v2_accepts_only_grounded_count_units():
    suffix = r"\boxed{10} marbles."
    assert verify_boxed_completion_v2(suffix, gold("How many marbles remain?")).strict_correct
    assert not verify_boxed_completion_v2(suffix, gold()).strict_correct
    assert not verify_boxed_completion_v2(r"\boxed{10} not correct", gold("How many not correct?")).strict_correct


def test_no_format_credit_for_wrong_math_and_no_credit_for_truncation():
    v = assess_boxed_completion_v2(r"\boxed{11} dollars.", gold())
    assert v.relaxed.format_valid and not v.relaxed.numeric_correct and v.relaxed.reward == 0
    assert verify_boxed_completion_v2(r"\boxed{10} dollars.", gold(), truncated=True).reward == 0
    assert verify_boxed_completion_v2(r"\boxed{10.00001} dollars.", gold()).reward == 0


def test_exact_v1_valid_answers_unchanged():
    text = r"\[\boxed{10}\]."
    v = assess_boxed_completion_v2(text, gold())
    assert v.original == v.relaxed and v.relaxed.reward == 1


def test_reward_adapter_reports_two_protocols_and_requires_eos():
    score = ReferenceMathRewardV2({"x": gold()}, [99])
    texts = [r"\boxed{10} dollars", r"\boxed{10} toy cars", r"\boxed{11} dollars"]
    assert score(texts, [[99], [3], [99]], ["x"] * 3) == [1., 0., 0.]
    assert not score.last_rows[0]["original_verification"]["format_valid"]
    assert score.last_rows[0]["verification"]["format_valid"]
    assert score.last_rows[1]["verification"]["truncated"]
    with pytest.raises(TypeError):
        score([[{"role": "user", "content": texts[0]}]], [[99]], ["x"])
