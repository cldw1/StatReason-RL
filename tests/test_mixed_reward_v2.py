from src.training.mixed_group_grpo import MixedReward
from src.training.mixed_reward_v2 import MixedRewardV2
from src.training.group_rewards import relative_advantages


def test_v2_changes_only_valid_gsm_unit_answers():
    records = {"g": dict(domain="gsm8k", question="How many toy cars remain?", answer="10", allow_percentage=False,
                         absolute_tolerance=0, relative_tolerance=0)}
    texts = [r"\boxed{10}", r"\boxed{10} toy cars.", r"\boxed{11} toy cars.", r"\boxed{10} dollars"]
    ids = [[99], [99], [99], [1]]
    strict = MixedReward(records, 99, None)
    aligned = MixedRewardV2(records, 99, None)
    assert strict(texts, ids, ["g"]*4) == [1., 0., 0., 0.]
    actual = aligned(texts, ids, ["g"]*4)
    assert actual == [1., 1., 0., 0.]
    assert relative_advantages(actual)["advantages"][1] > 0
    assert aligned.samples[1]["v1_correct"] is False
    assert aligned.samples[1]["v2_correct"] is True
    assert aligned.samples[1]["reason"] == "v2_terminal_unit_correct"


def test_math_reward_is_unchanged():
    class Bridge:
        def check(self, gold, text, truncated):
            return {"correct": not truncated and gold == text, "status": "checked"}

    records = {"m": dict(domain="math", gold_latex="10")}
    strict = MixedReward(records, 99, Bridge())
    aligned = MixedRewardV2(records, 99, Bridge())
    texts, ids = ["10", "11", "10"], [[99], [99], [1]]
    assert aligned(texts, ids, ["m"]*3) == strict(texts, ids, ["m"]*3) == [1., 0., 0.]
    assert aligned.samples == strict.samples


def test_v2_does_not_reward_ambiguous_boxes():
    records = {"g": dict(domain="gsm8k", question="How many items remain?", answer="10", allow_percentage=False,
                         absolute_tolerance=0, relative_tolerance=0)}
    scorer = MixedRewardV2(records, 99, None)
    texts = [r"\boxed{10} or 11", r"\boxed{10} \boxed{11}", r"\boxed{10} dollars = 11", r"\boxed{10} not correct"]
    assert scorer(texts, [[99]]*4, ["g"]*4) == [0.]*4
