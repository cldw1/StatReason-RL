from copy import deepcopy

import pytest

from src.evaluation.gsm8k_reproduction import paired_delta, pass_metrics, training_series
from src.evaluation.storage import append_prediction
from src.training.gsm8k_reproduction import ABLATIONS, ARMS, BoxedReward, read_settings
from src.utils.artifacts import write_json


def draws(key, n):
    return {"id": key, "samples": [{"correct": i < n, "tokens": 2, "truncated": False, "format_valid": True}
                                  for i in range(8)]}


def test_sampled_metrics_and_paired_panel():
    a = [draws("a", 0), draws("b", 2)]
    b = [draws("a", 1), draws("b", 3)]
    assert pass_metrics(a)["pass_at_1"] == 2/16
    assert pass_metrics(a)["pass_at_8"] == .5
    delta = paired_delta(a, b, 42)
    assert delta["pass_at_1"]["delta_pp"] == 12.5
    assert delta["pass_at_8"]["delta_pp"] == 50.
    with pytest.raises(ValueError):
        paired_delta(a, b[::-1], 42)
    with pytest.raises(ValueError):
        pass_metrics([a[0], a[0]])
    incomplete = deepcopy(b)
    incomplete[0]["samples"].pop()
    with pytest.raises(ValueError):
        pass_metrics(incomplete)


def test_reference_reward_separates_raw_truncation_and_penalty():
    s = dict(max_tokens=4, soft_buffer=2)
    records = {"a": {"answer":"2", "absolute_tolerance":0, "relative_tolerance":0}}
    scorer = BoxedReward(records, 9, s, True)
    rewards = scorer(completions=[r"\boxed{2}", r"\boxed{2}", r"\boxed{1}\boxed{2}"],
                     completion_ids=[[1,9], [1,2,3,4], [1,2,9]], record_id=["a"]*3)
    assert rewards == [1., -1., -.5]
    assert [x["strict"] for x in scorer.samples] == [True,False,False]


def test_recipe_keeps_model_and_rollout_reuse_aligned():
    pilot, official = read_settings("pilot"), read_settings("formal")
    assert pilot["revision"] == official["revision"] != read_settings("smoke")["revision"]
    assert pilot["eval_split"] == "validation" and official["eval_split"] == "official_test"
    assert official["steps"] > 150 and official["steps"] % official["save_every"] == 0
    assert official["save_every"] % official["reuse"] == 0
    assert [ABLATIONS[k] for k in ARMS] == [
        ("grpo",.2,False,False), ("grpo",.28,False,False), ("grpo",.2,True,False),
        ("dapo",.2,False,False), ("dapo",.28,True,True)]


def test_resume_preserves_spent_tokens_and_removes_replayed_groups(tmp_path):
    for name, start, generated in [("a",0,[0,2]), ("b",2,[2])]:
        session = tmp_path / "sessions" / name
        write_json(session / "resume.json", {"step":start})
        for step in generated:
            append_prediction(session / "groups.jsonl", {"step":step, "generated_tokens":17})
            append_prediction(session / "train_metrics.jsonl", {"step":step+1, "loss":.1, "entropy":.2})
    groups, metrics, costs = training_series(tmp_path)
    assert [g["step"] for g in groups] == [0,2]
    assert [m["step"] for m in metrics] == [1,3]
    assert sum(g["generated_tokens"] for g in costs) == 51


@pytest.mark.parametrize("accept_second", [True, False])
def test_online_resampling_uses_raw_correctness_and_stops_before_update(tmp_path, monkeypatch, accept_second):
    from types import SimpleNamespace
    import torch
    from trl import GRPOTrainer
    from src.evaluation.storage import read_predictions
    from src.training.dapo_mechanisms import DynamicSamplingBudgetExhausted
    from src.training.gsm8k_reproduction import GSMTrainer
    from src.training.group_rewards import relative_advantages

    trainer = SimpleNamespace(settings=dict(group_size=2, max_attempts=2, seed=42), arm="E4",
                              num_generations=2, max_completion_length=3, state=SimpleNamespace(global_step=0),
                              session=tmp_path, scorer=SimpleNamespace(), pool=[{"record_id":"a"},{"record_id":"b"}])
    def rollout(self, group):
        mixed = accept_second and group[0]["record_id"] == "b"
        # Shaped variance even in an all-wrong group must not cause acceptance.
        self.scorer.samples = [{"strict":False, "length":1, "reward":0.},
                               {"strict":mixed, "length":2, "reward":.5 if mixed else -.5}]
        advantages = relative_advantages([r["reward"] for r in self.scorer.samples])["advantages"]
        return dict(advantages=torch.tensor(advantages), completion_mask=torch.tensor([[1,0],[1,1]]),
                    num_items_in_batch=torch.tensor(3), ref_per_token_logps=torch.zeros(2,2),
                    old_per_token_logps=torch.zeros(2,2))
    monkeypatch.setattr(GRPOTrainer, "_generate_and_score_completions", rollout)
    # The zero-argument super() call requires an actual GSMTrainer instance.
    obj = object.__new__(GSMTrainer)
    obj.__dict__.update(vars(trainer))
    if accept_second:
        assert int(obj._generate_and_score_completions([obj.pool[0]]*2)["num_items_in_batch"]) == 3
    else:
        with pytest.raises(DynamicSamplingBudgetExhausted):
            obj._generate_and_score_completions([obj.pool[0]]*2)
    rows = read_predictions(tmp_path / "groups.jsonl")
    assert [(r["id"], r["accepted"]) for r in rows] == [("a", False), ("b", accept_second)]
    assert sum(r["generated_tokens"] for r in rows) == 6
