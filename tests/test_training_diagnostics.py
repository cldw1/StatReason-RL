"""Synthetic log fixtures test accounting only; they are never experiment results."""
import pytest

from src.evaluation.training_diagnostics import conditional_clip_rate, summarize_attempts


def test_conditional_clip_weights_tokens_and_keeps_undefined_separate():
    rows = [dict(positive_advantage_tokens=1, positive_effective_clip=1.),
            dict(positive_advantage_tokens=9, positive_effective_clip=0.),
            dict(positive_advantage_tokens=0, positive_effective_clip=None)]
    assert conditional_clip_rate(rows, 'positive') == pytest.approx(.1)
    assert conditional_clip_rate(rows[2:], 'positive') is None
    rows[0]['positive_effective_clip'] = None
    with pytest.raises(ValueError, match='measurement'):
        conditional_clip_rate(rows, 'positive')


def test_rejected_generation_tail_is_counted_once_not_as_training():
    rows = [dict(rollout_id=1, raw_rewards=[1., 0.], shaped_rewards=[0., 0.],
                 accepted_for_training=True, generated_tokens=10),
            dict(rollout_id=2, raw_rewards=[0., 0.], shaped_rewards=[0., 0.],
                 accepted_for_training=False, generated_tokens=7)]
    _, summary = summarize_attempts(rows, [1])
    assert summary['generated_tokens'] == 17
    assert summary['accepted_generated_tokens'] == 10
    assert summary['discarded_generated_tokens'] == summary['untrained_tail_tokens'] == 7
    assert summary['raw_effective_rate'] == .5
    assert summary['accepted_raw_effective_rate'] == 1.
    assert summary['accepted_shaped_effective_rate'] == 0.


def test_sampling_acceptance_must_correspond_to_real_optimizer_inputs():
    rows = [dict(rollout_id=1, raw_rewards=[1., 0.], shaped_rewards=[1., 0.],
                 accepted_for_training=True, generated_tokens=10)]
    with pytest.raises(ValueError, match='optimizer inputs'):
        summarize_attempts(rows, [])
    with pytest.raises(ValueError, match='unique'):
        summarize_attempts(rows * 2, [1])
