"""Offline joins of existing single-GPU GRPO audit logs; never runs a model."""
from __future__ import annotations

from collections import defaultdict
import math
from statistics import mean

from src.data.storage import read_jsonl
from src.training.group_rewards import relative_advantages
from src.utils.artifacts import file_sha256
from .ablation_analysis import training_series
from .ablation_protocol import read


METRIC_DEFINITIONS = {
    'raw_reward': 'Accepted completion accuracy_reward mean; binary, before length shaping.',
    'shaped_reward': 'Accepted completion reward mean after explicit length penalty.',
    'policy_loss': 'GRPO: mean of answer-normalized micro losses; DAPO: sum of micro losses sharing the optimizer-step token denominator.',
    'kl': 'Completion-token-weighted exp(logp_ref-logp_current)-(logp_ref-logp_current)-1; sampled estimator, not an exact vocabulary KL.',
    'policy_entropy_raw': 'Full-vocabulary conditional entropy at T=1, weighted by valid completion tokens.',
    'policy_entropy_sampling': 'Conditional entropy after temperature/filtering; formal runs use T=.7, top_p=1, top_k=0. Visited histories differ across arms.',
    'grad_norm': 'Trainer-recorded gradient norm, distinct from loss and parameter delta.',
    'learning_rate': 'Learning rate recorded by Trainer for the optimizer update.',
    'ratio_min_max': 'Exact extrema over participating tokens in the update; microbatch quantiles cannot reconstruct global quantiles or the global mean.',
    'effective_high_clip': 'Positive-advantage upper-clipped tokens / all participating completion tokens.',
    'effective_low_clip': 'Negative-advantage lower-clipped tokens / all participating completion tokens.',
    'positive_conditional_clip': 'Clipped positive-advantage tokens / positive-advantage tokens; undefined when denominator is zero.',
    'negative_conditional_clip': 'Clipped negative-advantage tokens / negative-advantage tokens; undefined when denominator is zero.',
    'raw_effective_rate': 'Mixed binary-accuracy groups / all sampling attempts; includes rejected and final unsuccessful attempts.',
    'accepted_raw_effective_rate': 'Mixed binary-accuracy groups / groups actually passed to optimization, before reuse.',
    'accepted_shaped_effective_rate': 'Nonzero final shaped-reward sample std / accepted groups; separate from raw selection criterion.',
    'training_token_exposures': 'Sum of completion_mask valid tokens over all backward microsteps, including old-rollout reuse.',
    'generated_tokens': 'All returned completion tokens, EOS included, including rejected groups and the unsuccessful stopping tail; counted once per generation.',
    'step_seconds': 'Callback wall time since previous optimizer step; includes generation performed before that update.',
    'peak_allocated_bytes': 'Cumulative PyTorch allocated peak at the recorded step; not total physical GPU usage.',
    'window_comparisons': 'First/last 20% update-window means, descriptive only; not a fixed-prompt exploration test or a collapse detector.',
}


def conditional_clip_rate(rows, sign):
    """Conditional rates use sign-specific token counts, never microbatch means."""
    total = sum(row[sign + '_advantage_tokens'] for row in rows)
    if not total:
        return None
    numerator = 0.
    for row in rows:
        count = row[sign + '_advantage_tokens']
        value = row[sign + '_effective_clip']
        if count and (value is None or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError('missing or invalid conditional clipping measurement')
        if count:
            numerator += count * value
    return numerator / total


def summarize_attempts(attempts, policy_rollout_ids):
    """Preserve online attempt costs and distinguish raw and shaped zero variance."""
    if not attempts or len({a['rollout_id'] for a in attempts}) != len(attempts):
        raise ValueError('sampling attempts must be nonempty with unique rollout IDs')
    accepted = {a['rollout_id'] for a in attempts if a['accepted_for_training']}
    if accepted != set(policy_rollout_ids):
        raise ValueError('accepted attempts do not match actual optimizer inputs')
    groups = []
    for a in attempts:
        raw = relative_advantages(a['raw_rewards'])
        shaped = relative_advantages(a['shaped_rewards'])
        if any(v not in (0., 1.) for v in a['raw_rewards']):
            raise ValueError('accuracy rewards must be binary')
        groups.append({**a, 'raw_mean': raw['mean'], 'raw_sample_std': raw['sample_std'],
                       'shaped_sample_std': shaped['sample_std'],
                       'raw_zero_variance': raw['zero_variance'],
                       'shaped_zero_variance': shaped['zero_variance']})
    kept = [g for g in groups if g['accepted_for_training']]
    if not kept:
        raise ValueError('no actual training groups')
    last_training_attempt = max(i for i, g in enumerate(groups) if g['accepted_for_training'])
    summary = {
        'attempts': len(groups), 'accepted_groups': len(kept),
        'all_correct_groups': sum(all(v == 1 for v in g['raw_rewards']) for g in groups),
        'all_wrong_groups': sum(all(v == 0 for v in g['raw_rewards']) for g in groups),
        'raw_effective_rate': mean(not g['raw_zero_variance'] for g in groups),
        'accepted_raw_effective_rate': mean(not g['raw_zero_variance'] for g in kept),
        'accepted_shaped_effective_rate': mean(not g['shaped_zero_variance'] for g in kept),
        'generated_tokens': sum(g['generated_tokens'] for g in groups),
        'accepted_generated_tokens': sum(g['generated_tokens'] for g in kept),
        'discarded_generated_tokens': sum(g['generated_tokens'] for g in groups if not g['accepted_for_training']),
        'untrained_tail_tokens': sum(g['generated_tokens'] for g in groups[last_training_attempt + 1:]),
        'raw_mean_all_attempts': mean(g['raw_mean'] for g in groups),
        'raw_mean_accepted': mean(g['raw_mean'] for g in kept),
    }
    return groups, summary


def collect_training_diagnostics(root, row):
    """Join existing raw audits with their actual optimizer steps; no trainer edits."""
    run = root / row['run']
    result = training_series(root, row)
    policy = read_jsonl(run / 'policy_audit.jsonl')
    rollouts = {r['rollout_id']: r for r in read_jsonl(run / 'rollout_groups.jsonl')}
    logs = read_jsonl(run / 'train_metrics.jsonl')
    trainer = {r['step']: r for r in logs if r['event'] == 'trainer_log' and 'grad_norm' in r}
    timings = {r['step']: r for r in logs if r['event'] == 'optimizer_step'}
    by_step = defaultdict(list)
    for r in policy:
        by_step[r['optimizer_step'] + 1].append(r)
    used = {i for r in policy for i in r['rollout_id']}
    groups, summary = summarize_attempts(result['sampling'], used)
    for point in result['updates']:
        step = point['step']; micro = by_step[step]
        ids = {i for r in micro for i in r['rollout_id']}
        completions = [c for i in ids for c in rollouts[i]['completions']]
        point.update(
            learning_rate=trainer[step]['learning_rate'], step_seconds=timings[step]['step_seconds'],
            peak_allocated_bytes=timings[step]['peak_allocated_bytes'],
            peak_reserved_bytes=timings[step]['peak_reserved_bytes'],
            maximum_length=max(len(c['completion_ids']) for c in completions),
            training_token_exposures=sum(r['valid_tokens'] for r in micro),
            positive_conditional_clip=conditional_clip_rate(micro, 'positive'),
            negative_conditional_clip=conditional_clip_rate(micro, 'negative'),
            rollout_ids=sorted(ids),
            raw_reward_sample_std=relative_advantages([c['accuracy_reward'] for c in completions])['sample_std'],
            shaped_reward_sample_std=relative_advantages([c['reward'] for c in completions])['sample_std'],
        )
        for name, value in point.items():
            if isinstance(value, (int, float)) and not math.isfinite(value):
                raise ValueError(f'nonfinite diagnostic at step {step}: {name}')
    resources = read(run / 'resource_metrics.json')
    exposures = sum(p['training_token_exposures'] for p in result['updates'])
    if summary['generated_tokens'] != resources['total_generated_tokens'] or exposures != resources['effective_training_tokens_including_reuse']:
        raise ValueError('resource and token accounting mismatch')
    window = max(1, len(result['updates']) // 5)
    summary.update(
        optimizer_steps=len(result['updates']), training_token_exposures=exposures,
        positive_conditional_clip=conditional_clip_rate(policy, 'positive'),
        negative_conditional_clip=conditional_clip_rate(policy, 'negative'),
        ratio_near_one_updates=sum(abs(p['ratio_min']-1) < 1e-5 and abs(p['ratio_max']-1) < 1e-5 for p in result['updates']),
        ratio_near_one_threshold=1e-5, window_updates=window,
        windows={field: {'first': mean(p[field] for p in result['updates'][:window]),
                         'last': mean(p[field] for p in result['updates'][-window:])}
                 for field in ['raw_reward', 'policy_entropy_raw', 'kl', 'mean_length', 'truncation_rate']},
        source_sha256={name: file_sha256(run / name) for name in
                       ['train_metrics.jsonl', 'policy_audit.jsonl', 'rollout_groups.jsonl', 'sampling_audit.jsonl', 'resource_metrics.json']},
        missing_historical_metrics=['global_ratio_mean_and_global_quantiles',
                                    'fixed_probe_entropy', 'online_validation_accuracy_by_update'],
    )
    return {'run': row['run'], 'updates': result['updates'], 'groups': groups, 'summary': summary}
