"""Completion-only reward diagnostics. Strict training rewards stay unchanged."""
from __future__ import annotations

from collections import defaultdict
from statistics import mean
import math

from src.evaluation.answer_diagnostics_v2 import diagnose_answer_v2
from src.rewards.numeric import completion_text, verify_completion
from src.training.group_rewards import relative_advantages


def diagnose_completion(completion, record: dict, *, truncated: bool) -> dict:
    text = completion_text(completion)
    strict = verify_completion(text, record, truncated=truncated).to_dict()
    numeric = diagnose_answer_v2(text, record, truncated=truncated, thinking=False)
    return {'strict': strict,
            'numeric_correct': numeric['numeric_correct_at_same_tolerance'],
            'candidate_correct_ignoring_truncation': numeric['candidate_correct_ignoring_truncation'],
            'numeric_parse_success': numeric['diagnostic_parse_success'],
            'numeric_answer_source': numeric['diagnostic_source'],
            'numeric_diagnostic_only': True, 'training_reward': float(strict['strict_correct'])}


def summarize_reward_groups(groups: list[dict]) -> dict:
    """Groups contain completion diagnostics, rewards, lengths and task labels.

    Count each returned rollout once. Raw strict correctness and shaped reward
    variance have separate denominators. These are training diagnostics, never
    validation accuracy or evidence of independent test improvement.
    """
    if not groups:
        raise ValueError('At least one complete reward group is required')
    rows = []
    for group in groups:
        samples = group['samples']
        if len(samples) < 2:
            raise ValueError('A reward group needs at least two completions')
        raw = [s['diagnostics']['training_reward'] for s in samples]
        shaped = [s['reward'] for s in samples]
        if any(v not in (0., 1.) for v in raw) or any(not math.isfinite(v) for v in shaped):
            raise ValueError('Invalid raw/shaped rewards')
        rows.append((group, raw, shaped))

    def aggregate(subset):
        samples = [s for g, _, _ in subset for s in g['samples']]
        return {
            'groups': len(subset), 'completions': len(samples),
            'strict_accuracy': mean(s['diagnostics']['strict']['strict_correct'] for s in samples),
            'numeric_accuracy': mean(s['diagnostics']['numeric_correct'] for s in samples),
            'format_valid_rate': mean(s['diagnostics']['strict']['format_valid'] for s in samples),
            'truncation_rate': mean(s['diagnostics']['strict']['truncated'] for s in samples),
            'reward_mean': mean(s['reward'] for s in samples),
            'raw_reward_mean': mean(s['diagnostics']['training_reward'] for s in samples),
            'raw_zero_variance_group_rate': mean(relative_advantages(raw)['zero_variance'] for _, raw, _ in subset),
            'raw_effective_group_rate': mean(not relative_advantages(raw)['zero_variance'] for _, raw, _ in subset),
            'shaped_effective_group_rate': mean(not relative_advantages(shaped)['zero_variance'] for _, _, shaped in subset),
            'all_wrong_groups': sum(not any(raw) for _, raw, _ in subset),
            'all_correct_groups': sum(all(raw) for _, raw, _ in subset),
            'mean_completion_tokens': mean(s['length'] for s in samples),
            'generated_tokens': sum(s['length'] for s in samples),
        }

    result = aggregate(rows)
    for field in ('task_type', 'difficulty'):
        buckets = defaultdict(list)
        for row in rows:
            buckets[str(row[0].get(field, 'unannotated'))].append(row)
        result['by_' + field] = {key: aggregate(value) for key, value in sorted(buckets.items())}
    result.update(scope='returned_rollouts_once_not_validation_accuracy',
                  strict_reward_changed=False, numeric_protocol='unique_terminal_scalar_v2_same_tolerance')
    return result


def audit_rollout_rewards(rollout: dict, records: dict) -> dict:
    groups = []
    for group in rollout['groups']:
        key = group['id']
        record = records[key]
        samples = []
        for row in rollout['completions']:
            if row['id'] != key:
                continue
            diagnostics = diagnose_completion(row['completion'], record,
                                               truncated=row['verification']['truncated'])
            if diagnostics['strict'] != row['verification']:
                raise ValueError('Stored verification differs from independent completion regrade')
            samples.append({'diagnostics': diagnostics, 'reward': row['reward'],
                            'length': len(row['completion_ids'])})
        groups.append({'task_type': record['task_type'],
                       'difficulty': record.get('difficulty', 'unannotated'), 'samples': samples})
    return summarize_reward_groups(groups)
