"""Regrade an RL probe against its immutable source records; no inference."""
from collections import Counter
import hashlib
import math

from src.data.schema import canonical_json
from src.evaluation.reward_probe import probe_diagnostics
from src.rewards.diagnostics import diagnose_completion
from src.training.group_rewards import relative_advantages


def audit_probe_groups(groups, records, identity, *, expected_generations):
    ids=[g['id'] for g in groups]
    if ids!=identity['ids'] or len(ids)!=len(set(ids)): raise ValueError('Probe question identity/order mismatch')
    observed=[]; errors=Counter(); virtual_g4=[]
    for group in groups:
        record=records[group['id']]
        if record['split']!='rl' or group['answer']!=record['answer']: raise ValueError('Gold/split mismatch')
        if group['question']!=record['question'] or len(group['completions'])!=expected_generations:
            raise ValueError('Question/completion count mismatch')
        reward=[]
        for c in group['completions']:
            d=diagnose_completion(c['completion'],record,truncated=c['truncated'])
            if d!=c['diagnostics'] or d['strict']!=c['verification']: raise ValueError('Probe regrade differs from saved verification')
            p=c.get('effective_generation_parameters',{})
            if not c.get('effective_generation_verified') or p['top_p']!=1 or p['top_k']!=0:
                raise ValueError('Unverified or filtered generation protocol')
            if c['generated_token_count']!=len(c['completion_token_ids']): raise ValueError('Token count mismatch')
            reward.append(d['training_reward'])
            category=('truncated' if c['truncated'] else 'strict_correct' if d['training_reward'] else
                      'numeric_correct_format_failure' if d['numeric_correct'] else
                      'parsed_wrong_numeric' if d['strict']['parse_success'] else 'unparsed_or_format_failure')
            errors[category]+=1
        relative=relative_advantages(reward)
        if reward!=group['rewards'] or relative['advantages']!=group['advantages']:
            raise ValueError('Group rewards/advantages do not match')
        n=len(reward); correct=int(sum(reward))
        if n>=4:
            choose=lambda a:math.comb(a,4) if a>=4 else 0
            virtual_g4.append(1-(choose(correct)+choose(n-correct))/math.comb(n,4))
        observed.append(group)
    summary=probe_diagnostics(observed)
    return {'summary':summary,'error_categories':dict(errors),
            'virtual_g4_mixed_rate':sum(virtual_g4)/len(virtual_g4) if virtual_g4 else None,
            'virtual_g4_scope':'enumeration within saved n-answer groups; not a new rollout experiment',
            'statistical_unit':'question; multiple samples of one question are not independent questions',
            'identity_signature_recomputed':hashlib.sha256(canonical_json({k:v for k,v in identity.items() if k!='signature'}).encode()).hexdigest(),
            'all_saved_diagnostics_reproduced':True,'reward_changed':False}
