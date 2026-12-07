"""Reference-protocol RL probes: training-only selection and exact resume checks."""
from pathlib import Path
import json
import random

from src.data.schema import canonical_json
from src.data.storage import read_jsonl
from src.rewards.numeric import verify_completion
from src.rewards.reference_math import verify_boxed_completion,PROTOCOL
from src.training.group_rewards import relative_advantages
from src.utils.artifacts import file_sha256

TASKS=('discrete_expectation','discrete_variance','bayes','conditional_probability',
       'binomial_probability','normal_mean_ci_endpoint','standard_error','gsm8k_math')


def record_keys(record):
    keys={('id',record['id']),('question',' '.join(record['question'].split()))}
    if record['source']!='openai/gsm8k':keys.add(('parameter',record['task_type'],canonical_json(record['parameters'])))
    return keys


def select_reference_records(root:Path,config:dict):
    settings=config['reference_probe'];pool=root/settings['rl_release'];protected=[];hashes={}
    if type(settings['groups']) is not int or not 1<=settings['groups']<=len(TASKS):
        raise ValueError('Reference probe groups must be between 1 and 8')
    # Only SFT/internal monitor/RL files participate. No old final test bodies.
    for sub in ('statistics_full','gsm8k'):
        directory=root/settings['sft_release']/sub
        manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        for split in ('sft','validation'):
            p=directory/(split+'.jsonl')
            if file_sha256(p)!=manifest['file_sha256'][p.name]:raise ValueError('SFT isolation file hash mismatch')
            hashes[str(p.relative_to(root))]=file_sha256(p);protected+=read_jsonl(p)
    # External IDs are already frozen by preparation. Their answers are not
    # consulted for selecting probe questions or designing the new protocol.
    prep=json.loads((root/'reports/math_sft_round1/preparation.json').read_text(encoding='utf-8'))
    protected_ids=set(prep['external_panel']['selected_ids'])
    external=[]
    for directory in (pool/'statistics_full',pool/'gsm8k',root/'data/processed/statreason-exact-curriculum-v1'):
        manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'));p=directory/'validation.jsonl'
        if file_sha256(p)!=manifest['file_sha256'][p.name]:raise ValueError('External isolation file hash mismatch')
        hashes[str(p.relative_to(root))]=file_sha256(p)
        external.extend(r for r in read_jsonl(p) if r['id'] in protected_ids)
    if {r['id'] for r in external}!=protected_ids:raise ValueError('External panel identity not found')
    protected.extend(external)
    forbidden=set().union(*(record_keys(r) for r in protected))
    candidates=[];excluded=[]
    for sub,source in [('statistics_full','statreason_synthetic'),('gsm8k','openai/gsm8k')]:
        directory=pool/sub;p=directory/'rl.jsonl'
        manifest=json.loads((directory/'manifest.json').read_text(encoding='utf-8'))
        if file_sha256(p)!=manifest['file_sha256'][p.name]:raise ValueError('RL source hash mismatch')
        hashes[str(p.relative_to(root))]=file_sha256(p)
        for r in read_jsonl(p):
            if r['split']!='rl' or r['source']!=source:raise ValueError('Reference probe reads RL split only')
            if r['id'] in protected_ids or record_keys(r)&forbidden:excluded.append(r['id'])
            else:candidates.append(r)
    rng=random.Random(config['reproducibility']['seed']);selected=[]
    for task in TASKS[:settings['groups']]:
        subset=sorted((r for r in candidates if r['task_type']==task),key=lambda r:r['id'])
        if not subset:raise ValueError('No isolated RL question for task '+task)
        selected.append(rng.choice(subset))
    return selected,{'selected_ids':[r['id'] for r in selected],'excluded_overlap_ids':excluded,
                     'candidate_count':len(candidates),'source_sha256':hashes,
                     'selection':'one RL question per task, frozen seed, no correctness filtering',
                     'official_test_accessed':False}


def audit_reference_rows(rows,records,generations,*,expected_signature=None,expected_generation=None):
    if type(generations) is not int or generations<2:raise ValueError('At least 2 completions per group required')
    by_id={r['id']:r for r in records};seen=set()
    if len(by_id)!=len(records):raise ValueError('Duplicate reference question IDs')
    for row in rows:
        key=(row['id'],row['sample_index'])
        if key in seen or row['id'] not in by_id or not 0<=row['sample_index']<generations:
            raise ValueError('Unexpected or duplicate reference probe sample')
        record=by_id[row['id']]
        if row['answer_protocol']!=PROTOCOL:raise ValueError('Reference answer protocol changed')
        if row['verification']!=verify_boxed_completion(row['completion'],record,truncated=row['truncated']).to_dict():
            raise ValueError('Reference probe reward does not reproduce')
        if row['legacy_verification']!=verify_completion(row['completion'],record,truncated=row['truncated']).to_dict():
            raise ValueError('Legacy score changed')
        if not row['effective_generation_verified']:raise ValueError('Unverified generation protocol')
        if expected_signature is not None and row['signature']!=expected_signature:raise ValueError('Reference run signature changed')
        if expected_generation is not None:
            actual=row['effective_generation_parameters']
            if any(actual[k]!=expected_generation[k] for k in ('do_sample','temperature','top_p','top_k','min_p','max_new_tokens')):
                raise ValueError('Reference generation settings changed')
        seen.add(key)
    groups=[]
    for record in records:
        subset=sorted((r for r in rows if r['id']==record['id']),key=lambda r:r['sample_index'])
        if len(subset)!=generations:continue
        rewards=[r['verification']['reward'] for r in subset]
        groups.append({'id':record['id'],'task_type':record['task_type'],'rewards':rewards,**relative_advantages(rewards)})
    return {'scope':'RL_training_question_signal_only_not_validation_accuracy','answer_protocol':PROTOCOL,
            'completed_answers':len(rows),'completed_groups':len(groups),'expected_groups':len(records),
            'mean_reward':sum(r['verification']['reward'] for r in rows)/len(rows) if rows else None,
            'format_valid_rate':sum(r['verification']['format_valid'] for r in rows)/len(rows) if rows else None,
            'legacy_strict_correct':sum(r['legacy_verification']['strict_correct'] for r in rows),
            'truncation_rate':sum(r['truncated'] for r in rows)/len(rows) if rows else None,
            'generated_tokens':sum(r['generated_token_count'] for r in rows),
            'returned_generation_seconds':sum(r.get('generation_seconds',0.) for r in rows),
            'peak_allocated_bytes_of_saved_answers':max((r.get('peak_allocated_bytes',0) for r in rows),default=0),
            'cost_scope':'saved answers including resumed rows; unreturned interrupted generations are not observable',
            'effective_group_rate':sum(not g['zero_variance'] for g in groups)/len(groups) if groups else None,
            'zero_variance_group_rate':sum(g['zero_variance'] for g in groups)/len(groups) if groups else None,
            'all_wrong_groups':sum(not any(g['rewards']) for g in groups),
            'all_correct_groups':sum(all(g['rewards']) for g in groups),
            'pass_at_8':sum(any(g['rewards']) for g in groups)/len(groups) if groups and generations==8 else None,
            'groups':groups,'RL_training_started':False}
