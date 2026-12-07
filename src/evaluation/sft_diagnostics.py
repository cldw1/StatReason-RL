"""Independent SFT completion audit and teacher-forced token diagnostics."""
from collections import Counter
from pathlib import Path
import json
import math

from src.data.storage import read_jsonl
from src.evaluation.math_sft_report import summarize_math_rows
from src.rewards.diagnostics import diagnose_completion
from src.utils.artifacts import file_sha256


def token_roles(input_ids, labels, offsets, rendered_text, eos_id):
    """Classify supervised *target* positions, including tokens crossing a boundary."""
    if not (len(input_ids)==len(labels)==len(offsets)):
        raise ValueError('Token, label and offset lengths differ')
    marker='FINAL_ANSWER:'
    # The system instruction also contains the marker; the final occurrence is
    # the supervised assistant answer. Never score the prompt's marker tokens.
    start=rendered_text.rfind(marker)
    if start<0:raise ValueError('Missing reference answer marker')
    end=start+len(marker)
    roles=[]
    for position,(token,label,(left,right)) in enumerate(zip(input_ids,labels,offsets,strict=True)):
        if label==-100:role='masked'
        elif position==0 or label!=token:raise ValueError('Invalid causal target label')
        elif token==eos_id:role='eos'
        elif right>start and left<end:role='marker'
        elif left>=end:role='answer'
        else:role='body'
        roles.append(role)
    if not any(role=='marker' for role in roles):raise ValueError('No supervised marker tokens')
    return roles


def aggregate_token_losses(losses,roles):
    """Use token-weighted means; masked prompt positions receive no loss credit."""
    if len(losses)!=len(roles):raise ValueError('Loss and role lengths differ')
    sums=Counter();counts=Counter()
    for loss,role in zip(losses,roles,strict=True):
        if role=='masked':continue
        if not math.isfinite(loss) or loss<0:raise ValueError('Invalid token NLL')
        sums[role]+=loss;counts[role]+=1
        sums['all']+=loss;counts['all']+=1
    return {role:{'tokens':counts[role],'nll_sum':sums[role],'mean_nll':sums[role]/counts[role]}
            for role in counts}


def audit_math_sft(root:Path,state:dict):
    """Regrade all 136 real completions and verify the exported adapter identity."""
    from src.models.lora import validate_adapter
    stages=state['stages'];train=Path(stages['sft_train']['run'])
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    status=read(train/'run_status.json');updates=read(train/'parameter_updates.json')
    reload=read(train/'reload_verification.json');metadata=read(train/'adapter/adapter_metadata.json')
    if status['status']!='completed' or status['optimizer_steps']!=stages['sft_train']['actual_steps']:
        raise ValueError('SFT status/actual steps mismatch')
    if not updates['changed_tensor_count'] or not reload['adapter_parameters_exact_match'] or not reload['probe_logits_exact_match']:
        raise ValueError('SFT parameter update/reload failed')
    adapter=validate_adapter(train/'adapter',metadata['base_repository'],metadata['base_revision'])
    evaluated=read(Path(stages['sft_eval']['run'])/'adapter_identity.json')
    if adapter!=evaluated:raise ValueError('Evaluated adapter differs from SFT export')
    prep=read(root/'reports/math_sft_round1/preparation.json')
    if read(train/'data_selection.json')!=prep['sft']:raise ValueError('SFT data changed')
    identity=read(train/'training_identity.json')
    # Compare against the recorded source snapshot, so later development does
    # not rewrite the code identity of this already completed experiment.
    for name,expected in identity['source_sha256'].items():
        if file_sha256(train/'code_snapshot'/name)!=expected:raise ValueError('SFT source snapshot changed')
    result={'training':{'actual_steps':status['optimizer_steps'],'selected_checkpoint_step':metadata['training_steps'],
                        'changed_lora_tensors':updates['changed_tensor_count'],'reload':reload,
                        'resources':read(train/'resource_metrics.json')},'arms':{},'prediction_sha256':{},
            'scope':'development_validation_not_final_test','old_final_test_accessed':False}
    previous_rows=None
    original_results=read(Path(state['directory'])/'results.json')
    for name in ('base_eval','sft_eval'):
        run=Path(stages[name]['run']);rows=read_jsonl(run/'evaluation_predictions.jsonl')
        if read(run/'run_status.json')['status']!='completed':raise ValueError('Incomplete evaluation')
        if [r['id'] for r in rows]!=prep['external_panel']['selected_ids']:raise ValueError('Panel identity/order changed')
        key='before' if name=='base_eval' else 'after'
        if file_sha256(run/'evaluation_predictions.jsonl')!=original_results['prediction_sha256'][key]:
            raise ValueError('Predictions changed after the original report')
        if previous_rows is not None:
            fields=('question','answer','absolute_tolerance','relative_tolerance','allow_percentage','prompt_text','generation_batch_size')
            if any(a[f]!=b[f] for a,b in zip(previous_rows,rows,strict=True) for f in fields):
                raise ValueError('Before/after question, prompt or grading changed')
        previous_rows=rows
        summary=summarize_math_rows(rows)
        summary['marker_occurrences']=sum(r['completion'].count('FINAL_ANSWER:') for r in rows)
        summary['boxed_completions']=sum(r'\boxed{' in r['completion'] for r in rows)
        summary['by_task']={}
        for task in sorted({r['task_type'] for r in rows}):
            subset=[r for r in rows if r['task_type']==task]
            summary['by_task'][task]={'questions':len(subset),'strict':sum(r['verification']['strict_correct'] for r in subset),
                                     'numeric':sum(diagnose_completion(r['completion'],r,truncated=r['truncated'])['numeric_correct'] for r in subset)}
        result['arms'][name]=summary
        result['prediction_sha256'][name]=file_sha256(run/'evaluation_predictions.jsonl')
    return result
