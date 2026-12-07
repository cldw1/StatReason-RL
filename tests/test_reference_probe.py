from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from src.evaluation.reference_probe import select_reference_records,audit_reference_rows,TASKS
from src.rewards.numeric import verify_completion
from src.rewards.reference_math import verify_boxed_completion,PROTOCOL
from src.utils.artifacts import file_sha256,write_json


def record(name,task='bayes',source='statreason_synthetic',split='rl',parameter=1):
    return {'id':name,'task_type':task,'source':source,'split':split,'question':name,
            'parameters':{'v':parameter},'answer':'1','allow_percentage':False,
            'absolute_tolerance':1e-8,'relative_tolerance':1e-8}


def save(directory,files):
    directory.mkdir(parents=True,exist_ok=True)
    for name,rows in files.items():
        (directory/name).write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    write_json(directory/'manifest.json',{'file_sha256':{name:file_sha256(directory/name) for name in files}})


def selection_fixture(root):
    stats=[record('rl-'+task,task=task,parameter=10) for task in TASKS[:-1]]
    stats += [record('alias-of-train',task='bayes',parameter=1),record('alias-of-external',task='bayes',parameter=99)]
    external=record('external',split='validation',parameter=99)
    save(root/'rl/statistics_full',{'rl.jsonl':stats,'validation.jsonl':[external]})
    save(root/'rl/gsm8k',{'rl.jsonl':[record('gsm',task=TASKS[-1],source='openai/gsm8k')],'validation.jsonl':[]})
    for sub,source in [('statistics_full','statreason_synthetic'),('gsm8k','openai/gsm8k')]:
        save(root/'sft'/sub,{'sft.jsonl':[record('train-'+sub,source=source,split='sft')],'validation.jsonl':[]})
    save(root/'data/processed/statreason-exact-curriculum-v1',{'validation.jsonl':[]})
    write_json(root/'reports/math_sft_round1/preparation.json',{'external_panel':{'selected_ids':['external']}})
    return {'reference_probe':{'rl_release':'rl','sft_release':'sft','groups':8},'reproducibility':{'seed':42}}


def test_reference_selection_excludes_train_and_external_parameter_aliases(tmp_path):
    config=selection_fixture(tmp_path)
    selected,selection=select_reference_records(tmp_path,config)
    assert len(selected)==8 and [r['task_type'] for r in selected]==list(TASKS)
    assert set(selection['excluded_overlap_ids'])=={'alias-of-train','alias-of-external'}
    assert select_reference_records(tmp_path,config)==(selected,selection)
    assert not selection['official_test_accessed']
    config['reference_probe']['groups']=9
    with pytest.raises(ValueError,match='between 1 and 8'):select_reference_records(tmp_path,config)


def test_reference_selection_refuses_bad_split_even_with_valid_file_hash(tmp_path):
    config=selection_fixture(tmp_path)
    save(tmp_path/'rl/statistics_full',{'rl.jsonl':[record('bad',split='test')],'validation.jsonl':[record('external',split='validation',parameter=99)]})
    with pytest.raises(ValueError,match='RL split only'):select_reference_records(tmp_path,config)


def samples():
    target=record('question')
    rows=[]
    for i,answer in enumerate(('1','2')):
        completion=r'\boxed{'+answer+'}'
        rows.append({'id':target['id'],'sample_index':i,'completion':completion,'truncated':False,
                     'generated_token_count':6,'answer_protocol':PROTOCOL,'signature':'frozen',
                     'effective_generation_verified':True,
                     'verification':verify_boxed_completion(completion,target).to_dict(),
                     'legacy_verification':verify_completion(completion,target).to_dict()})
    return target,rows


def test_partial_groups_do_not_inflate_effective_ratio_and_old_scores_remain_zero():
    target,rows=samples();before=deepcopy(rows)
    partial=audit_reference_rows(rows[:1],[target],2)
    assert partial['completed_groups']==0 and partial['effective_group_rate'] is None
    result=audit_reference_rows(rows,[target],2,expected_signature='frozen')
    assert result['completed_groups']==1 and result['effective_group_rate']==1.
    assert result['mean_reward']==.5 and result['legacy_strict_correct']==0 and result['pass_at_8'] is None
    assert sum(result['groups'][0]['advantages'])==pytest.approx(0.)
    assert rows==before


@pytest.mark.parametrize('change',['duplicate','reward','signature','legacy','generation'])
def test_reference_resume_refuses_corrupt_or_incompatible_answers(change):
    target,rows=samples();kwargs={}
    if change=='duplicate':rows.append(deepcopy(rows[0]))
    elif change=='reward':rows[0]['verification']['reward']=0.
    elif change=='signature':kwargs['expected_signature']='wrong'
    elif change=='legacy':rows[0]['legacy_verification']['strict_correct']=True
    else:rows[0]['effective_generation_verified']=False
    with pytest.raises(ValueError):audit_reference_rows(rows,[target],2,**kwargs)


def test_completed_reference_probe_is_noop_without_reading_configs_or_loading_gpu(monkeypatch,tmp_path):
    root=Path(__file__).resolve().parents[1];monkeypatch.syspath_prepend(str(root/'scripts'))
    spec=importlib.util.spec_from_file_location('reference_probe_entry_test',root/'scripts/41_probe_reference_baseline.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module,'ROOT',tmp_path)
    write_json(tmp_path/'reports/reference_round1/manual_probe_index.json',{'status':'completed','directory':str(tmp_path/'done')})
    monkeypatch.setattr('sys.argv',['41_probe_reference_baseline.py'])
    assert module.main()==0
