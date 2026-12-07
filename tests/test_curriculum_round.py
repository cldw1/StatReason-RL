"""Exact task gold, release isolation, probe auditing and validation boundaries."""
from copy import deepcopy
from pathlib import Path

import pytest

from src.data.exact_curriculum import SOURCE, generate_exact_curriculum
from src.data.quality import audit_statistics
from src.data.schema import canonical_json
from src.data.storage import load_scalar_release, save_dataset
from src.evaluation.probe_analysis import audit_probe_groups
from src.rewards.diagnostics import diagnose_completion
from src.rewards.numeric import verify_completion
from src.training.group_rewards import relative_advantages


def test_exact_curriculum_gold_is_independently_verified_and_reproducible():
    a,audit=generate_exact_curriculum()
    b,_=generate_exact_curriculum()
    assert a==b and len(a)==140
    assert audit['gold_audit']['independent_recompute_failures']==0
    assert audit['statistics']['by_split']=={'rl':112,'validation':28}
    assert audit['selection_uses_model_rewards'] is False and audit['template_ood_claimed'] is False
    assert all(verify_completion(r['solution'],r).strict_correct for r in a)
    assert all(r['relative_tolerance']==1e-8 for r in a)
    for split in ('rl','validation'):
        subset=[r for r in a if r['split']==split]
        assert len({(r['task_type'],canonical_json(r['parameters'])) for r in subset})==len(subset)
    left={(r['task_type'],canonical_json(r['parameters'])) for r in a if r['split']=='rl'}
    right={(r['task_type'],canonical_json(r['parameters'])) for r in a if r['split']=='validation'}
    assert not left&right


def test_independent_formula_audit_detects_a_tampered_gold():
    rows,_=generate_exact_curriculum(rl_per_task=2,validation_per_task=1)
    rows[0]['answer']='0.9999999'
    with pytest.raises(ValueError,match='复算'):
        audit_statistics(rows)


def test_scalar_loader_verifies_both_splits_source_and_never_reads_test(tmp_path):
    rows,_=generate_exact_curriculum(rl_per_task=2,validation_per_task=1)
    target=tmp_path/'release'
    save_dataset(target,rows,{})
    rl,_=load_scalar_release(target,SOURCE,'rl')
    val,_=load_scalar_release(target,SOURCE,'validation')
    assert len(rl)==14 and len(val)==7
    assert not {r['id'] for r in rl}&{r['id'] for r in val}
    with pytest.raises(ValueError,match='source/split'):
        load_scalar_release(target,'wrong-source','rl')
    with pytest.raises(ValueError,match='Only RL/validation'):
        load_scalar_release(target,SOURCE,'test')
    (target/'validation.jsonl').write_text('',encoding='utf-8')
    with pytest.raises(ValueError,match='hash mismatch'):
        load_scalar_release(target,SOURCE,'rl')


def probe_fixture():
    record=dict(id='r',split='rl',question='What is one quarter?',answer='0.25',
                task_type='conditional_probability',absolute_tolerance=0,relative_tolerance=0,allow_percentage=True)
    completions=[]
    for i in range(8):
        text='FINAL_ANSWER: '+('0.25' if i<4 else '0.5')
        diagnostic=diagnose_completion(text,record,truncated=False)
        completions.append(dict(completion=text,diagnostics=diagnostic,verification=diagnostic['strict'],
                                truncated=False,completion_token_ids=[1,2],generated_token_count=2,
                                effective_generation_verified=True,effective_generation_parameters={'top_p':1.,'top_k':0}))
    rewards=[1.]*4+[0.]*4
    group=dict(id='r',question=record['question'],answer='0.25',task_type=record['task_type'],
               rewards=rewards,completions=completions,**relative_advantages(rewards))
    return [group],{'r':record},{'ids':['r']}


def test_probe_regrade_and_virtual_g4_distinguish_real_and_subsampled_groups():
    groups,records,identity=probe_fixture()
    result=audit_probe_groups(groups,records,identity,expected_generations=8)
    assert result['summary']['raw_effective_group_rate']==1.
    assert result['virtual_g4_mixed_rate']==pytest.approx(1-2/70)
    assert result['error_categories']=={'strict_correct':4,'parsed_wrong_numeric':4}


@pytest.mark.parametrize('corruption',['reward','question','protocol','gold'])
def test_probe_audit_rejects_corrupted_evidence(corruption):
    groups,records,identity=probe_fixture()
    if corruption=='reward': groups[0]['rewards'][0]=0.
    elif corruption=='question': groups[0]['question']='wrong prompt'
    elif corruption=='protocol': groups[0]['completions'][0]['effective_generation_parameters']['top_p']=.95
    else: records['r']['answer']='0.5'
    with pytest.raises(ValueError):
        audit_probe_groups(groups,records,identity,expected_generations=8)


def test_multisource_panel_keeps_all_validation_and_no_rl_ids():
    from src.evaluation.panel import select_development_panel
    from src.utils.config import load_config
    root=Path(__file__).resolve().parents[1]
    config_path=root/'configs/curriculum_round1/evaluation.yaml'
    if not config_path.exists(): pytest.skip('Run the data preparation command first')
    config=load_config(config_path)
    panel,identity=select_development_panel(root/config['paths']['dataset_release'],config['evaluation'],42)
    assert len(panel)==68
    assert sum(r['source']==SOURCE for r in panel)==28
    assert all(r['split']=='validation' for r in panel)
    bad=deepcopy(config['evaluation']);bad['max_examples']=67
    with pytest.raises(ValueError,match='silently truncate'):
        select_development_panel(root/config['paths']['dataset_release'],bad,42)
    smoke=deepcopy(config['evaluation'])
    smoke.update(statistics_per_task=0,gsm8k_count=1,max_examples=2)
    smoke['additional_validation_releases'][0]['max_examples']=1
    small,_=select_development_panel(root/config['paths']['dataset_release'],smoke,42)
    assert len(small)==2 and sum(r['source']==SOURCE for r in small)==1


def test_paired_pilot_comparison_matches_ids_and_keeps_question_units():
    from src.evaluation.pilot_report import paired_difference
    left=[dict(id=str(i),question=str(i),answer='1',verification={'strict_correct':False}) for i in range(3)]
    right=deepcopy(left);right[0]['verification']['strict_correct']=True
    result=paired_difference(left,right,draws=100,seed=5)
    assert result['questions']==3 and result['difference']==pytest.approx(1/3)
    assert result['paired_bootstrap_95'][0]>=0 and result['paired_bootstrap_95'][1]<=1
    right[0]['answer']='2'
    with pytest.raises(ValueError,match='gold changed'):
        paired_difference(left,right)


def test_pilot_stage_requires_real_updates_and_reports_partial_step_count(monkeypatch,tmp_path):
    import importlib.util
    from src.utils.artifacts import write_json
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'scripts'))
    spec=importlib.util.spec_from_file_location('pilot_runner_under_test',root/'scripts/35_run_curriculum_pilot.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    run=tmp_path/'run'
    write_json(run/'run_status.json',dict(status='sampling_budget_stopped',optimizer_steps=6))
    write_json(run/'adapter/adapter_metadata.json',dict(training_steps=6))
    write_json(run/'parameter_updates.json',dict(changed_tensor_count=224))
    write_json(run/'reload_verification.json',dict(adapter_weights_exact_match=True,probe_logits_exact_match=True))
    result=module.stage_evidence({'kind':'train'},{'run':str(run)})
    assert result['actual_steps']==6 and result['training_status']=='sampling_budget_stopped'
    write_json(run/'parameter_updates.json',dict(changed_tensor_count=0))
    with pytest.raises(RuntimeError,match='update or reload'):
        module.stage_evidence({'kind':'train'},{'run':str(run)})
