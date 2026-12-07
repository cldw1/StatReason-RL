"""Capability checks, result provenance, stage completion and monitor isolation."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from src.evaluation.math_sft_report import assess_gate,summarize_math_rows,MODEL,REVISION
from src.rewards.numeric import verify_completion
from src.utils.artifacts import write_json

ROOT=Path(__file__).resolve().parents[1]


def load_runner(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('math_sft_runner_test',ROOT/'scripts/38_run_math_sft.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


def metrics(strict,numeric,fmt=.9,trunc=.05):
    return {'format_valid_rate':fmt,'truncation_rate':trunc,
            'by_source':{'statreason_synthetic':{'strict_correct':strict,'numeric_correct':numeric}}}


def test_gate_rejects_format_only_success_or_numeric_regression():
    rules=json.loads((ROOT/'configs/math_sft_round1/gate.json').read_text(encoding='utf-8'))
    base=metrics(0,6)
    assert not assess_gate(base,metrics(0,6,fmt=1.),rules)['passed']
    assert not assess_gate(base,metrics(5,5),rules)['passed']
    assert not assess_gate(base,metrics(6,6,trunc=.3),rules)['passed']
    passed=assess_gate(base,metrics(6,6),rules)
    assert passed['passed'] and passed['decision']=='ready_for_RL_signal_and_memory_checks'
    assert not passed['RL_training_started'] and not passed['formal_RL_model_replaced']


def fake_rows():
    rows=[]
    for source,count in [('statreason_synthetic',28),('openai/gsm8k',12),('statreason/exact-curriculum-v1',28)]:
        for i in range(count):
            record={'id':source+str(i),'source':source,'answer':'1','absolute_tolerance':0,'relative_tolerance':0,'allow_percentage':False}
            text=r'\boxed{1}'
            rows.append({**record,'model_name':MODEL,'model_revision':REVISION,'completion':text,'truncated':False,
                         'enable_thinking':False,'effective_generation_verified':True,
                         'effective_generation_parameters':{'do_sample':False,'max_new_tokens':1024,'top_p':1.,'top_k':0},
                         'generated_token_count':5,'verification':verify_completion(text,record).to_dict()})
    return rows


def test_boxed_diagnostic_does_not_rewrite_raw_strict_scores():
    rows=fake_rows();before=deepcopy(rows)
    summary=summarize_math_rows(rows)
    assert summary['strict_correct']==0 and summary['numeric_correct']==68
    assert rows==before
    rows[0]['verification']['strict_correct']=True
    with pytest.raises(ValueError,match='does not reproduce'):
        summarize_math_rows(rows)


@pytest.mark.parametrize('field,value',[('model_revision','wrong'),('model_name','Qwen/Qwen3-0.6B')])
def test_candidate_report_rejects_mixed_models(field,value):
    rows=fake_rows();rows[0][field]=value
    with pytest.raises(ValueError,match='Wrong candidate'):
        summarize_math_rows(rows)


def test_sft_stage_uses_actual_sft_reload_key_and_selected_checkpoint(monkeypatch,tmp_path):
    runner=load_runner(monkeypatch);run=tmp_path/'run'
    write_json(run/'run_status.json',{'status':'budget_stopped','optimizer_steps':43})
    write_json(run/'parameter_updates.json',{'changed_tensor_count':224})
    write_json(run/'reload_verification.json',{'adapter_parameters_exact_match':True,'probe_logits_exact_match':True})
    write_json(run/'adapter/adapter_metadata.json',{'training_steps':40})
    result=runner.stage_evidence('train',run)
    assert result['actual_steps']==43 and result['selected_checkpoint_step']==40
    write_json(run/'reload_verification.json',{'adapter_parameters_exact_match':False,'probe_logits_exact_match':True})
    with pytest.raises(RuntimeError,match='reload'):
        runner.stage_evidence('train',run)


def test_math_preparation_train_monitor_external_ids_are_disjoint():
    p=ROOT/'reports/math_sft_round1/preparation.json'
    if not p.exists():pytest.skip('Run math data preparation first')
    prep=json.loads(p.read_text(encoding='utf-8'))
    train=set(prep['sft']['sft']['selected_ids']);monitor=set(prep['sft']['validation']['selected_ids'])
    external=set(prep['external_panel']['selected_ids'])
    assert len(train)==1120 and len(monitor)==64 and len(external)==68
    assert not train&monitor and not train&external and not monitor&external
    assert prep['all_selected_prompt_labels_masked']


def test_completed_old_pilot_is_noop_after_source_changes(monkeypatch,tmp_path):
    monkeypatch.syspath_prepend(str(ROOT/'scripts'))
    spec=importlib.util.spec_from_file_location('old_pilot_noop_test',ROOT/'scripts/35_run_curriculum_pilot.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    monkeypatch.setattr(module,'ROOT',tmp_path)
    write_json(tmp_path/'reports/curriculum_round1/manual_pilot_index.json',{'status':'completed','directory':str(tmp_path/'finished')})
    monkeypatch.setattr('sys.argv',['35_run_curriculum_pilot.py'])
    assert module.main()==0


def test_math_report_renders_actual_steps_and_rejects_changed_prompt(monkeypatch,tmp_path):
    import src.evaluation.math_sft_report as report

    def write_jsonl(path,records):
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_text(''.join(json.dumps(row)+'\n' for row in records),encoding='utf-8')

    rows=fake_rows()
    for row in rows:
        row.update(question=row['id'],prompt_text='fixed prompt '+row['id'],generation_batch_size=2)
    before=tmp_path/'before';after=tmp_path/'after';train=tmp_path/'train'
    write_jsonl(before/'evaluation_predictions.jsonl',rows)
    write_jsonl(after/'evaluation_predictions.jsonl',rows)
    write_json(train/'run_status.json',{'optimizer_steps':43})
    write_json(train/'adapter/adapter_metadata.json',{'training_steps':40})
    validated=[]
    monkeypatch.setattr(report,'validate_adapter',lambda *args:validated.append(args))
    state={'stages':{'base_eval':{'run':str(before)},'sft_eval':{'run':str(after)},'sft_train':{'run':str(train)}}}
    output=tmp_path/'report';output.mkdir()
    result=report.render_math_sft_report(ROOT,state,output)
    assert validated==[(train/'adapter',MODEL,REVISION)]
    assert result['actual_optimizer_steps']==43 and result['selected_checkpoint_step']==40
    assert result['after']['numeric_correct']==68 and result['after']['strict_correct']==0
    assert result['gate']['decision']=='do_not_start_RL'
    assert (output/'sft_report.md').is_file() and (output/'capability_gate.json').is_file()
    rows[0]['prompt_text']='changed prompt'
    write_jsonl(after/'evaluation_predictions.jsonl',rows)
    with pytest.raises(ValueError,match='prompt'):
        report.render_math_sft_report(ROOT,state,output)


def test_completed_math_pipeline_does_not_restart_gpu_stages(monkeypatch,tmp_path):
    runner=load_runner(monkeypatch)
    monkeypatch.setattr(runner,'ROOT',tmp_path)
    write_json(tmp_path/'reports/math_sft_round1/manual_sft_index.json',{'status':'completed','directory':str(tmp_path/'finished')})
    monkeypatch.setattr('sys.argv',['38_run_math_sft.py'])
    assert runner.main()==0
