"""Resumable training-only probe with copied Datawhale prompts/boxed parsing."""
import argparse
from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import shutil
import time

from _bootstrap import PROJECT_ROOT as ROOT
from src.data.schema import canonical_json
from src.evaluation.reference_probe import select_reference_records,audit_reference_rows
from src.evaluation.storage import append_prediction,read_predictions
from src.models.inference import load_qwen,generate_completions,example_seed
from src.models.lora import validate_adapter
from src.models.snapshot import resolve_snapshot
from src.rewards.numeric import verify_completion
from src.rewards.reference_math import PROTOCOL,verify_boxed_completion
from src.third_party.datawhale_dapo import QUESTION_SUFFIX,build_prompt_tokens
from src.utils.artifacts import create_run_dir,write_json,file_sha256,utc_now
from src.utils.config import load_config
from src.utils.environment import package_versions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke',action='store_true',help='2 groups x2 samples, bounded GPU check')
    parser.add_argument('--plan-only',action='store_true');parser.add_argument('--status',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args();report=ROOT/'reports/reference_round1';index=report/'manual_probe_index.json'
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    if args.status:
        print(json.dumps(read(index) if index.exists() else {'status':'not_started'},ensure_ascii=False,indent=2));return 0
    if not args.smoke and not args.plan_only and index.exists() and read(index)['status']=='completed':
        print('Already completed:',read(index)['directory']);return 0
    config=load_config(ROOT/'configs/reference_round1/probe.yaml')
    if args.smoke:
        config=deepcopy(config);config['reference_probe'].update(groups=2,generations=2,max_seconds=60.)
        config['evaluation'].update(max_new_tokens=512,max_time_per_completion_seconds=12.)
    records,selection=select_reference_records(ROOT,config)
    settings=config['reference_probe'];generations=settings['generations']
    adapter=ROOT/config['initialization']['sft_adapter']
    aid=validate_adapter(adapter,config['model']['name_or_path'],config['model']['revision'])
    if aid['adapter_safetensors_sha256']!=config['initialization']['sft_adapter_sha256']:
        raise ValueError('Reference candidate SFT initialization changed')
    sources={str(p.relative_to(ROOT)):file_sha256(p) for p in sorted((ROOT/'src').rglob('*.py'))}
    sources['scripts/41_probe_reference_baseline.py']=file_sha256(Path(__file__))
    identity={'config':config,'selection':selection,'adapter':aid,'sources':sources,'versions':package_versions(),
              'answer_protocol':PROTOCOL,'scope':'new_reference_protocol_not_regrading_old_scores'}
    signature=hashlib.sha256(canonical_json(identity).encode()).hexdigest()
    readiness=report/'readiness.json'
    if args.plan_only:
        print(json.dumps({'groups':len(records),'generations':generations,'planned_answers':len(records)*generations,
                          'max_new_tokens':config['evaluation']['max_new_tokens'],'selected_ids':selection['selected_ids'],
                          'answer_protocol':PROTOCOL,'copy_source':'Datawhale commit 75fbe27f94593501bff5dbd4dd99998fc8e4d3b1',
                          'RL_training_started':False,'ready':read(readiness)['ready'] if readiness.exists() else False},ensure_ascii=False,indent=2));return 0
    if not args.smoke:
        ready=read(readiness)
        if not ready['ready']:raise ValueError('Reference probe not ready')
        for group in ('source_sha256','input_sha256'):
            if any(file_sha256(ROOT/name)!=value for name,value in ready[group].items()):
                raise ValueError('Reference probe frozen code/data/model/config changed')
    if args.check_only:
        print('Reference probe checks passed. No GPU or RL started.');return 0
    if index.exists() and not args.smoke:
        run=Path(read(index)['directory'])
        if read(run/'identity.json')['signature']!=signature:raise ValueError('Resume identity changed')
    else:
        run=create_run_dir(ROOT/'outputs/runs','reference_boxed_smoke' if args.smoke else 'reference_boxed_signal')
        write_json(run/'identity.json',{'signature':signature,**identity});write_json(run/'selection.json',selection)
        for name in sources:
            target=run/'code_snapshot'/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(ROOT/name,target)
    rows=read_predictions(run/'completions.jsonl',repair_partial_last_line=True)
    audit=lambda: audit_reference_rows(rows,records,generations,expected_signature=signature,expected_generation=config['evaluation'])
    audit();completed={(r['id'],r['sample_index']) for r in rows}
    pointer={'status':'started','directory':str(run),'signature':signature}
    pointer_path=report/('latest_smoke.json' if args.smoke else 'manual_probe_index.json');write_json(pointer_path,pointer)
    status={'status':'started','scope':'training_RL_questions_only','model_training_performed':False,
            'RL_training_started':False,'official_test_accessed':False,'started_at_utc':utc_now(),'answer_protocol':PROTOCOL}
    write_json(run/'run_status.json',status);print('Run records:',run,flush=True)
    started=time.perf_counter();model=None;peak=0;exit_code=0
    try:
        import torch
        from peft import PeftModel
        model,tokenizer,resources=load_qwen(resolve_snapshot(config['model']),config['model'])
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,local_files_only=True).eval()
        write_json(run/'model_load.json',resources);peak=resources['load_peak_allocated_bytes']
        for record in records:
            expected=build_prompt_tokens(tokenizer,record['question'],max_prompt_tokens=config['evaluation']['max_prompt_tokens'])
            prompt=tokenizer.decode(expected,skip_special_tokens=False)
            messages=[{'role':'user','content':record['question'].strip()+QUESTION_SUFFIX}]
            for sample in range(generations):
                if (record['id'],sample) in completed:continue
                if time.perf_counter()-started>=settings['max_seconds']:
                    raise TimeoutError('Smoke budget reached; saved answers retained, --smoke starts a new run' if args.smoke else
                                       'Probe time budget reached; re-run the same command to resume saved answers')
                generated=generate_completions(model,tokenizer,[record],config['evaluation'],enable_thinking=False,
                                              seed=example_seed(config['reproducibility']['seed'],record['id'],sample),
                                              messages_override=[messages])[0]
                if generated['prompt_text']!=prompt:raise RuntimeError('Actual prompt differs from copied Datawhale builder')
                row={**record,**generated,'sample_index':sample,'answer_protocol':PROTOCOL,'signature':signature,
                     'verification':verify_boxed_completion(generated['completion'],record,truncated=generated['truncated']).to_dict(),
                     'legacy_verification':verify_completion(generated['completion'],record,truncated=generated['truncated']).to_dict()}
                append_prediction(run/'completions.jsonl',row);rows.append(row);completed.add((record['id'],sample))
                peak=max(peak,generated['peak_allocated_bytes'])
                print(json.dumps({'id':record['id'],'sample':sample,'reward':row['verification']['reward'],
                                  'format':row['verification']['format_valid'],'truncated':row['truncated'],
                                  'tokens':row['generated_token_count']},ensure_ascii=False),flush=True)
        status['status']='completed'
    except (Exception,KeyboardInterrupt) as error:
        status.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'budget_stopped' if isinstance(error,TimeoutError) else 'failed',error=str(error))
        exit_code=130 if isinstance(error,KeyboardInterrupt) else 2 if isinstance(error,TimeoutError) else 1
        print('Stopped:',str(error),flush=True)
    finally:
        try:write_json(run/'summary.json',audit())
        except Exception as error:
            status.update(status='failed',error='Result audit failed: '+str(error));exit_code=1
        status.update(completed_answers=len(rows),session_wall_seconds=time.perf_counter()-started,peak_allocated_bytes=peak,
                      finished_at_utc=utc_now(),paid_service_started=False)
        append_prediction(run/'sessions.jsonl',{**status,'timing_scope':'this invocation only; hard-killed invocations may lack a final record'})
        write_json(run/'run_status.json',status);pointer['status']=status['status'];write_json(pointer_path,pointer)
        del model;gc.collect()
        if 'torch' in locals():torch.cuda.empty_cache()
        print(json.dumps({'status':status['status'],'completed_answers':len(rows),'run':str(run)},ensure_ascii=False),flush=True)
    return exit_code


if __name__=='__main__':raise SystemExit(main())
