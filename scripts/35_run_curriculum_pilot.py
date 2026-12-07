"""Manual long GPU entry: SFT baseline, independent E0/E4 training, auto-evaluation.

Re-running resumes recorded stages. No test data, downloads or paid APIs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from _bootstrap import PROJECT_ROOT as ROOT
from src.data.schema import canonical_json
from src.evaluation.pilot_report import render_pilot_report
from src.utils.artifacts import create_run_dir, file_sha256, write_json
from src.utils.config import load_config
from src.utils.environment import package_versions


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stage_evidence(stage,entry):
    run=Path(entry['run'])
    status=read(run/'run_status.json')
    if stage['kind']=='train':
        if status['status'] not in ('completed','budget_stopped','sampling_budget_stopped'): return None
        if status['optimizer_steps']<1 or not (run/'adapter/adapter_metadata.json').is_file():
            raise RuntimeError('Training stopped without an updated saved adapter; preserve the sampling logs')
        updates=read(run/'parameter_updates.json')
        reload=read(run/'reload_verification.json')
        if updates['changed_tensor_count']<1 or not reload['adapter_weights_exact_match'] or not reload['probe_logits_exact_match']:
            raise RuntimeError('Parameter update or reload validation failed')
        return {'actual_steps':status['optimizer_steps'],'training_status':status['status'],
                'adapter':str(run/'adapter'),'changed_lora_tensors':updates['changed_tensor_count']}
    if status['status']!='completed': return None
    if status['completed_prediction_count']!=68: raise RuntimeError('The 68-question evaluation did not complete')
    return {'completed_predictions':68}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only',action='store_true')
    parser.add_argument('--status',action='store_true')
    args=parser.parse_args()
    report=ROOT/'reports/curriculum_round1'
    index=report/'manual_pilot_index.json'
    if args.status:
        print(json.dumps(read(index) if index.exists() else {'status':'not_started'},ensure_ascii=False,indent=2));return 0
    if index.exists() and not args.plan_only:
        previous=read(index)
        if previous['status']=='completed':
            print('Pilot already completed. Report:',Path(previous['directory'])/'pilot_report.md')
            return 0
    stages=[{'name':'SFT_eval','kind':'eval','adapter':'outputs/runs/sft_local_epoch1_20261115T173458Z_7e5291a1/adapter'}]
    for arm in ('E0','E4'):
        stages+=[{'name':arm+'_train','kind':'train','config':f'configs/curriculum_round1/{arm}_pilot.yaml'},
                 {'name':arm+'_eval','kind':'eval','adapter_from':arm+'_train'}]
    preparation=read(ROOT/read(report/'latest_preparation.json')['directory']/'pilot_plan.json')
    identity={'preparation':preparation,'stages':stages,'versions':package_versions(),
              'configs':{key:load_config(ROOT/'configs/curriculum_round1'/key) for key in
                         ('E0_pilot.yaml','E4_pilot.yaml','evaluation.yaml')},
              'source_sha256':{str(p.relative_to(ROOT)):file_sha256(p) for p in
                               list(sorted((ROOT/'src').rglob('*.py')))+[Path(__file__),ROOT/'scripts/34_evaluate_adapter.py']}}
    signature=hashlib.sha256(canonical_json(identity).encode()).hexdigest()
    if args.plan_only:
        print(json.dumps({'stages':stages,'plan_signature':signature,'planned_steps_per_arm':20,
                          'validation_questions_per_checkpoint':68,'auto_evaluation':True,
                          'automatic_resume':True,'formal_test_accessed':False,
                          'ready':read(report/'readiness.json') if (report/'readiness.json').exists() else False},ensure_ascii=False,indent=2));return 0
    readiness=read(report/'readiness.json')
    if not readiness['ready_for_manual_pilot']: raise RuntimeError('Pilot readiness checks have not passed')
    if any(file_sha256(ROOT/name)!=value for name,value in readiness['source_sha256'].items()):
        raise ValueError('Pilot implementation changed after readiness verification')
    if index.exists():
        state=read(index)
        if state['status']=='completed':
            print('Pilot already completed. Report:',Path(state['directory'])/'pilot_report.md');return 0
        if state['signature']!=signature: raise ValueError('Pipeline code/config/data identity changed; preserve this version')
        session=Path(state['directory'])
    else:
        session=create_run_dir(ROOT/'outputs/batches','exact_curriculum_pilot')
        state={'status':'started','signature':signature,'directory':str(session),'stages':{}}
        write_json(session/'identity.json',identity)
        write_json(index,state)
    try:
        for stage in stages:
            name=stage['name'];entry=state['stages'].setdefault(name,{})
            if entry.get('run') and stage_evidence(stage,entry):
                entry.update(status='completed',**stage_evidence(stage,entry));write_json(index,state);continue
            command=[sys.executable,str(ROOT/('scripts/07_train_grpo.py' if stage['kind']=='train' else 'scripts/34_evaluate_adapter.py'))]
            if stage['kind']=='train': command+=['--config',stage['config']]
            else:
                adapter=stage.get('adapter') or state['stages'][stage['adapter_from']]['adapter']
                command+=['--config','configs/curriculum_round1/evaluation.yaml','--mode','non-thinking','--adapter',adapter]
            if entry.get('run'): command+=['--resume',entry['run']]
            entry.update(status='running',command=command);write_json(index,state)
            print(f"Stage {name}; full log: {session/(name+'.log')}",flush=True)
            process=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1'),
                                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            code=1
            try:
                with (session/(name+'.log')).open('a',encoding='utf-8') as stream:
                    stream.write('\nSESSION COMMAND '+canonical_json(command)+'\n')
                    for line in process.stdout:
                        stream.write(line);stream.flush()
                        child=None
                        if line.startswith('Run records:'): child=line.split('Run records:',1)[1].strip()
                        elif line.startswith('{"run":'): child=json.loads(line).get('run')
                        if child:
                            child=Path(child).resolve()
                            if not child.is_relative_to(ROOT): raise ValueError('Unexpected child run path')
                            if entry.get('run') and entry['run']!=str(child): raise ValueError('Stage run identity changed')
                            entry['run']=str(child);write_json(index,state)
                            print(name,'->',child,flush=True)
                        elif '"step":' in line and ('optimizer_step' in line or 'trainer_log' in line):
                            print(name,line.rstrip(),flush=True)
                        elif line.startswith('{"mode":') and '"saved":' in line:
                            print(name,line.rstrip(),flush=True)
                    code=process.wait()
            except KeyboardInterrupt:
                try: process.wait(timeout=10)
                except subprocess.TimeoutExpired: process.terminate();process.wait(timeout=10)
                raise
            finally:
                if process.poll() is None: process.terminate();process.wait(timeout=10)
            entry['exit_code']=code
            if code!=0 or not entry.get('run'): raise RuntimeError(f'{name} failed; inspect the stage log')
            evidence=stage_evidence(stage,entry)
            if not evidence: raise RuntimeError(f'{name} did not reach a valid completed state')
            entry.update(status='completed',**evidence);write_json(index,state)
        render_pilot_report(ROOT,state['stages'],session)
        state['status']='completed';write_json(index,state)
        print('Status: completed. Report:',session/'pilot_report.md',flush=True)
        return 0
    except (Exception,KeyboardInterrupt) as error:
        state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'blocked',error=str(error))
        write_json(index,state)
        print('Stopped:',type(error).__name__,str(error),'Re-run the same command after resolving the cause.',flush=True)
        return 130 if isinstance(error,KeyboardInterrupt) else 1


if __name__=='__main__':
    raise SystemExit(main())
