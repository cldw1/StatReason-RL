"""Manual long entry: cached Math baseline -> fresh SFT -> paired evaluation/gate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from _bootstrap import PROJECT_ROOT as ROOT
from src.data.schema import canonical_json
from src.evaluation.math_sft_report import render_math_sft_report
from src.utils.artifacts import create_run_dir, file_sha256, write_json
from src.utils.config import load_config
from src.utils.environment import package_versions


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def stage_evidence(kind,run):
    run=Path(run);status=read(run/'run_status.json')
    if kind=='train':
        if status['status'] not in ('completed','budget_stopped'): return None
        updates=read(run/'parameter_updates.json');reload=read(run/'reload_verification.json')
        if status['optimizer_steps']<1 or updates['changed_tensor_count']<1 or not reload['adapter_parameters_exact_match'] or not reload['probe_logits_exact_match']:
            raise RuntimeError('SFT update/reload evidence failed')
        metadata=read(run/'adapter/adapter_metadata.json')
        return {'actual_steps':status['optimizer_steps'],'selected_checkpoint_step':metadata['training_steps'],
                'training_status':status['status'],'adapter':str(run/'adapter')}
    if status['status']!='completed':return None
    if status['completed_prediction_count']!=68:raise RuntimeError('External evaluation must contain 68 answers')
    return {'completed_predictions':68}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only',action='store_true');parser.add_argument('--status',action='store_true')
    parser.add_argument('--check-only',action='store_true',help='Validate frozen inputs without starting GPU stages')
    args=parser.parse_args();report=ROOT/'reports/math_sft_round1';index=report/'manual_sft_index.json'
    if args.status:
        print(json.dumps(read(index) if index.exists() else {'status':'not_started'},ensure_ascii=False,indent=2));return 0
    if index.exists() and not args.plan_only and read(index)['status']=='completed':
        print('Already completed:',Path(read(index)['directory'])/'sft_report.md');return 0
    stages=[('base_eval','eval'),('sft_train','train'),('sft_eval','eval')]
    identity={'preparation':read(report/'preparation.json'),'gate':read(ROOT/'configs/math_sft_round1/gate.json'),
              'configs':{name:load_config(ROOT/'configs/math_sft_round1'/name) for name in ('pilot.yaml','evaluation.yaml')},
              'versions':package_versions(),'source_sha256':{str(p.relative_to(ROOT)):file_sha256(p) for p in
                list(sorted((ROOT/'src').rglob('*.py')))+[Path(__file__),ROOT/'scripts/04_evaluate_base.py',ROOT/'scripts/05_train_sft.py',ROOT/'scripts/34_evaluate_adapter.py']}}
    signature=hashlib.sha256(canonical_json(identity).encode()).hexdigest()
    if args.plan_only:
        print(json.dumps({'stages':stages,'planned_sft_steps':120,'external_questions_per_checkpoint':68,
                          'decode':'same greedy protocol; max 1024 tokens','reference_model_started':False,
                          'RL_started':False,'source_signature':signature,
                          'ready':read(report/'readiness.json')['ready'] if (report/'readiness.json').exists() else False},ensure_ascii=False,indent=2));return 0
    readiness=read(report/'readiness.json')
    if not readiness['ready'] or any(file_sha256(ROOT/name)!=value for name,value in readiness['source_sha256'].items()):
        raise ValueError('Math SFT readiness checks are missing or implementation changed')
    if any(file_sha256(ROOT/name)!=value for name,value in readiness['input_sha256'].items()):
        raise ValueError('Frozen Math SFT data, model or configuration changed')
    if args.check_only:
        print('Math SFT readiness, source, data, model and configuration checks passed; no GPU stages started.')
        return 0
    if index.exists():
        state=read(index)
        if state['signature']!=signature:raise ValueError('SFT pipeline code/config/data changed; preserve this version')
        session=Path(state['directory'])
    else:
        session=create_run_dir(ROOT/'outputs/batches','math15b_sft_gate')
        state={'status':'started','signature':signature,'directory':str(session),'stages':{}}
        write_json(session/'identity.json',identity);write_json(index,state)
    try:
        for name,kind in stages:
            entry=state['stages'].setdefault(name,{})
            existing=stage_evidence(kind,entry['run']) if entry.get('run') else None
            if existing:
                entry.update(status='completed',**existing);write_json(index,state);continue
            script='scripts/04_evaluate_base.py' if name=='base_eval' else 'scripts/05_train_sft.py' if kind=='train' else 'scripts/34_evaluate_adapter.py'
            command=[sys.executable,str(ROOT/script),'--config',f"configs/math_sft_round1/{'pilot' if kind=='train' else 'evaluation'}.yaml"]
            if name=='sft_eval':command+=['--adapter',state['stages']['sft_train']['adapter']]
            if kind!='train':command+=['--mode','non-thinking']
            if entry.get('run'):command+=['--resume',entry['run']]
            entry.update(status='running',command=command);write_json(index,state)
            print('Stage',name,'Log:',session/(name+'.log'),flush=True)
            process=subprocess.Popen(command,cwd=ROOT,env=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1'),
                       stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            try:
                with (session/(name+'.log')).open('a',encoding='utf-8') as stream:
                    stream.write('\nCOMMAND '+canonical_json(command)+'\n')
                    for line in process.stdout:
                        stream.write(line);stream.flush();child=None
                        if line.startswith('Run records:'):child=line.split('Run records:',1)[1].strip()
                        elif line.startswith('{"run":'):child=json.loads(line).get('run')
                        if child:
                            child=Path(child).resolve()
                            if not child.is_relative_to(ROOT):raise ValueError('Unexpected output directory')
                            if entry.get('run') and entry['run']!=str(child):raise ValueError('Stage run identity changed')
                            entry['run']=str(child);write_json(index,state);print(name,'->',child,flush=True)
                        elif line.startswith('{"mode":') or ('trainer_log' in line and '"step":' in line):
                            print(name,line.rstrip(),flush=True)
                    code=process.wait()
            except KeyboardInterrupt:
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=10)
                raise
            finally:
                if process.poll() is None:process.terminate();process.wait(timeout=10)
            entry['exit_code']=code
            if code or not entry.get('run'):raise RuntimeError(name+' failed; inspect its log')
            evidence=stage_evidence(kind,entry['run'])
            if not evidence:raise RuntimeError(name+' is incomplete')
            if kind=='train' and read(Path(entry['run'])/'data_selection.json')!=identity['preparation']['sft']:
                raise ValueError('Actual SFT/monitor selection differs from the frozen preparation')
            entry.update(status='completed',**evidence);write_json(index,state)
        result=render_math_sft_report(ROOT,state,session)
        state.update(status='completed',capability_gate=result['gate']['decision']);write_json(index,state)
        print('Status: completed. Gate:',state['capability_gate'],'Report:',session/'sft_report.md',flush=True)
        return 0
    except (Exception,KeyboardInterrupt) as error:
        state.update(status='interrupted' if isinstance(error,KeyboardInterrupt) else 'blocked',error=str(error));write_json(index,state)
        print('Stopped:',str(error),'Re-run the same command after resolving the cause.',flush=True)
        return 130 if isinstance(error,KeyboardInterrupt) else 1


if __name__=='__main__':
    raise SystemExit(main())
