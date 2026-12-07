"""Run or resume the prepared 16x8 RL signal probe, with a durable local log.

Long GPU work: run this entry manually. It never starts SFT/RL optimization.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from _bootstrap import PROJECT_ROOT
from src.utils.artifacts import create_run_dir, write_json


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    python=PROJECT_ROOT/'.venv/Scripts/python.exe'
    command=[str(python),'scripts/12_probe_rl_signal.py',
             '--config','configs/integration_round1/signal_probe.yaml',
             '--adapter','outputs/runs/sft_local_epoch1_20261115T173458Z_7e5291a1/adapter',
             '--groups','16','--generations','8','--max-new-tokens','256','--max-seconds','1800']
    index=PROJECT_ROOT/'reports/opensource_round1/manual_probe_index.json'
    base_command=list(command)
    if index.is_file():
        prior=json.loads(index.read_text(encoding='utf-8'))
        if prior['base_command']!=base_command:
            raise ValueError('Prepared probe command changed; preserve the previous run before choosing a new version')
        run=Path(prior['run'])
        if not run.is_dir() or not run.resolve().is_relative_to(PROJECT_ROOT):
            raise ValueError('Saved manual probe directory is invalid')
        command+=['--resume',str(run)]
        status_file=run/'run_status.json'
        if not args.plan_only and status_file.exists() and json.loads(status_file.read_text(encoding='utf-8'))['status']=='completed':
            print('Probe already completed:',run)
            print('Summary:',run/'probe_summary.json')
            return 0
    if args.plan_only:
        print(json.dumps({'command':command,'maximum_generated_tokens':16*8*256,
                          'auto_resume':index.is_file(),'parameter_updates':False},ensure_ascii=False,indent=2))
        return 0
    session=create_run_dir(PROJECT_ROOT/'reports/opensource_round1/probe_sessions','session')
    write_json(session/'command.json',{'command':command,'cwd':str(PROJECT_ROOT)})
    environment=dict(os.environ,PYTHONIOENCODING='utf-8',PYTHONUNBUFFERED='1')
    print('Running 16 groups x 8 answers; max 32768 returned tokens. Re-run this command to resume.',flush=True)
    print('Console log:',session/'console.log',flush=True)
    process=subprocess.Popen(command,cwd=PROJECT_ROOT,env=environment,
                             stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                             text=True,encoding='utf-8',errors='replace')
    code=1
    try:
        with (session/'console.log').open('w',encoding='utf-8') as stream:
            for line in process.stdout:
                stream.write(line);stream.flush()
                if line.startswith('Run records:'):
                    run=Path(line.split('Run records:',1)[1].strip()).resolve()
                    if not run.is_relative_to(PROJECT_ROOT): raise ValueError('Unexpected child output path')
                    write_json(index,{'run':str(run),'base_command':base_command,'last_session':str(session)})
                    print(line.rstrip(),flush=True)
                elif line.startswith('{"group":'):
                    print(line.rstrip(),flush=True)
            code=process.wait()
    except KeyboardInterrupt:
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.terminate();process.wait(timeout=10)
        code=130
    finally:
        if process.poll() is None:
            process.terminate();process.wait(timeout=10)
        write_json(session/'exit.json',{'exit_code':code})
    if index.is_file():
        run=Path(json.loads(index.read_text(encoding='utf-8'))['run'])
        if (run/'run_status.json').is_file():
            status=json.loads((run/'run_status.json').read_text(encoding='utf-8'))
            print('Status:',status['status'],'Run:',run,flush=True)
            print('Summary:',run/'probe_summary.json',flush=True)
    if code:
        print('Probe did not finish. Preserve the log; re-run after resolving the reported cause.',flush=True)
    return code


if __name__=='__main__':
    raise SystemExit(main())
