"""Freeze upstream provenance and real evidence; never launch a long GPU job."""
import ast
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

from _bootstrap import PROJECT_ROOT as ROOT
from src.data.quality import audit_statistics
from src.data.storage import read_jsonl
from src.evaluation.reference_probe import select_reference_records,audit_reference_rows
from src.models.inference import extract_completion
from src.rewards.numeric import verify_completion
from src.rewards.reference_math import verify_boxed_completion,PROTOCOL
from src.third_party.datawhale_dapo import build_prompt_tokens
from src.utils.artifacts import write_json,file_sha256,utc_now
from src.utils.config import load_config


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def definition(path,name):
    module=ast.parse(path.read_text(encoding='utf-8'))
    for node in module.body:
        if isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and node.name==name:return ast.dump(node,include_attributes=False)
        if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in node.targets):
            return ast.dump(node.value,include_attributes=False)
    raise ValueError('Missing copied definition: '+name)


def main():
    from transformers import AutoTokenizer
    report=ROOT/'reports/reference_round1';config=load_config(ROOT/'configs/reference_round1/probe.yaml')
    if (report/'manual_probe_index.json').exists():raise ValueError('Formal probe already has an index; preserve its frozen version')
    vendor=ROOT/'src/third_party/datawhale_dapo.py';upstream=report/'upstream'
    mapping={'build_prompt_tokens':'upstream_rollout.py','QUESTION_SUFFIX':'upstream_rollout.py',
             'extract_last_boxed':'upstream_reward.py','soft_overlong_penalty':'upstream_reward.py'}
    copied={}
    for name,filename in mapping.items():
        expected=definition(upstream/filename,name);actual=definition(vendor,name)
        if actual!=expected:raise ValueError('Copied upstream code changed: '+name)
        copied[name]=hashlib.sha256(actual.encode()).hexdigest()
    normalize=lambda p:p.read_text(encoding='utf-8').replace('\r\n','\n').rstrip()+'\n'
    license_path=ROOT/'THIRD_PARTY_LICENSES/datawhale-agentic-rl-lab.txt'
    if normalize(license_path)!=normalize(upstream/'upstream_LICENSE.txt'):raise ValueError('Upstream Apache license differs')
    provenance={'repository':'datawhalechina/agentic-rl-lab','revision':'75fbe27f94593501bff5dbd4dd99998fc8e4d3b1',
                'license':'Apache-2.0','license_file':str(license_path.relative_to(ROOT)),
                'copied_module':str(vendor.relative_to(ROOT)),'copied_module_sha256':file_sha256(vendor),
                'unchanged_ast_sha256':copied,'upstream_source_sha256':{p.name:file_sha256(p) for p in sorted(upstream.iterdir())},
                'local_adaptations':'Unique terminal scalar guard, unchanged numeric tolerance, completion/EOS checks; 0/1 rewards rather than upstream +/-1. No PyTRIO or math_verify execution.',
                'root_notice_review':'Only LICENSE found in the reviewed root listing on 2026-11-18.'}
    provenance['source_urls']={name:'https://github.com/datawhalechina/agentic-rl-lab/blob/'+provenance['revision']+'/'+path
        for name,path in [('prompt','experiments/dapo/rollout.py'),('reward','experiments/dapo/reward.py'),('license','LICENSE')]}
    write_json(report/'source_manifest.json',provenance)
    records,selection=select_reference_records(ROOT,config)
    gold_audit=audit_statistics([r for r in records if r['source']=='statreason_synthetic'])
    write_json(report/'selection.json',selection);write_json(report/'selected_training_records.json',records)
    index=read(ROOT/'reports/math_sft_round1/manual_sft_index.json')
    retrospective={'scope':'posthoc_protocol_compatibility_only_not_new_generation_or_SFT_gain','old_scores_rewritten':False,'arms':{}}
    for arm in ('base_eval','sft_eval'):
        rows=read_jsonl(Path(index['stages'][arm]['run'])/'evaluation_predictions.jsonl')
        if len(rows)!=68:raise ValueError('Expected 68 existing development answers')
        for r in rows:
            if verify_completion(r['completion'],r,truncated=r['truncated']).to_dict()!=r['verification']:
                raise ValueError('Original strict result changed')
        retrospective['arms'][arm]={'questions':len(rows),'legacy_strict_correct':sum(r['verification']['strict_correct'] for r in rows),
                                   'native_boxed_correct':sum(verify_boxed_completion(r['completion'],r,truncated=r['truncated']).strict_correct for r in rows),
                                   'by_source':{s:{'questions':sum(r['source']==s for r in rows),
                                                  'native_boxed_correct':sum(verify_boxed_completion(r['completion'],r,truncated=r['truncated']).strict_correct for r in rows if r['source']==s)}
                                                for s in sorted({r['source'] for r in rows})}}
    write_json(report/'retrospective_compatibility.json',retrospective)
    smoke=Path(read(report/'latest_smoke.json')['directory']);smoke_status=read(smoke/'run_status.json')
    smoke_config=read(smoke/'identity.json')['config'];smoke_records,_=select_reference_records(ROOT,smoke_config)
    smoke_rows=read_jsonl(smoke/'completions.jsonl')
    smoke_summary=audit_reference_rows(smoke_rows,smoke_records,smoke_config['reference_probe']['generations'],
                                     expected_signature=read(smoke/'identity.json')['signature'],expected_generation=smoke_config['evaluation'])
    if not smoke_rows or smoke_status['status'] not in ('completed','budget_stopped'):raise ValueError('No valid functional GPU records')
    metadata=read(ROOT/'outputs/runs/math15b_sft_memory_smoke_20261118T083313Z_640881f6/model_snapshot.json')
    snapshot=ROOT/metadata['snapshot_path']
    tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False)
    by_id={r['id']:r for r in smoke_records}
    for row in smoke_rows:
        prompt=build_prompt_tokens(tokenizer,by_id[row['id']]['question'],max_prompt_tokens=smoke_config['evaluation']['max_prompt_tokens'])
        if tokenizer.decode(prompt,skip_special_tokens=False)!=row['prompt_text']:raise ValueError('Actual copied prompt does not reproduce')
        eos=row['generation_config']['eos_token_id'];eos=[eos] if isinstance(eos,int) else eos
        boundary=extract_completion(row['completion_token_ids'],0,eos,smoke_config['evaluation']['max_new_tokens'])
        if len(boundary.token_ids)!=row['generated_token_count'] or boundary.truncated!=row['truncated'] or boundary.stop_reason!=row['stop_reason']:
            raise ValueError('GPU completion boundary/cost does not reproduce')
        if tokenizer.decode(boundary.text_token_ids,skip_special_tokens=True)!=row['completion']:raise ValueError('Completion text/token mismatch')
    for name in ('verify_boxed_completion',):
        if definition(smoke/'code_snapshot/src/rewards/reference_math.py',name)!=definition(ROOT/'src/rewards/reference_math.py',name):
            raise ValueError('GPU-tested reward function changed')
    # Check the tested generation/scoring path, allowing the clarified timeout
    # message and separate session logging. The original snapshot is retained.
    old_entry=(smoke/'code_snapshot/scripts/41_probe_reference_baseline.py').read_text(encoding='utf-8')
    new_entry=(ROOT/'scripts/41_probe_reference_baseline.py').read_text(encoding='utf-8')
    old_message="raise TimeoutError('Probe time budget reached; re-run the same command to resume saved answers')"
    new_message="raise TimeoutError('Smoke budget reached; saved answers retained, --smoke starts a new run' if args.smoke else\n                                       'Probe time budget reached; re-run the same command to resume saved answers')"
    def generation_path(text):
        return text.split('model,tokenizer,resources=load_qwen',1)[1].split("status['status']='completed'",1)[0]
    if generation_path(old_entry.replace(old_message,new_message))!=generation_path(new_entry):
        raise ValueError('GPU generation/scoring path changed after smoke')
    suite=ET.parse(report/'cpu_tests.xml').getroot()[0]
    if int(suite.attrib['errors']) or int(suite.attrib['failures']):raise ValueError('CPU tests failed')
    passed=int(suite.attrib['tests'])-int(suite.attrib['skipped'])
    evidence={'recorded_at_utc':utc_now(),'cpu_tests':dict(suite.attrib),'upstream_ast_parity':True,
              'selected_statistics_gold_audit':gold_audit,'gpu_smoke':{'run':str(smoke.relative_to(ROOT)),
                   'status':smoke_status,'summary':smoke_summary,'planned_answers':4,
                   'scope':'partial functional check; 12-second per-answer budget, not a training-signal pass'},
              'post_smoke_changes':'timeout message clarification and per-session cost records; GPU generation/scoring path and reward function AST unchanged; CPU callback bridge added and tested',
              'formal_probe_started':False,'native_protocol_RL_started':False,'old_FINAL_ANSWER_gate':'do_not_start_RL'}
    write_json(report/'stage_evidence.json',evidence)
    files=list(sorted((ROOT/'src').rglob('*.py')))+list(sorted((ROOT/'tests').glob('test_*.py')))
    files += [ROOT/'scripts'/n for n in ('_bootstrap.py','41_probe_reference_baseline.py','42_prepare_reference_probe.py')]
    inputs={ROOT/name for name in selection['source_sha256']}
    inputs.update(upstream.iterdir())
    inputs.update({report/'cpu_tests.xml',report/'source_manifest.json',report/'stage_evidence.json',license_path,
                   ROOT/'reports/math_sft_round1/preparation.json',ROOT/'reports/math_sft_round1/manual_sft_index.json'})
    p=ROOT/'configs/reference_round1/probe.yaml'
    while p not in inputs:
        inputs.add(p);raw=read(p)
        if 'extends' not in raw:break
        p=(p.parent/raw['extends']).resolve()
    adapter=ROOT/config['initialization']['sft_adapter']
    inputs.update(adapter/n for n in ('adapter_model.safetensors','adapter_config.json','adapter_metadata.json'))
    for name,info in metadata['files'].items():
        p=snapshot/name
        if file_sha256(p)!=info['sha256']:raise ValueError('Cached model changed')
        inputs.add(p)
    write_json(report/'readiness.json',{'ready':True,'scope':'user_training_question_signal_probe_only_not_ready_for_RL',
               'recorded_at_utc':utc_now(),'source_sha256':{str(p.relative_to(ROOT)):file_sha256(p) for p in files},
               'input_sha256':{str(p.relative_to(ROOT)):file_sha256(p) for p in sorted(inputs)},
               'cpu_passed':passed,'formal_probe_started':False,'RL_signal_established':False})
    print(json.dumps({'ready_for_manual_probe':True,'cpu_passed':passed,
                      'gpu_answers_saved':len(smoke_rows),'gpu_smoke_status':smoke_status['status'],
                      'upstream_ast_parity':True,'formal_probe_started':False},ensure_ascii=False))


if __name__=='__main__':main()
