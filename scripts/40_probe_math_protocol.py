"""Bounded GPU diagnostics on internal SFT monitors; no training or RL."""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import re
import time

from _bootstrap import PROJECT_ROOT as ROOT
from src.data.storage import read_jsonl
from src.evaluation.sft_diagnostics import token_roles,aggregate_token_losses
from src.models.inference import load_qwen,generate_completions
from src.models.lora import validate_adapter
from src.models.prompts import build_messages
from src.models.snapshot import resolve_snapshot
from src.rewards.diagnostics import diagnose_completion
from src.training.sft_data import encode_sft_record
from src.utils.artifacts import create_run_dir,write_json,file_sha256
from src.utils.config import load_config


SUFFIX='\n\n本题请严格只输出一行 FINAL_ANSWER: <数值>。不要输出推导、LaTeX、boxed或其他文字。'


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--max-seconds',type=float,default=60.)
    args=parser.parse_args();started=time.perf_counter()
    import torch
    import torch.nn.functional as F
    from peft import PeftModel

    report=ROOT/'reports/math_sft_round1'
    read=lambda p:json.loads(p.read_text(encoding='utf-8'))
    state=read(report/'manual_sft_index.json');prep=read(report/'preparation.json')
    assert state['status']=='completed'
    train=Path(state['stages']['sft_train']['run']);adapter=train/'adapter'
    config=load_config(ROOT/'configs/math_sft_round1/evaluation.yaml')
    aid=validate_adapter(adapter,config['model']['name_or_path'],config['model']['revision'])
    pool=ROOT/'data/processed/statreason-math-sft-v1'
    monitors=sum((read_jsonl(pool/sub/'validation.jsonl') for sub in ('statistics_full','gsm8k')),[])
    monitorids=set(prep['sft']['validation']['selected_ids'])
    targets=[next(r for r in sorted(monitors,key=lambda x:x['id']) if r['id'] in monitorids and r['task_type']==task)
             for task in ('standard_error','discrete_expectation')]
    assert not ({r['id'] for r in targets}&set(prep['external_panel']['selected_ids']))
    training=read_jsonl(pool/'statistics_full/sft.jsonl')
    demo=next(r for r in sorted(training,key=lambda x:x['id']) if r['task_type']=='standard_error')
    assert demo['id'] in prep['sft']['sft']['selected_ids']
    assert demo['id'] not in {r['id'] for r in targets}
    run=create_run_dir(ROOT/'outputs/runs','math15b_protocol_diagnostic')
    result={'scope':'internal_monitor_functional_diagnostic_not_validation_benchmark','model':config['model'],
            'adapter':aid,'targets':[r['id'] for r in targets],'demonstration_id':demo['id'],
            'hypotheses_frozen_before_generation':['system_only','user_answer_only_suffix','one_training_demonstration'],
            'teacher_forced':[],'generation':[],'model_training_performed':False,'RL_started':False,'paid_service_started':False}
    write_json(run/'protocol.json',result)
    model=None;peak=0
    try:
        model,tokenizer,load=load_qwen(resolve_snapshot(config['model']),config['model'])
        model=PeftModel.from_pretrained(model,str(adapter),is_trainable=False,local_files_only=True);model.eval()
        result['active_adapters']=model.active_adapters;result['load']=load
        logits={}
        for record in targets:
            feature,audit=encode_sft_record(tokenizer,record,768)
            assert feature is not None
            solution=re.sub(r'<<[^<>]*>>','',record['solution']) if record['source']=='openai/gsm8k' else record['solution']
            rendered=tokenizer.apply_chat_template(build_messages(record)+[{'role':'assistant','content':solution}],
                                                  tokenize=False,enable_thinking=False,add_generation_prompt=False)
            mapping=tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
            assert mapping['input_ids'][:len(feature['input_ids'])]==feature['input_ids']
            roles=token_roles(feature['input_ids'],feature['labels'],mapping['offset_mapping'][:len(feature['input_ids'])],rendered,tokenizer.eos_token_id)
            first=next(i for i,v in enumerate(feature['labels']) if v!=-100)
            inputs=torch.tensor([feature['input_ids']],device=model.device)
            for arm in ('base_disabled','sft_active'):
                if time.perf_counter()-started>=args.max_seconds:break
                with (model.disable_adapter() if arm=='base_disabled' else nullcontext()),torch.inference_mode():
                    output=model(input_ids=inputs,attention_mask=torch.ones_like(inputs),use_cache=False,
                                 logits_to_keep=len(feature['input_ids'])-first+1).logits
                    loss=F.cross_entropy(output[0,:-1].float(),inputs[0,first:],reduction='none').detach().cpu().tolist()
                    logits[arm]=output[0,-1].float().cpu()
                result['teacher_forced'].append({'id':record['id'],'arm':arm,'segments':aggregate_token_losses([float('nan')]*first+loss,roles)})
                peak=max(peak,torch.cuda.max_memory_allocated(0));del output
            if len(logits)==2:
                delta=(logits['sft_active']-logits['base_disabled']).abs().max().item()
                result.setdefault('adapter_logit_max_abs_delta',{})[record['id']]=delta
            logits.clear();del inputs
        generation={**config['evaluation'],'max_new_tokens':128,'batch_size':1,'max_time_per_completion_seconds':8.}
        demo_answer='FINAL_ANSWER: '+demo['answer']
        for arm in result['hypotheses_frozen_before_generation']:
            for record in targets:
                if time.perf_counter()-started>=args.max_seconds:break
                messages=build_messages(record)
                if arm=='user_answer_only_suffix':messages[-1]['content']+=SUFFIX
                elif arm=='one_training_demonstration':
                    messages=[messages[0],{'role':'user','content':demo['question']},
                              {'role':'assistant','content':demo_answer},messages[-1]]
                generated=generate_completions(model,tokenizer,[record],generation,enable_thinking=False,seed=42,
                                               messages_override=[messages])[0]
                diagnostic=diagnose_completion(generated['completion'],record,truncated=generated['truncated'])
                result['generation'].append({'id':record['id'],'task_type':record['task_type'],'arm':arm,
                                              **generated,'diagnostics':diagnostic})
                peak=max(peak,generated['peak_allocated_bytes'])
                write_json(run/'diagnostics.json',result)
                print(json.dumps({'arm':arm,'id':record['id'],'strict':diagnostic['training_reward'],
                                  'format':diagnostic['strict']['format_valid'],'truncated':generated['truncated'],
                                  'tokens':generated['generated_token_count']},ensure_ascii=False),flush=True)
        result['status']='completed' if len(result['generation'])==6 and len(result['teacher_forced'])==4 else 'budget_stopped'
    except Exception as error:
        result.update(status='failed',error=str(error));raise
    finally:
        result.update(wall_seconds=time.perf_counter()-started,peak_allocated_bytes=peak,
                      source_sha256={n:file_sha256(ROOT/n) for n in ['scripts/40_probe_math_protocol.py','src/evaluation/sft_diagnostics.py','src/models/inference.py']})
        write_json(run/'diagnostics.json',result)
        write_json(report/'latest_protocol_probe.json',{'directory':str(run.relative_to(ROOT))})
        del model;gc.collect();torch.cuda.empty_cache()
        print('Diagnostic records:',run,flush=True)


if __name__=='__main__':main()
