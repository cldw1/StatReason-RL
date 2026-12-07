"""Prepare a cached Math-model SFT capability gate; do not start long training."""
from pathlib import Path
import json
import shutil

from _bootstrap import PROJECT_ROOT as ROOT
from src.data.quality import audit_statistics
from src.data.schema import canonical_json, question_key, validate_records
from src.data.storage import read_jsonl, save_dataset
from src.evaluation.panel import select_development_panel
from src.models.snapshot import resolve_snapshot
from src.training.sft_data import prepare_sft_data
from src.utils.artifacts import file_sha256, write_json
from src.utils.config import deep_merge, load_config


def freeze(path,value):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=value: raise FileExistsError('Use a new configuration version: '+str(path))
    else: write_json(path,value)


def main():
    from transformers import AutoTokenizer
    original=ROOT/'data/processed/statreason-diagnostic-v2_1'
    destination=ROOT/'data/processed/statreason-math-sft-v1'
    eval_config=load_config(ROOT/'configs/curriculum_round1/evaluation.yaml')
    panel,panel_identity=select_development_panel(ROOT/eval_config['paths']['dataset_release'],eval_config['evaluation'],42)
    protected_ids={r['id'] for r in panel};protected_q={question_key(r['question']) for r in panel}
    protected_p={(r['task_type'],canonical_json(r['parameters'])) for r in panel if r['source']!='openai/gsm8k'}
    kept={};selection_audit={}
    for directory,source in [('statistics_full','statreason_synthetic'),('gsm8k','openai/gsm8k')]:
        manifest=json.loads((original/directory/'manifest.json').read_text(encoding='utf-8'))
        rows=[];removed=[];training_ids=set();training_q=set();training_p=set()
        for split in ('sft','validation'):
            path=original/directory/(split+'.jsonl')
            if file_sha256(path)!=manifest['file_sha256'][path.name]: raise ValueError('Source data hash mismatch')
            for record in read_jsonl(path):
                if record['split']!=split or record['source']!=source: raise ValueError('Source data split mismatch')
                q=question_key(record['question']);p=(record['task_type'],canonical_json(record['parameters']))
                overlap=(record['id'] in protected_ids or q in protected_q or (source!='openai/gsm8k' and p in protected_p))
                monitor_overlap=(split=='validation' and (record['id'] in training_ids or q in training_q or p in training_p))
                if overlap or monitor_overlap:
                    removed.append({'id':record['id'],'split':split,'reason':'heldout_or_training_overlap_no_model_outcomes_used'});continue
                rows.append(record)
                if split=='sft': training_ids.add(record['id']);training_q.add(q);training_p.add(p)
        validate_records(rows)
        gold=audit_statistics(rows) if source=='statreason_synthetic' else {'scope':'existing_GSM_labels_retained_not_independent_mathematical_proof'}
        kept[directory]=rows
        selection_audit[directory]={'removed_for_isolation':removed,'retained':len(rows),'gold_audit':gold,
                                   'source_sft_sha256':manifest['file_sha256']['sft.jsonl'],
                                   'source_validation_sha256':manifest['file_sha256']['validation.jsonl']}
        save_dataset(destination/directory,rows,{'original_release':str(original.relative_to(ROOT)),
                      'external_panel_fingerprint':panel_identity['panel_fingerprint'],
                      'filtering_rule':'ID/question/parameter overlap only; no model correctness used',
                      'audit':selection_audit[directory]})
    config_root=ROOT/'configs/math_sft_round1'
    model={'name_or_path':'Qwen/Qwen2.5-Math-1.5B-Instruct',
           'revision':'aafeb0fc6f22cbf0eaeed126eff8be45b0360a35','hf_home':'outputs/model_cache',
           'enable_thinking':False}
    common={'extends':'../sft.yaml','model':model,
            'data':{'version':'statreason-math-sft-v1'},
            'paths':{'dataset_release':'data/processed/statreason-math-sft-v1'},
            'reproducibility':{'freeze_training_sources':True},
            'sft':{'max_length':768,'max_train_examples':None,'max_validation_examples':64},
            'trainer':{'learning_rate':5e-5,'group_by_length':True}}
    freeze(config_root/'common.yaml',common)
    freeze(config_root/'smoke.yaml',{'extends':'common.yaml','experiment':{'name':'math15b_sft_memory_smoke','level':0},
           'sft':{'max_validation_examples':4},'resources':{'max_train_seconds':90},
           'trainer':{'max_steps':2,'gradient_accumulation_steps':1,'save_steps':2}})
    freeze(config_root/'pilot.yaml',{'extends':'common.yaml','experiment':{'name':'math15b_sft_pilot120','level':1},
           'resources':{'max_train_seconds':1800},
           'trainer':{'max_steps':120,'save_steps':20,'eval_steps':20,'save_total_limit':2,'eval_strategy':'steps',
                      'load_best_model_at_end':True,'metric_for_best_model':'eval_loss','greater_is_better':False,
                      'lr_scheduler_type':'cosine','warmup_steps':10,'logging_steps':5}})
    freeze(config_root/'evaluation.yaml',{'extends':'../curriculum_round1/evaluation.yaml','model':model,
           'experiment':{'name':'math15b_sft_validation68'},
           'evaluation':{'do_sample':False,'temperature':1.,'top_p':1.,'top_k':0,'batch_size':2,'max_new_tokens':1024},
           'resources':{'max_evaluation_seconds':1800}})
    candidate=load_config(config_root/'pilot.yaml')
    snapshot=resolve_snapshot(candidate['model'])
    tokenizer=AutoTokenizer.from_pretrained(snapshot.path,local_files_only=True,use_fast=True)
    train,val,selection,labels=prepare_sft_data(tokenizer,destination,candidate['sft'],42)
    all_labels_correct=all(x['prompt_fully_masked'] and x['supervision_ends_with_eos'] for x in labels)
    if not all_labels_correct: raise ValueError('Supervised label boundary check failed')
    if set(selection['sft']['selected_ids'])&set(panel_identity['selected_ids']): raise ValueError('Training/external evaluation leak')
    if set(selection['validation']['selected_ids'])&set(panel_identity['selected_ids']): raise ValueError('Monitor/external evaluation leak')
    report=ROOT/'reports/math_sft_round1'
    write_json(report/'preparation.json',{'model':candidate['model'],'snapshot_path':str(snapshot.path),
              'sft':selection,'data_isolation':selection_audit,'external_panel':panel_identity,
              'all_selected_prompt_labels_masked':all_labels_correct,'code_sha256':file_sha256(Path(__file__)),
              'new_training_started':False,'RL_model_replacement_authorized_by_results':False})
    for name,value in [('training_selected_ids.json',selection['sft']['selected_ids']),
                       ('monitor_selected_ids.json',selection['validation']['selected_ids'])]:
        write_json(report/name,value)
    print(json.dumps({'model_cache':str(snapshot.path),'selected_sft':len(train),'monitor':len(val),
                      'max_sequence':selection['sft']['max_selected_sequence_length'],
                      'mixture':selection['sft']['selected_by_source'],'external_eval':len(panel),
                      'labels_checked':len(labels),'training_started':False},ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
