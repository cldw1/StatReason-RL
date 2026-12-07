"""Audit the finished probe and prepare a small, separately versioned pilot."""
from pathlib import Path
import json
import shutil

from _bootstrap import PROJECT_ROOT as ROOT
from src.data.exact_curriculum import SOURCE, generate_exact_curriculum
from src.data.quality import audit_statistics
from src.data.schema import canonical_json, validate_records
from src.data.storage import read_jsonl, save_dataset
from src.evaluation.panel import select_development_panel
from src.evaluation.probe_analysis import audit_probe_groups
from src.models.lora import validate_adapter
from src.models.snapshot import resolve_snapshot
from src.training.dapo_mechanisms import validate_ablation
from src.training.rl_data import prepare_rl_data
from src.utils.artifacts import create_run_dir, file_sha256, write_json
from src.utils.config import deep_merge, load_config


def freeze(path,value):
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8'))!=value:
            raise FileExistsError(f'Frozen preparation differs: {path}; use a new version')
    else:
        write_json(path,value)


def main():
    from transformers import AutoTokenizer
    index=json.loads((ROOT/'reports/opensource_round1/manual_probe_index.json').read_text(encoding='utf-8'))
    run=Path(index['run'])
    if json.loads((run/'run_status.json').read_text(encoding='utf-8'))['status']!='completed':
        raise ValueError('The requested 16-group probe is not complete')
    identity=json.loads((run/'probe_identity.json').read_text(encoding='utf-8'))
    original=ROOT/identity['config']['paths']['dataset_release']
    all_original=[]; rl=[]
    for directory in ('statistics_full','gsm8k'):
        manifest=json.loads((original/directory/'manifest.json').read_text(encoding='utf-8'))
        if manifest['statistics']['fingerprint']!=identity['source_fingerprints'][directory]:
            raise ValueError('Probe source identity differs from the frozen release')
        for filename,expected in manifest['file_sha256'].items():
            path=original/directory/filename
            if file_sha256(path)!=expected: raise ValueError('Original data hash mismatch')
            if filename.endswith('.jsonl'):
                items=read_jsonl(path);all_original.extend(items)
                if filename=='rl.jsonl': rl.extend(items)
    records={r['id']:r for r in rl}
    groups=read_jsonl(run/'rollout_groups.jsonl')
    audit=audit_probe_groups(groups,records,identity,expected_generations=8)
    if audit['identity_signature_recomputed']!=identity['signature']: raise ValueError('Probe identity signature mismatch')
    saved=json.loads((run/'probe_summary.json').read_text(encoding='utf-8'))
    if audit['summary']!=saved['reward_diagnostics']: raise ValueError('Probe summary does not reproduce')
    audit['gold_audit']=audit_statistics([records[g['id']] for g in groups if records[g['id']]['source']=='statreason_synthetic'])
    adapter=validate_adapter(ROOT/'outputs/runs/sft_local_epoch1_20261115T173458Z_7e5291a1/adapter',
                             identity['config']['model']['name_or_path'],identity['config']['model']['revision'])
    if adapter!=identity['adapter']: raise ValueError('Probe SFT adapter identity mismatch')
    audit.update(run=str(run.relative_to(ROOT)),rollout_sha256=file_sha256(run/'rollout_groups.jsonl'),
                 selection_scope='2 questions per each of 8 task types; not the formal RL pool mixture')

    rows,data_audit=generate_exact_curriculum(blocked_questions=[r['question'] for r in all_original])
    validate_records(all_original+rows)
    release=ROOT/'data/processed/statreason-exact-curriculum-v1'
    generator=ROOT/'src/data/exact_curriculum.py'
    manifest=save_dataset(release,rows,{'audit':data_audit,'generator_sha256':file_sha256(generator),
                          'template_family_isolation':False,'shared_template_families':list(data_audit['statistics']['by_task']),
                          'family_counter_scope':'legacy schema family counters cover statreason_synthetic only',
                          'upstream_reasoning_gym_used':False,'reference':'existing StatReason scalar schema and independent NumPy/SciPy gold audit',
                          'legacy_records_preserved':True,'model_reward_filtering':False})
    snapshot=release/'generator_snapshot.py'
    if snapshot.exists() and file_sha256(snapshot)!=file_sha256(generator): raise ValueError('Generator snapshot changed')
    if not snapshot.exists(): shutil.copyfile(generator,snapshot)

    common={'extends':'../ablations/smoke_common.yaml',
            'experiment':{'name':'exact_curriculum_pilot20','level':1},
            'data':{'fingerprint':None},
            'rl_data':{'max_train_examples':224,
                       'source_quotas':{'openai/gsm8k':84,'statreason_synthetic':28,SOURCE:112},
                       'additional_releases':[{'path':'data/processed/statreason-exact-curriculum-v1','source':SOURCE}],
                       'selection_note':'Frozen source quotas: 112 exact curriculum + 84 GSM RL + 28 original statistics RL; no reward-based record selection.'},
            'resources':{'max_train_seconds':1200},
            'trainer':{'max_steps':20,'save_steps':4,'save_total_limit':6,'shuffle_dataset':True,'max_completion_length':256},
            'mechanisms':{'dynamic_sampling':{'max_resample_rounds':8,'max_generated_tokens_per_batch':9216},
                          'overlong':{'soft_length':192}}}
    merged=deep_merge(load_config(ROOT/'configs/ablations/smoke_common.yaml'),{k:v for k,v in common.items() if k!='extends'})
    tokenizer=AutoTokenizer.from_pretrained(resolve_snapshot(merged['model']).path,local_files_only=True,padding_side='left')
    _,selected,selection=prepare_rl_data(tokenizer,original,merged['rl_data'],merged['trainer']['max_prompt_length'],42)
    common['data']['fingerprint']=selection['record_fingerprint']
    configs=ROOT/'configs/curriculum_round1'
    freeze(configs/'common.yaml',common)
    for arm in ('E0','E4'):
        mechanisms=({'trainer':{'loss_type':'dapo','epsilon_high':.28},
                     'mechanisms':{'dynamic_sampling':{'enabled':True},'overlong':{'enabled':True}}} if arm=='E4' else {})
        payload=deep_merge({'extends':'common.yaml','experiment':{'name':f'exact_v1_{arm.lower()}_pilot20','ablation_id':arm}},mechanisms)
        freeze(configs/(arm+'_pilot.yaml'),payload)
        freeze(configs/(arm+'_smoke.yaml'),{'extends':arm+'_pilot.yaml',
               'experiment':{'name':f'exact_v1_{arm.lower()}_smoke','level':0},
               'resources':{'max_train_seconds':90},'trainer':{'max_steps':2,'save_steps':2,'shuffle_dataset':False}})
        validate_ablation(load_config(configs/(arm+'_pilot.yaml')))
    freeze(configs/'probe.yaml',{'extends':'../integration_round1/signal_probe.yaml',
           'data':{'version':'statreason-exact-curriculum-v1'},
           'probe_data':{'release':'data/processed/statreason-exact-curriculum-v1','source':SOURCE}})
    evaluation={'extends':'../integration_round1/signal_probe.yaml',
                'experiment':{'name':'exact_pilot_validation68'},
                'evaluation':{'statistics_per_task':4,'gsm8k_count':12,'max_examples':68,'batch_size':4,
                              'max_new_tokens':256,'default_mode':'non-thinking',
                              'additional_validation_releases':[{'path':'data/processed/statreason-exact-curriculum-v1','source':SOURCE}]},
                'resources':{'max_evaluation_seconds':1200}}
    freeze(configs/'evaluation.yaml',evaluation)
    eval_config=load_config(configs/'evaluation.yaml')
    panel,panel_identity=select_development_panel(original,eval_config['evaluation'],42)
    if set(r['id'] for r in panel)&set(selected): raise ValueError('Pilot RL/validation overlap')
    validate_records(list(selected.values())+panel)
    destination=create_run_dir(ROOT/'reports/curriculum_round1','preparation')
    write_json(destination/'probe_audit.json',audit)
    write_json(destination/'training_selection.json',selection)
    write_json(destination/'validation_selection.json',panel_identity)
    plan={'scope':'development_pilot_not_final_test','sft_adapter':adapter,
          'training_pool_fingerprint':selection['record_fingerprint'],'validation_fingerprint':panel_identity['panel_fingerprint'],
          'arms':['E0','E4'],'planned_steps_per_arm':20,'data_manifest_sha256':file_sha256(release/'manifest.json'),
          'not_claimed':['formal_improvement','template_OOD','reasoning_gym_execution','full_five_arm_new_ablation'],
          'hypothesis':'An exact small-parameter curriculum may provide statistical-task reward differences. Evaluate legacy and curriculum strata separately.'}
    write_json(destination/'pilot_plan.json',plan)
    write_json(ROOT/'reports/curriculum_round1/latest_preparation.json',{'directory':str(destination.relative_to(ROOT))})
    s=audit['summary'];lines=['# 已完成奖励探针：核验与下一轮设计','',
          f"原始目录：{audit['run']}。16个训练题、每题8回答；独立重新判题、优势、身份、参数及14条统计标准答案均通过。",'',
          f"严格与数值正确均为15/128（{s['strict_accuracy']:.2%}）；有效组5/16；全错11组；格式113/128；截断1/128；生成9879 Token。不是验证或最终测试成绩。",'',
          '| 任务 | 正确回答/16 | 有效组/2 | 截断回答/16 |','|---|---:|---:|---:|']
    for task,v in s['by_task_type'].items():
        lines.append(f"| {task} | {round(v['strict_accuracy']*16)} | {round(v['raw_effective_group_rate']*2)} | {round(v['truncation_rate']*16)} |")
    lines+=['',f"互斥错误分类：{audit['error_categories']}。",'',
            f"对8回答组枚举全部4回答子集，经验混合组概率均值为{audit['virtual_g4_mixed_rate']:.2%}。这是保存样本的虚拟子采样，不是新的G=4实测。",'',
            '## 决策', '',
            '主要缺口是统计公式/运算能力与题目难度。格式诊断没有挽回额外正确答案，256 Token下截断很少；不继续放宽判题或仅加长输出。每任务只有2题，不能断言整个任务都不可学。', '',
            '新增112条RL/28条验证的精确小参数统计题：保留7任务，使用简单分数、小n二项、两点分布、完全平方样本量等规则；所有题在采样前生成，未按模型成败筛选。原题、严格容差和困难验证保留。', '',
            '新题沿用StatReason接口与独立NumPy/SciPy复算，未使用未安装的reasoning-gym。新训练/验证共享模板但参数隔离，不宣称模板外泛化；简单题正确率不能当作原题能力改善。', '',
            '新224题训练池为112精确题+84GSM+28原统计，固定同一SFT。E0/E4各20步仅作先导，使用同一生成上限256、G=4及主要超参；E4的soft长度为192，补采有界。先做真实小规模信号/训练验收，长任务交给用户。', '',
            '验证68题=原统计28+GSM12+新统计28，分来源报告；只读validation，不复用旧最终400题。完成先导后再决定是否值得新一轮五组正式实验。', '',
            f"机器证据：{destination.relative_to(ROOT).as_posix()}。训练尚未执行，计划20步不计为实际成果。"]
    (ROOT/'reports/curriculum_round1/probe_analysis.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({'probe_regraded':128,'new_curriculum_records':len(rows),'training_pool':len(selected),
                      'validation_panel':len(panel),'evidence':str(destination)},ensure_ascii=False,indent=2))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
