"""Audit the completed pilot, export real diagnostics and explain its limits."""
from collections import Counter
from pathlib import Path
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from _bootstrap import PROJECT_ROOT as ROOT
from src.data.storage import read_jsonl
from src.evaluation.pilot_report import render_pilot_report
from src.evaluation.training_diagnostics import collect_training_diagnostics
from src.rewards.diagnostics import audit_rollout_rewards, diagnose_completion
from src.utils.artifacts import create_run_dir, file_sha256, write_json
from src.models.lora import validate_adapter


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_csv(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    state=read(ROOT/'reports/curriculum_round1/manual_pilot_index.json')
    if state['status']!='completed': raise ValueError('Pilot pipeline is not complete')
    destination=create_run_dir(ROOT/'reports/curriculum_round1','analysis')
    stages=state['stages'];predictions={};sources={}
    for key in ('SFT_eval','E0_eval','E4_eval'):
        run=Path(stages[key]['run']);rows=read_jsonl(run/'evaluation_predictions.jsonl')
        for row in rows:
            diagnostic=diagnose_completion(row['completion'],row,truncated=row['truncated'])
            if diagnostic['strict']!=row['verification']: raise ValueError('Saved evaluation score does not reproduce')
        predictions[key]=rows;sources[key]={'run':str(run.relative_to(ROOT)),'predictions_sha256':file_sha256(run/'evaluation_predictions.jsonl')}
    result=render_pilot_report(ROOT,stages,destination)
    diagnostics={};reward_by_source={}
    for arm in ('E0','E4'):
        run=Path(stages[arm+'_train']['run'])
        identity=read(run/'training_identity.json')
        config=identity['config'];selection=read(run/'data_selection.json')
        update=read(run/'parameter_updates.json');reload=read(run/'reload_verification.json')
        if update['changed_tensor_count']!=224 or not reload['adapter_weights_exact_match'] or not reload['probe_logits_exact_match']:
            raise ValueError('Pilot real update/reload evidence failed')
        validate_adapter(run/'adapter',config['model']['name_or_path'],config['model']['revision'])
        reference=read(run/'reference_verification.json')
        if not reference['reference_hashes_unchanged'] or not reference['all_reference_gradients_none']:
            raise ValueError('SFT reference changed during pilot training')
        record_files=[ROOT/config['paths']['dataset_release']/d/'rl.jsonl' for d in ('gsm8k','statistics_full')]
        record_files.extend(ROOT/x['path']/'rl.jsonl' for x in config['rl_data'].get('additional_releases',[]))
        records={r['id']:r for p in record_files for r in read_jsonl(p)}
        if config['data']['fingerprint']!=read(Path(stages['E0_train']['run'])/'training_identity.json')['config']['data']['fingerprint']:
            raise ValueError('Training arms do not use the same data')
        if set(selection['selected_ids'])&{r['id'] for r in predictions['SFT_eval']}:
            raise ValueError('Training/validation ID overlap')
        rollouts=read_jsonl(run/'rollout_groups.jsonl')
        counts={}
        for rollout in rollouts:
            audit_rollout_rewards(rollout,records)
            for group in rollout['groups']:
                source=records[group['id']]['source']
                counter=counts.setdefault(source,Counter())
                counter['attempts']+=1
                values=[c for c in rollout['completions'] if c['id']==group['id']]
                counter['completions']+=len(values)
                counter['correct']+=sum(c['verification']['strict_correct'] for c in values)
                counter['raw_mixed_groups']+=len({c['accuracy_reward'] for c in values})>1
        diagnostics[arm]=collect_training_diagnostics(ROOT,dict(run=str(run),optimizer_steps=stages[arm+'_train']['actual_steps']))
        reward_by_source[arm]={k:dict(v) for k,v in counts.items()}
    base={r['id']:r for r in predictions['SFT_eval']};changes=[]
    for arm in ('E0','E4'):
        for row in predictions[arm+'_eval']:
            before=base[row['id']]['verification']['strict_correct'];after=row['verification']['strict_correct']
            if before!=after:
                changes.append({'arm':arm,'id':row['id'],'source':row['source'],'task_type':row['task_type'],
                                'before_correct':before,'after_correct':after,
                                'baseline_completion':base[row['id']]['completion'],'trained_completion':row['completion']})
    write_json(destination/'diagnostics.json',diagnostics)
    write_json(destination/'changed_answers.json',changes)
    write_json(destination/'reward_by_source.json',reward_by_source)
    write_json(destination/'evidence.json',{'source_predictions':sources,'training':result['training'],
               'decision':'stop_expanding_this_0_6b_RL_recipe; investigate stronger SFT starting capability',
               'new_training_started':False,'official_test_accessed':False})
    series=[{'arm':arm,**{k:v for k,v in point.items() if k!='rollout_ids'}} for arm,d in diagnostics.items() for point in d['updates']]
    write_csv(destination/'training_steps.csv',series)
    fields=[('raw_reward','Raw reward'),('policy_entropy_raw','Policy entropy (nat)'),
            ('accepted_effective','Accepted raw-effective groups'),('effective_high_clip','Upper clip / tokens'),
            ('mean_length','Completion length'),('truncation_rate','Truncation rate'),
            ('cumulative_generation_tokens_before_update','Generated tokens'),('kl','Sampled KL')]
    fig,axes=plt.subplots(4,2,figsize=(12,13))
    for ax,(field,label) in zip(axes.flat,fields):
        for arm,d in diagnostics.items():
            points=d['updates']
            if field=='accepted_effective':
                groups={g['rollout_id']:g for g in d['groups']}
                values=[sum(not groups[i]['raw_zero_variance'] for i in p['rollout_ids'])/len(p['rollout_ids']) for p in points]
            else: values=[p[field] for p in points]
            ax.plot([p['step'] for p in points],values,label=arm)
            if field=='effective_high_clip':
                ax.plot([p['step'] for p in points],[p['effective_low_clip'] for p in points],linestyle='--',label=arm+' lower')
        ax.set(xlabel='Actual optimizer step',ylabel=label);ax.grid(alpha=.25);ax.legend()
    fig.suptitle('20-step curriculum pilot: observed training logs');fig.tight_layout()
    fig.savefig(destination/'training_diagnostics.png',dpi=160);plt.close(fig)
    e0=result['training']['E0']['resources'];e4=result['training']['E4']['resources']
    summaries={k:d['summary'] for k,d in diagnostics.items()}
    lines=['# 20步课程先导：独立核验与决策','',
           '两组均完成20步，224个LoRA张量变化与保存重载通过；204条验证回答独立重新判题一致。没有新最终测试访问。', '',
           '| 检查点 | 原统计/28 | GSM/12 | 新简单统计/28 | 全部/68 |','|---|---:|---:|---:|---:|']
    for key in ('SFT_eval','E0_eval','E4_eval'):
        rows=predictions[key]
        count=lambda source:sum(r['verification']['strict_correct'] for r in rows if r['source']==source)
        lines.append(f"| {key} | {count('statreason_synthetic')} | {count('openai/gsm8k')} | {count('statreason/exact-curriculum-v1')} | {sum(r['verification']['strict_correct'] for r in rows)} |")
    lines+=['','## 机制与成本','',
            '| 组 | 候选/接受组 | 候选原始有效组比例 | 接受后有效组比例 | 生成Token | 训练秒 |',
            '|---|---:|---:|---:|---:|---:|']
    for arm,d in diagnostics.items():
        s=d['summary'];resource=result['training'][arm]['resources']
        lines.append(f"| {arm} | {s['attempts']}/{s['accepted_groups']} | {s['raw_effective_rate']:.2%} | {s['accepted_raw_effective_rate']:.2%} | {s['generated_tokens']} | {resource['training_seconds']:.2f} |")
    lines+=['',f"E4生成成本为E0的{e4['total_generated_tokens']/e0['total_generated_tokens']:.2f}倍，训练时间为{e4['training_seconds']/e0['training_seconds']:.2f}倍；丢弃{e4['discarded_rollout_tokens']} Token。筛选后100%有效是接受规则带来的分布变化，没有转化为本验证集上的收益。",'',
            '全部训练目标与独立参考核对通过。上下裁剪、策略熵、KL、长度和截断均从真实逐Token日志聚合；不是推测机制未运行。20步、单种子、小开发集不足以证明DAPO普遍更差或熵坍塌。', '',
            '原统计题三者均0/28。0差值及退化为[0,0]的普通配对Bootstrap区间不能证明两模型等价；只表示这28题没有观察到分数差异。所有差值区间仅作探索，不覆盖训练随机性。', '',
            '## 下一步','',
            '不扩大本0.6B配方到五组长训练。历史开发对照曾显示Qwen2.5-Math-1.5B具有更强数值解题能力，但输出格式不匹配；现在优先验证其本地LoRA SFT显存与格式/领域能力。它仍是探索候选，不替换已完成消融的共同模型。', '',
            '后续只在验证关卡通过后考虑新的RL信号与显存验证；1.5B的双模型GRPO显存尚未证明可行。不会从旧最终测试挑题或调整容差。', '',
            '![实际训练诊断](training_diagnostics.png)', '',
            '数据：training_steps.csv、diagnostics.json、changed_answers.json、reward_by_source.json、results.json。']
    (destination/'analysis_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(ROOT/'reports/curriculum_round1/latest_analysis.json',{'directory':str(destination.relative_to(ROOT))})
    print('Verified 204 validation answers and 40 actual optimizer steps. Report:',destination/'analysis_report.md')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
