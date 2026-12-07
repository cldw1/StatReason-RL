"""Question-paired development comparison for the prepared curriculum pilot."""
from collections import Counter
from pathlib import Path
import json

import numpy as np

from src.data.storage import read_jsonl
from src.evaluation.metrics import summarize_predictions
from src.utils.artifacts import write_json


def paired_difference(left,right,*,draws=10000,seed=42):
    a={r['id']:r for r in left};b={r['id']:r for r in right}
    if set(a)!=set(b) or len(a)!=len(left) or len(b)!=len(right):
        raise ValueError('Paired evaluation requires the same unique question IDs')
    keys=sorted(a)
    for key in keys:
        if a[key]['question']!=b[key]['question'] or a[key]['answer']!=b[key]['answer']:
            raise ValueError('Question/gold changed between pilot arms')
    delta=np.array([int(b[key]['verification']['strict_correct'])-int(a[key]['verification']['strict_correct']) for key in keys])
    if not len(delta): raise ValueError('Empty comparison')
    rng=np.random.default_rng(seed)
    boot=delta[rng.integers(0,len(delta),size=(draws,len(delta)))].mean(axis=1)
    return {'questions':len(delta),'difference':float(delta.mean()),
            'paired_bootstrap_95':np.quantile(boot,[.025,.975]).tolist(),
            'draws':draws,'seed':seed,'scope':'exploratory_development_panel_single_training_seed_no_multiplicity_adjustment'}


def render_pilot_report(root:Path,stages:dict,destination:Path):
    predictions={}
    for key in ('SFT_eval','E0_eval','E4_eval'):
        run=Path(stages[key]['run'])
        status=json.loads((run/'run_status.json').read_text(encoding='utf-8'))
        if status['status']!='completed': raise ValueError('Pilot evaluation is incomplete')
        predictions[key]=read_jsonl(run/'evaluation_predictions.jsonl')
    base=predictions['SFT_eval'];ids={r['id'] for r in base}
    if len(ids)!=68 or Counter(r['source'] for r in base)!=Counter({'statreason_synthetic':28,'openai/gsm8k':12,'statreason/exact-curriculum-v1':28}):
        raise ValueError('Pilot validation panel composition differs from frozen protocol')
    identity=json.loads((Path(stages['SFT_eval']['run'])/'resolved_config.yaml').read_text(encoding='utf-8'))
    evaluation=identity['evaluation']
    for rows in predictions.values():
        if {r['id'] for r in rows}!=ids or len(rows)!=68: raise ValueError('Incomplete or mismatched pilot panel')
        for row in rows:
            actual=row.get('effective_generation_parameters',{})
            if not row.get('effective_generation_verified') or any(actual[k]!=evaluation[k] for k in ('temperature','top_p','top_k','max_new_tokens')):
                raise ValueError('Pilot generation protocols differ')
    metrics={key:summarize_predictions(value) for key,value in predictions.items()}
    paired={}
    for before,after in [('SFT_eval','E0_eval'),('SFT_eval','E4_eval'),('E0_eval','E4_eval')]:
        for source in ('all','statreason_synthetic','openai/gsm8k','statreason/exact-curriculum-v1'):
            select=lambda rows:[r for r in rows if source=='all' or r['source']==source]
            paired[f'{after}-{before}/{source}']=paired_difference(select(predictions[before]),select(predictions[after]))
    training={}
    for arm in ('E0','E4'):
        run=Path(stages[arm+'_train']['run'])
        status=json.loads((run/'run_status.json').read_text(encoding='utf-8'))
        updates=json.loads((run/'parameter_updates.json').read_text(encoding='utf-8'))
        resources=json.loads((run/'resource_metrics.json').read_text(encoding='utf-8'))
        training[arm]={'actual_steps':status['optimizer_steps'],'status':status['status'],
                       'changed_lora_tensors':updates['changed_tensor_count'],'resources':resources,'run':str(run.relative_to(root))}
    result={'scope':'development_pilot_not_final_benchmark','metrics':metrics,'paired_comparisons':paired,
            'training':training,'old_final_test_accessed':False,'independent_training_seeds':1}
    write_json(destination/'results.json',result)
    lines=['# 精确统计课程：E0/E4先导结果','',
           '以下来自实际训练/验证日志；新简单题、原统计题与GSM分别报告。全部68题为开发验证，不是新的最终测试。单训练种子，小样本区间只供探索。','',
           '| 检查点 | 原统计正确/28 | GSM正确/12 | 新简单统计正确/28 | 全部正确/68 |','|---|---:|---:|---:|---:|']
    for key,value in metrics.items():
        m=value['by_mode']['non-thinking'];by=m['by_source']
        lines.append(f"| {key} | {by['statreason_synthetic']['strict_correct_count']} | {by['openai/gsm8k']['strict_correct_count']} | {by['statreason/exact-curriculum-v1']['strict_correct_count']} | {m['strict_correct_count']} |")
    lines+=['','| 训练 | 实际步数 | 状态 | 生成Token |','|---|---:|---|---:|']
    for key,value in training.items():
        lines.append(f"| {key} | {value['actual_steps']} | {value['status']} | {value['resources']['total_generated_tokens']} |")
    lines+=['','没有将计划20步替代实际步数。配对Bootstrap与分来源结果见results.json；不能用简单题占比增加造成的总分变化，声称原难题或通用数学能力改善。',
            '先导只包含E0/E4，无法从组合差异归因某一DAPO机制。是否扩展五组正式实验取决于这些真实验证与采样成本。']
    (destination/'pilot_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result
