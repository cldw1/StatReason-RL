"""Audit completed Math SFT, retaining the failed pre-registered gate."""
import json
from pathlib import Path

from _bootstrap import PROJECT_ROOT as ROOT
from src.evaluation.sft_diagnostics import audit_math_sft
from src.utils.artifacts import create_run_dir,write_json


def main():
    report=ROOT/'reports/math_sft_round1'
    state=json.loads((report/'manual_sft_index.json').read_text(encoding='utf-8'))
    if state['status']!='completed':raise ValueError('SFT pipeline not completed')
    result=audit_math_sft(ROOT,state)
    destination=create_run_dir(report,'analysis')
    result['original_gate']=json.loads((Path(state['directory'])/'capability_gate.json').read_text(encoding='utf-8'))
    write_json(destination/'independent_audit.json',result)
    train=Path(state['stages']['sft_train']['run'])
    logs=[json.loads(t) for t in (train/'train_metrics.jsonl').read_text(encoding='utf-8').splitlines()]
    before_loss=json.loads((train/'validation_before.json').read_text(encoding='utf-8'))['before_validation_loss']
    after_loss=json.loads((train/'validation_after.json').read_text(encoding='utf-8'))['after_validation_loss']
    training=result['training'];resources=training['resources']['training']
    last_epoch=next((r['epoch'] for r in reversed(logs) if 'epoch' in r),None)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
    for key,label in [('loss','training'),('eval_loss','internal monitor')]:
        values=[(r['step'],r[key]) for r in logs if key in r]
        if values:axes[0].plot(*zip(*values),marker='o',label=label)
    axes[0].set(xlabel='Actual optimizer step',ylabel='Teacher-forced loss');axes[0].legend()
    labels=['Original statistics','GSM','Exact statistics']
    sources=['statreason_synthetic','openai/gsm8k','statreason/exact-curriculum-v1']
    for offset,(arm,label) in enumerate([('base_eval','Base numeric diagnostic'),('sft_eval','SFT numeric diagnostic')]):
        axes[1].bar([i+(offset-.5)*.35 for i in range(3)],
                    [result['arms'][arm]['by_source'][s]['numeric_correct']/result['arms'][arm]['by_source'][s]['questions'] for s in sources],
                    width=.35,label=label)
    axes[1].set(xticks=range(3),xticklabels=labels,ylabel='Same-tolerance numeric diagnostic',ylim=(0,1))
    axes[1].legend(fontsize=8);fig.suptitle(f"Real {training['actual_steps']}-step Math SFT: strict FINAL_ANSWER scores are all zero")
    fig.savefig(destination/'sft_diagnostics.png',dpi=160);plt.close(fig)
    lines=['# Math-1.5B：SFT独立核验','',
           f"136条真实回答重新判题一致。实际{training['actual_steps']}步、内部loss选中{training['selected_checkpoint_step']}步、{training['changed_lora_tensors']}个LoRA张量更新及逐位重载通过，评测adapter与导出权重哈希一致。",'',
           '| 模型 | 严格/68 | 数值诊断/68 | 原统计数值/28 | GSM数值/12 | 新统计数值/28 | 格式率 | 截断 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for arm,label in [('base_eval','Base'),('sft_eval','SFT')]:
        a=result['arms'][arm];b=a['by_source']
        lines.append(f"| {label} | {a['strict_correct']:g} | {a['numeric_correct']} | {b[sources[0]]['numeric_correct']} | {b[sources[1]]['numeric_correct']} | {b[sources[2]]['numeric_correct']} | {a['format_valid_rate']:.2%} | {a['truncation_rate']:.2%} |")
    lines+=['',f"训练约{resources['training_seconds']:.2f}秒，峰值allocated约{resources['peak_allocated_bytes']/2**30:.2f} GiB。内部teacher-forcing loss从{before_loss:.4f}降至{after_loss:.4f}；记录的训练epoch为{last_epoch}。",'',
            '全部回答都缺少FINAL_ANSWER标记，主要沿用boxed协议。严格0分不能解释成数值解题能力为0；反过来，独立数值诊断也不能替代严格奖励或作为SFT能力提升证据。',
            '原统计数值从15/28到14/28，GSM从6/12到8/12，简单统计从24/28到25/28；小样本变化不足以支持稳定数学能力提升。','',
            '预注册关卡保持do_not_start_RL，不调整阈值、不放宽判题、不覆盖旧日志。下一步只做内部监控题上的短程adapter/格式诊断，不启动RL或扩大SFT预算。','',
            '![真实SFT诊断](sft_diagnostics.png)','',
            '数值诊断仅接受唯一末尾标量，遵守同一容差和截断拒绝；它可能保守拒绝盒后单位等输出，不从全文搜索标准答案。原始数据与逐来源/任务计数见independent_audit.json。']
    (destination/'analysis_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write_json(report/'latest_analysis.json',{'directory':str(destination.relative_to(ROOT))})
    print(json.dumps({'directory':str(destination),'strict_scores':[result['arms'][a]['strict_correct'] for a in ('base_eval','sft_eval')],
                      'numeric_diagnostics':[result['arms'][a]['numeric_correct'] for a in ('base_eval','sft_eval')],'gate':'do_not_start_RL'},ensure_ascii=False))


if __name__=='__main__':main()
