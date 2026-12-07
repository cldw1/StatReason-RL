"""Capability gate after Math SFT; strict scores and numeric diagnostics stay separate."""
from collections import Counter
from pathlib import Path
import json

from src.data.storage import read_jsonl
from src.evaluation.pilot_report import paired_difference
from src.models.lora import validate_adapter
from src.rewards.diagnostics import diagnose_completion
from src.utils.artifacts import file_sha256, write_json


EXPECTED_SOURCES={'statreason_synthetic':28,'openai/gsm8k':12,'statreason/exact-curriculum-v1':28}
MODEL='Qwen/Qwen2.5-Math-1.5B-Instruct'
REVISION='aafeb0fc6f22cbf0eaeed126eff8be45b0360a35'


def assess_gate(before:dict,after:dict,rules:dict)->dict:
    old=before['by_source']['statreason_synthetic']
    new=after['by_source']['statreason_synthetic']
    checks={
        'original_statistics_strict':new['strict_correct']>=rules['minimum_original_statistics_strict_correct'],
        'format_valid_rate':after['format_valid_rate']>=rules['minimum_format_valid_rate'],
        'truncation_rate':after['truncation_rate']<=rules['maximum_truncation_rate'],
        'statistics_numeric_not_decreased':not rules['require_non_decreasing_statistics_numeric'] or new['numeric_correct']>=old['numeric_correct'],
    }
    return {'passed':all(checks.values()),'checks':checks,'rules':rules,
            'decision':'ready_for_RL_signal_and_memory_checks' if all(checks.values()) else 'do_not_start_RL',
            'RL_training_started':False,'formal_RL_model_replaced':False}


def summarize_math_rows(rows):
    """Regrade every completion without changing raw stored verification/rewards."""
    if len(rows)!=68 or len({r['id'] for r in rows})!=68 or Counter(r['source'] for r in rows)!=Counter(EXPECTED_SOURCES):
        raise ValueError('Expected the frozen 68-question validation composition')
    diagnosed=[]
    for row in rows:
        if row['model_name']!=MODEL or row['model_revision']!=REVISION: raise ValueError('Wrong candidate model')
        actual=row.get('effective_generation_parameters',{})
        if not row.get('effective_generation_verified') or actual.get('do_sample') is not False or actual.get('max_new_tokens')!=1024:
            raise ValueError('Math gate requires the frozen greedy 1024-token protocol')
        if actual.get('top_p')!=1 or actual.get('top_k')!=0 or row.get('enable_thinking'):
            raise ValueError('Unexpected Math generation protocol')
        diagnostic=diagnose_completion(row['completion'],row,truncated=row['truncated'])
        if diagnostic['strict']!=row['verification']: raise ValueError('Stored strict verification does not reproduce')
        diagnosed.append((row,diagnostic))
    def count(subset):
        return {'questions':len(subset),'strict_correct':sum(d['training_reward'] for r,d in subset),
                'numeric_correct':sum(d['numeric_correct'] for r,d in subset),
                'format_valid_rate':sum(d['strict']['format_valid'] for r,d in subset)/len(subset),
                'truncation_rate':sum(r['truncated'] for r,d in subset)/len(subset),
                'generated_tokens':sum(r['generated_token_count'] for r,d in subset)}
    result=count(diagnosed)
    result['by_source']={source:count([(r,d) for r,d in diagnosed if r['source']==source]) for source in EXPECTED_SOURCES}
    result['scope']='development_validation; numeric diagnostics do not change strict scores'
    return result


def render_math_sft_report(root:Path,state:dict,destination:Path):
    stages=state['stages'];before_run=Path(stages['base_eval']['run']);after_run=Path(stages['sft_eval']['run'])
    before_rows=read_jsonl(before_run/'evaluation_predictions.jsonl');after_rows=read_jsonl(after_run/'evaluation_predictions.jsonl')
    before=summarize_math_rows(before_rows);after=summarize_math_rows(after_rows)
    if [r['id'] for r in before_rows]!=[r['id'] for r in after_rows]: raise ValueError('Candidate before/after question order changed')
    for a,b in zip(before_rows,after_rows,strict=True):
        for field in ('question','answer','absolute_tolerance','relative_tolerance','prompt_text','generation_batch_size'):
            if a[field]!=b[field]: raise ValueError('Candidate comparison changed question, prompt, batch or grading')
    rules=json.loads((root/'configs/math_sft_round1/gate.json').read_text(encoding='utf-8'))
    gate=assess_gate(before,after,rules)
    paired={source:paired_difference([r for r in before_rows if source=='all' or r['source']==source],
                                    [r for r in after_rows if source=='all' or r['source']==source])
            for source in ('all',*EXPECTED_SOURCES)}
    train=Path(stages['sft_train']['run'])
    status=json.loads((train/'run_status.json').read_text(encoding='utf-8'))
    metadata=json.loads((train/'adapter/adapter_metadata.json').read_text(encoding='utf-8'))
    validate_adapter(train/'adapter',MODEL,REVISION)
    result={'scope':'Math_SFT_development_gate_not_final_benchmark','before':before,'after':after,'gate':gate,
            'paired_strict_comparisons':paired,'actual_optimizer_steps':status['optimizer_steps'],
            'selected_checkpoint_step':metadata['training_steps'],
            'selected_by':'internal_monitor_loss; external_68_not_used_for_checkpoint_selection',
            'prediction_sha256':{'before':file_sha256(before_run/'evaluation_predictions.jsonl'),
                                 'after':file_sha256(after_run/'evaluation_predictions.jsonl')}}
    write_json(destination/'results.json',result);write_json(destination/'capability_gate.json',gate)
    lines=['# Qwen2.5-Math-1.5B SFT能力关卡','',
           '同一模型、提示、greedy解码与1024 Token预算，比较训练前与SFT后。68题是开发验证，未读取旧最终400题。严格FINAL_ANSWER分数与唯一末尾boxed数值诊断分开报告。','',
           '| 检查点 | 原统计严格/28 | 原统计数值诊断/28 | GSM严格/12 | 新统计严格/28 | 全部严格/68 | 格式率 | 截断率 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for label,s in [('Base',before),('SFT',after)]:
        orig=s['by_source']['statreason_synthetic'];gsm=s['by_source']['openai/gsm8k'];easy=s['by_source']['statreason/exact-curriculum-v1']
        lines.append(f"| {label} | {orig['strict_correct']:g} | {orig['numeric_correct']} | {gsm['strict_correct']:g} | {easy['strict_correct']:g} | {s['strict_correct']:g} | {s['format_valid_rate']:.2%} | {s['truncation_rate']:.2%} |")
    lines+=['',f"实际优化{status['optimizer_steps']}步，按内部监控损失选择{metadata['training_steps']}步权重；不将计划120步替代实际执行步数。",'',
            '## 预先冻结的资格检查','']
    lines += [f'- {name}: {passed}' for name,passed in gate['checks'].items()]
    lines+=['',f"决策：{gate['decision']}。关卡通过也只允许继续做RL奖励信号和显存验证，不表示已证明SFT收益、替换正式RL模型或完成1.5B GRPO训练。",'',
            '若严格分数上升而数值诊断不升，应解释为主要改善输出协议，而非提升数学能力。配对区间仅反映该小开发题组，不覆盖训练随机性或多重比较；退化为[0,0]不能证明等价。',
            '现有0.6B随机采样/256 Token结果与本轮greedy/1024 Token协议不同，不作为纯模型规模的因果对照。']
    (destination/'sft_report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return result
