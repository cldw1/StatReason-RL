"""Regrade saved RL completions and validate the new integration evidence on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import xml.etree.ElementTree as ET

from _bootstrap import PROJECT_ROOT
from src.data.storage import read_jsonl
from src.evaluation.ablation_protocol import read
from src.rewards.diagnostics import audit_rollout_rewards, diagnose_completion, summarize_reward_groups
from src.training.trl_compat import check_trl_compatibility
from src.utils.artifacts import create_run_dir, file_sha256, write_json
from src.utils.config import load_config


def audit_saved_run(run: Path, records: dict) -> dict:
    groups=[]
    rollouts=read_jsonl(run/'rollout_groups.jsonl')
    for rollout in rollouts:
        audit_rollout_rewards(rollout,records)  # Includes exact stored strict-verification equality.
        for g in rollout['groups']:
            record=records[g['id']]
            groups.append({'task_type':record['task_type'], 'difficulty':record.get('difficulty','unannotated'),
                           'samples':[{'diagnostics':diagnose_completion(c['completion'],record,
                                      truncated=c['verification']['truncated']),
                                      'reward':c['reward'], 'length':len(c['completion_ids'])}
                                      for c in rollout['completions'] if c['id']==g['id']]})
    status=read(run/'run_status.json')
    update=read(run/'parameter_updates.json')
    reload=read(run/'reload_verification.json')
    if update['changed_tensor_count']<=0 or not all(reload[k] for k in ('adapter_weights_exact_match','probe_logits_exact_match')):
        raise ValueError('Missing real parameter update/reload evidence')
    summary=summarize_reward_groups(groups)
    resources=read(run/'resource_metrics.json')
    if summary['generated_tokens']!=resources['total_generated_tokens']:
        raise ValueError('Completion tokens do not match the returned rollout cost')
    return {'run':str(run.relative_to(PROJECT_ROOT)), 'status':status, 'reward_summary':summary,
            'changed_lora_tensors':update['changed_tensor_count'], 'reload':reload, 'resources':resources,
            'source_sha256':{name:file_sha256(run/name) for name in
                ('rollout_groups.jsonl','parameter_updates.json','run_status.json','resource_metrics.json')}}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--smoke-run',type=Path)
    parser.add_argument('--evaluation-run',type=Path)
    parser.add_argument('--tests-xml',type=Path,default=Path('reports/opensource_round1/cpu_tests.xml'))
    args=parser.parse_args()
    config=load_config(PROJECT_ROOT/'configs/integration_round1/E0_smoke.yaml')
    compatibility=check_trl_compatibility(config['trainer'])
    latest=read(PROJECT_ROOT/'reports/optimization_round1/latest_audit.json')
    prior=read(PROJECT_ROOT/latest['run']/'audit.json')
    records={}
    dataset_hashes={}
    for name in ('statistics_full','gsm8k'):
        directory=PROJECT_ROOT/config['paths']['dataset_release']/name
        expected=read(directory/'manifest.json')['file_sha256']['rl.jsonl']
        if file_sha256(directory/'rl.jsonl')!=expected:
            raise ValueError('RL source file differs from its frozen manifest')
        dataset_hashes[name]=expected
        for row in read_jsonl(directory/'rl.jsonl'):
            if row['id'] in records or row['split']!='rl': raise ValueError('Invalid RL source record')
            records[row['id']]=row
    history={key:audit_saved_run(PROJECT_ROOT/row['run'],records)
             for key,row in prior['fresh']['training']['rows'].items()}
    evidence={'scope':'opensource_round1_completion_regrade_and_compatibility',
              'trl':compatibility,'source_manifest':read(PROJECT_ROOT/'reports/opensource_round1/source_manifest.json'),
              'historical_runs':history,'historical_optimizer_steps':sum(r['status']['optimizer_steps'] for r in history.values()),
              'existing_predictions_independently_regraded':prior['fresh']['prediction_count'],
              'prior_audit_path':latest['run'], 'new_formal_training':False,
              'gym_package_status':'not_installed; isolated pinned-source install blocked by local proxy 127.0.0.1:7890 / WinError 10013',
              'final_test_used_for_tuning':False,'paid_service_started':False}
    evidence['rl_dataset_sha256']=dataset_hashes
    evidence['current_source_sha256']={name:file_sha256(PROJECT_ROOT/name) for name in
        ('scripts/29_audit_opensource_integration.py','src/training/trl_compat.py',
         'src/rewards/diagnostics.py','src/data/reasoning_gym_adapter.py',
         'src/training/rl_data.py','scripts/12_probe_rl_signal.py','src/models/inference.py')}
    suite=ET.parse(args.tests_xml).getroot()
    suites=list(suite.iter('testsuite'))
    counts={k:sum(int(s.attrib.get(k,0)) for s in suites) for k in ('tests','failures','errors','skipped')}
    if not counts['tests'] or counts['failures'] or counts['errors']:
        raise ValueError('A passing actual CPU test report is required')
    evidence['cpu_tests']={'file':str(args.tests_xml),**counts,'sha256':file_sha256(args.tests_xml)}
    if args.smoke_run:
        run=args.smoke_run.resolve()
        evidence['new_smoke']=audit_saved_run(run,records)
        logged=read_jsonl(run/'reward_diagnostics.jsonl')
        if sum(d['generated_tokens'] for d in logged)!=evidence['new_smoke']['resources']['total_generated_tokens']:
            raise ValueError('Live diagnostic log and generated tokens differ')
        evidence['new_smoke']['live_reward_diagnostic_rows']=len(logged)
    if args.evaluation_run:
        evaluation=args.evaluation_run.resolve()
        status=read(evaluation/'run_status.json')
        if status['status']!='completed': raise ValueError('Independent evaluation is not complete')
        predictions=read_jsonl(evaluation/'evaluation_predictions.jsonl')
        for row in predictions:
            if not row.get('effective_generation_verified'):
                raise ValueError('Evaluation must verify the actual generation protocol')
            for field in ('top_p','top_k','temperature','max_new_tokens'):
                if row['effective_generation_parameters'][field]!=row['generation_config'][field]:
                    raise ValueError('Evaluation protocol differs from the actual generation settings')
            if diagnose_completion(row['completion'],row,truncated=row['truncated'])['strict']!=row['verification']:
                raise ValueError('Independent evaluation regrade failed')
        evidence['independent_evaluation_smoke']={'run':str(evaluation.relative_to(PROJECT_ROOT)),
                                                  'status':status,'predictions':len(predictions),
                                                  'scope':'functional_smoke_not_performance_result',
                                                  'sha256':file_sha256(evaluation/'evaluation_predictions.jsonl')}
    destination=create_run_dir(PROJECT_ROOT/'reports/opensource_round1','audit')
    write_json(destination/'evidence.json',evidence)
    write_json(PROJECT_ROOT/'reports/opensource_round1/latest.json',{'evidence':str((destination/'evidence.json').relative_to(PROJECT_ROOT))})
    lines=['# 数据与奖励优化核验','', '本轮重新判定已有训练回答，严格奖励与存量日志逐条相同。数值诊断允许唯一末尾 boxed，容差不变，不向训练奖励返还分数。', '',
           '| 组 | 采样组 | 严格正确率 | 数值诊断正确率 | 格式率 | 截断率 | 原始有效组 | 整形后有效组 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,r in history.items():
        s=r['reward_summary']
        pct=lambda k:f'{s[k]*100:.2f}%'
        lines.append(f"| {key} | {s['groups']} | {pct('strict_accuracy')} | {pct('numeric_accuracy')} | {pct('format_valid_rate')} | {pct('truncation_rate')} | {pct('raw_effective_group_rate')} | {pct('shaped_effective_group_rate')} |")
    lines+=['', '以上分母是全部返回候选组，包含被 Dynamic Sampling 拒绝与停止前未更新的尾部；接受后100%有效并非无成本提升。按任务分层的相同指标保存在 evidence.json。历史难度标签缺失时写 unannotated，不按结果猜测难度。', '',
            '## 可选 reasoning-gym 接口', '',
            'src/data/reasoning_gym_adapter.py 已提供可复现候选流、去重后划分、原始条目保存、整数答案独立 AST 复算和严格标量 schema；rl_data.additional_releases 可读取版本化 rl/validation 文件并检查哈希与跨划分题面。', '',
            '本环境未安装 reasoning-gym。首次包源查询未找到发行版；改用独立数据环境安装固定GitHub源码时，本地代理127.0.0.1:7890连接被拒绝（WinError 10013）。失败日志在reports/opensource_round1/gym_install_attempt.log，未继续重试。适配边界通过测试，尚未运行真实包生成，不计作已集成训练成果。', '',
            '源码审查提示：basic_arithmetic 的简单分支逐次累积结果，混合多种运算符时必须核对表达式优先级。本接口选择括号分支及 +、-、*，仍逐题独立复算，答案不符直接拒绝。不同 split 不采用相邻 seed 分别生成，避免其 seed+index 重叠。', '',
            '保留 GSM8K/统计原始版本与严格判题；reasoning-gym 默认 score_answer 可能返回子串部分分数，本项目不采用该分数作为数学正确性。新增算术共享模板/技能，不声称模板外泛化。', '',
            '## 下一步', '',
            '先执行16组×8回答的训练题信号探针，比较严格/数值/格式/截断和任务层有效组；只在此训练/开发证据上决定新数据配比与长度预算。历史最终400题已消费，不再用它调参。新的 pass@8 必须实际生成8个回答；旧每题单次预测无法补算。', '',
            f"证据：{(destination/'evidence.json').relative_to(PROJECT_ROOT).as_posix()}。本轮没有新增正式SFT/GRPO/DAPO训练。"]
    (PROJECT_ROOT/'reports/data_reward_optimization.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('Evidence:',destination/'evidence.json')
    print('Historical optimizer steps:',evidence['historical_optimizer_steps'])
    print('CPU tests:',counts)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
