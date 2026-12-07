"""CPU-only phases 01-04: audit retained evidence and export training diagnostics."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import importlib.metadata as metadata
import inspect
import json
from pathlib import Path
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET

from _bootstrap import PROJECT_ROOT
from src.data.quality import audit_statistics
from src.data.schema import validate_records
from src.data.storage import read_jsonl
from src.evaluation.ablation_analysis import audit_and_analyze
from src.evaluation.answer_diagnostics_v2 import diagnose_answer_v2
from src.evaluation.training_diagnostics import METRIC_DEFINITIONS, collect_training_diagnostics
from src.rewards.numeric import verify_completion
from src.training.dapo_mechanisms import overlong_penalty, validate_ablation
from src.training.group_rewards import relative_advantages
from src.utils.artifacts import file_sha256, utc_now, write_json
from src.utils.config import load_config


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def pct(value):
    return f'{value * 100:.2f}%'


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def test_results(paths):
    result = []
    for path in paths:
        if not path.is_file():
            result.append({'file': str(path), 'status': 'not_run'}); continue
        suites = ET.parse(path).getroot().iter('testsuite')
        totals = {k: 0 for k in ['tests', 'failures', 'errors', 'skipped']}
        for suite in suites:
            for k in totals:
                totals[k] += int(suite.attrib.get(k, 0))
        if totals['failures'] or totals['errors']:
            raise ValueError(f'CPU tests failed: {path}')
        result.append({'file': str(path), 'status': 'passed', **totals})
    return result


def audit_data(root):
    result = {}; statistics = []
    for name in ['statistics_full', 'gsm8k']:
        folder = root / 'data/processed/statreason-v1' / name
        manifest = read(folder / 'manifest.json')
        for filename, expected in manifest['file_sha256'].items():
            if file_sha256(folder / filename) != expected:
                raise ValueError(f'dataset changed: {folder / filename}')
        rows = [r for filename in manifest['file_sha256'] if filename.endswith('.jsonl')
                for r in read_jsonl(folder / filename)]
        result[name] = validate_records(rows)
        if any(result[name][key] for key in ['duplicate_question_rows', 'cross_split_question_overlap', 'cross_split_family_overlap']):
            raise ValueError('dataset isolation audit failed')
        result[name]['file_sha256'] = manifest['file_sha256']
        if name == 'statistics_full':
            statistics = rows
    result['statistics_gold_audit'] = audit_statistics(statistics)
    if any(result['statistics_gold_audit'][key] for key in ['independent_recompute_failures', 'reference_completion_failures']):
        raise ValueError('independent statistics answer audit failed')
    result['tolerances'] = {name: sorted({str(r[name]) for r in statistics})
                            for name in ['absolute_tolerance', 'relative_tolerance']}
    return result


def audit_sft(root, training):
    from transformers import AutoTokenizer
    from src.models.prompts import build_messages
    from src.models.snapshot import resolve_snapshot
    from src.training.sft_data import prepare_sft_data
    adapter = root / training['common_config']['initialization']['sft_adapter']
    run = adapter.parent
    config = load_config(run / 'resolved_config.yaml')
    snapshot = resolve_snapshot(config['model'])
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot.path), local_files_only=True,
                                             trust_remote_code=False, padding_side='left')
    _, _, selection, audits = prepare_sft_data(tokenizer, root / config['paths']['dataset_release'],
                                             config['sft'], config['reproducibility']['seed'])
    if selection != read(run / 'data_selection.json') or audits != read_jsonl(run / 'label_audit.jsonl'):
        raise ValueError('SFT selection or assistant mask encoding changed')
    old = read(root / 'reports/capability_round1/existing_diagnosis.json')
    historical = {}
    template_rows = 0
    for name in ['Base', 'SFT', 'GRPO']:
        rows = read_jsonl(root / old[name]['prediction_file'])
        for row in rows:
            if verify_completion(row['completion'], row, truncated=row['truncated']).to_dict() != row['verification']:
                raise ValueError('historical strict verifier disagreement')
            prompt = tokenizer.apply_chat_template(build_messages(row), tokenize=False,
                                                   add_generation_prompt=True, enable_thinking=False)
            if prompt != row['prompt_text']:
                raise ValueError('historical chat template mismatch')
            template_rows += 1
        historical[name] = {'n': len(rows), 'correct': sum(r['verification']['strict_correct'] for r in rows),
                            'format_valid': sum(r['verification']['format_valid'] for r in rows),
                            'parse_failure': sum(not r['verification']['parse_success'] for r in rows),
                            'truncated': sum(r['truncated'] for r in rows),
                            'prediction_sha256': file_sha256(root / old[name]['prediction_file'])}
    return {'adapter': adapter.relative_to(root).as_posix(),
            'sha256': file_sha256(adapter / 'adapter_model.safetensors'),
            'label_rows_reencoded': len(audits), 'prompt_mask_failures': sum(not a['prompt_fully_masked'] for a in audits),
            'selection_matches_saved': True, 'historical_prompt_rows_checked': template_rows,
            'mixture': selection['sft']['selected_by_source'],
            'full_run_supervised_tokens': selection['sft']['total_selected_supervised_tokens'],
            'historical_predictions': historical, 'reload_evidence': read(run / 'reload_verification.json'),
            'update_evidence': {'changed_tensors': read(run / 'parameter_updates.json')['changed_tensor_count']},
            'scope': 'CPU encoding/hash checks now; parameter update and GPU reload evidence retained from actual prior runs'}


def audit_candidates(root):
    saved = read(root / 'reports/capability_round1/round_results.json')
    result = []
    for arm, old in saved['metrics'].items():
        path = root / 'outputs/capability_round1' / arm / 'evaluation_predictions.jsonl'
        if file_sha256(path) != saved['source_prediction_file_sha256'][arm]:
            raise ValueError('candidate prediction file changed')
        rows = read_jsonl(path)
        diagnostics = [diagnose_answer_v2(r['completion'], r, truncated=r['truncated'],
                                         thinking=r['enable_thinking']) for r in rows]
        if any(d['strict'] != r['verification'] for d, r in zip(diagnostics, rows, strict=True)):
            raise ValueError('candidate strict parser disagreement')
        numeric = sum(d['numeric_correct_at_same_tolerance'] for d in diagnostics)
        if numeric != old['posthoc_numeric_v2_correct']:
            raise ValueError('candidate diagnostic score changed')
        result.append({'arm': arm, 'n': len(rows), 'strict': sum(r['verification']['strict_correct'] for r in rows),
                       'diagnostic_numeric': numeric,
                       'statistics_numeric': sum(d['numeric_correct_at_same_tolerance'] for d, r in zip(diagnostics, rows, strict=True)
                                                 if r['source'] == 'statreason_synthetic'),
                       'format_rate': sum(r['verification']['format_valid'] for r in rows)/len(rows),
                       'truncation_rate': sum(r['truncated'] for r in rows)/len(rows),
                       'mean_tokens': sum(r['generated_token_count'] for r in rows)/len(rows),
                       'seconds': sum(r['generation_seconds'] for r in rows),
                       'peak_allocated_bytes': max(r['peak_allocated_bytes'] for r in rows),
                       'generation': {field: rows[0]['generation_config'][field] for field in
                                      ['max_new_tokens', 'do_sample', 'temperature', 'top_p', 'top_k', 'min_p']},
                       'thinking': rows[0]['enable_thinking'], 'model_revision': rows[0]['model_revision'],
                       'source_sha256': file_sha256(path)})
    return result


def audit_rl_rewards(root, training):
    records = {r['id']: r for name in ['gsm8k', 'statistics_full']
               for r in read_jsonl(root / training['common_config']['paths']['dataset_release'] / name / 'rl.jsonl')}
    count = 0
    for row in training['rows'].values():
        run = root / row['run']; config = read(run / 'training_identity.json')['config']
        for rollout in read_jsonl(run / 'rollout_groups.jsonl'):
            completions = rollout['completions']
            expected = relative_advantages([c['reward'] for c in completions])['advantages']
            for c, advantage in zip(completions, expected, strict=True):
                if verify_completion(c['completion'], records[c['id']], truncated=c['verification']['truncated']).to_dict() != c['verification']:
                    raise ValueError('RL raw reward verification changed')
                settings = config['mechanisms']['overlong']
                penalty = overlong_penalty(len(c['completion_ids']), settings['soft_length'],
                                          config['trainer']['max_completion_length'], settings['penalty_coefficient']) if settings['enabled'] else 0.
                if (c['accuracy_reward'] != float(c['verification']['strict_correct']) or c['format_reward'] != 0.
                        or c['length_penalty'] != penalty or c['reward'] != c['accuracy_reward'] + penalty
                        or abs(c['advantage']-advantage) > 1e-5):
                    raise ValueError('reward shaping or relative advantage mismatch')
                count += 1
    return {'completions_regraded': count, 'reward_and_advantage_mismatches': 0}


def gpu_metadata():
    """Query compatibility metadata, without allocating a model or running training."""
    import torch
    result = {'torch_cuda_build': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),
              'metadata_only_no_model_or_training': True}
    if result['cuda_available']:
        result.update(gpu=torch.cuda.get_device_name(0), compute_capability=torch.cuda.get_device_capability(0),
                      bf16_supported=torch.cuda.is_bf16_supported(), compiled_arches=torch.cuda.get_arch_list())
    try:
        output = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total',
                                 '--format=csv,noheader'], capture_output=True, text=True, timeout=5)
        result['driver_query'] = output.stdout.strip() if output.returncode == 0 else 'unavailable'
    except (FileNotFoundError, subprocess.TimeoutExpired):
        result['driver_query'] = 'unavailable'
    return result


def render_reports(root, audit, diagnostics):
    reports = root / 'reports'
    def save(name, lines):
        (reports / name).write_text('\n'.join(lines)+'\n', encoding='utf-8')
    evidence = 'optimization_round1/latest_audit.json'
    header = [f"审查时间：{audit['at_utc']}；审查ID：{audit['audit_id']}。本轮没有模型生成或GPU训练；原始历史运行保留。完整证据：[latest_audit.json]("+evidence+').', '']
    states = [
        ('数据与验证器', '已实现并经真实训练/评测验证', 'src/data、src/rewards/numeric.py；本轮数据/判题复算'),
        ('SFT与LoRA', '已实现并经真实300步SFT验证', '原SFT运行；本轮重新编码标签及检查adapter哈希'),
        ('Vanilla GRPO', '已实现并经真实100步E0验证', audit['fresh']['training']['rows']['E0']['run']),
        ('Clip-Higher', '已实现并经真实100步E1验证；触发稀少', 'policy_audit.jsonl与CPU梯度测试'),
        ('Dynamic Sampling', '已实现并经E2/E4真实训练验证；E2只30步', 'sampling_audit.jsonl与优化输入对应记录'),
        ('Token-level Loss', '已实现并经真实100步E3验证', '独立公式、安装版TRL累积梯度测试'),
        ('Overlong Shaping', '已在100步E4组合中真实执行', '53个接受回答触发；缺少独立E5正式实验'),
        ('模型对照', '三模型开发推理已运行；较大模型训练未验证', 'outputs/capability_round1，12组各40题'),
        ('日志、图表、统计', '已实现并从真实日志生成', 'reports/ablation_round1及本轮步骤/题组CSV'),
        ('pass@8/多种子', '尚未开展', '不得将G=4训练采样称为pass@8评测'),
    ]
    lines = ['# 当前项目审查', ''] + header + ['## 核心模块状态', '', '| 模块 | 结论 | 证据 |', '|---|---|---|']
    lines += [f'| {a} | {b} | {c} |' for a,b,c in states]
    lines += ['', '## 环境与工程状态', '', f"Python：{audit['python']}。包版本：`{audit['versions']}`。", '',
              f"Git提交：{audit['git_commit']}。开始时已有的README、依赖、忽略规则及报告脚本修改已保留，本轮未提交或推送。", '',
              f"当前GPU兼容性元数据：`{audit['gpu_metadata']}`。这只是设备/驱动查询；真正的目标模型训练兼容性依据是保留的GPU运行证据。", '',
              f"TRL官方v0.23.1源码对照记录：{len(audit['official_source_reference'])}个文件；详见optimization_round1/official_trl_source_check.json（缺记录时不声称已对照）。默认loss_type=dapo、beta=0；本项目E0明确指定grpo、group缩放、beta=.04、对称epsilon=.2，不能套用默认值命名Vanilla。", '',
              '## 真实评测结果', '', '| 模型 | 严格正确/400 | 格式有效 | 解析失败 | 截断 |', '|---|---:|---:|---:|---:|']
    for name in ['Base','SFT','E0_step100','E1_step100','E2_step30','E3_step100','E4_step100']:
        m=audit['fresh']['metrics'][name]
        lines.append(f"| {name} | {m['strict_correct_count']} | {pct(m['format_valid_rate'])} | {pct(m['parse_failure_rate'])} | {pct(m['truncation_rate'])} |")
    lines += ['', f"本轮重新严格判题{audit['fresh']['prediction_count']}条回答，核对{audit['rl_reward_audit']['completions_regraded']}条RL采样回答。旧100题开发结果如下，源文件哈希保存在审查JSON中。", '',
              '| 旧开发模型 | 严格正确/100 | 格式有效/100 | 解析失败/100 | 截断/100 |', '|---|---:|---:|---:|---:|']
    for name,row in audit['sft']['historical_predictions'].items():
        lines.append(f"| {name} | {row['correct']} | {row['format_valid']} | {row['parse_failure']} | {row['truncated']} |")
    lines += ['', '旧100题与最终400题为不同题组，不能把2/100与9/400当作同一实验冲突。', '',
              '## 问题、差异与复用决策', '',
              '- 2026-11-17早期审查写“正式消融未运行”，其时间早于后续430次更新；属于历史快照，不能覆盖当前事实。',
              '- 候选报告选择Math-1.5B进入短SFT候选门，不代表正式RL主模型已切换。当前复现基线仍是有训练证据的Qwen3-0.6B。',
              '- 本地8GB上已具备机制分析基础；统计迁移弱、E2提前停止、单种子和缺少pass@8仍是限制。',
              '- 不重复训练已通过的E0–E4，不修改已使用的最终400题或用其继续调参。E5、多种子、较大模型训练须先有明确假设与独立开发/测试计划。', '',
              '## 五组准备状态', '', 'E0/E1/E3/E4：100步已完成；E2：30步停止的真实结果保留。配置、同一SFT、RL指纹和逐题评测已具备。它们不是只存在配置的待运行算法。']
    save('current_project_audit.md', lines)

    lines = ['# 正式基线与数据审查', ''] + header + ['## 固定主模型与初始化', '',
             '主模型选择用于复用与机制控制，不是宣称它在三模型中数学能力最佳；不依据最终400题选择模型。', '',
             f"模型：Qwen/Qwen3-0.6B，revision=c1899de289a04d12100db370d81485cdf75e47ca。SFT：`{audit['sft']['adapter']}`，SHA256=`{audit['sft']['sha256']}`。SFT运行300步，按验证loss导出第150步；全程监督Token为{audit['sft']['full_run_supervised_tokens']}，不能都算作第150步的暴露量。", '',
             '选择依据：已有可用SFT，E0原始有效组19/50，单卡真实训练及重载通过；不需要未经假设的新SFT周期。Math-1.5B可作为后续领域/格式训练候选，其LoRA/RL显存尚未实测；1.7B同样不能由推理显存推出训练可行。', '',
             '## 原始三模型与生成配置开发对照', '',
             '以下12组使用同一40题开发面板。strict执行统一FINAL_ANSWER规则；numeric为唯一末尾答案/boxed的同容差诊断，不是训练奖励。不同提示、预算、采样方式的native组属于实用配置比较，不是纯模型效应。', '',
             '| 配置名称 | strict/40 | 诊断数值/40 | 统计诊断/28 | 格式 | 截断 | 平均Token | 生成秒数 | 返回Token/s | 峰值allocated GiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in audit['candidates']:
        lines.append(f"| {r['arm']} | {r['strict']} | {r['diagnostic_numeric']} | {r['statistics_numeric']} | {pct(r['format_rate'])} | {pct(r['truncation_rate'])} | {r['mean_tokens']:.1f} | {r['seconds']:.2f} | {r['mean_tokens']*r['n']/r['seconds']:.2f} | {r['peak_allocated_bytes']/2**30:.2f} |")
    lines += ['', '吞吐按保存的返回Token数/生成秒数计算，不含模型加载或未返回的生成成本。每组具体采样参数、Thinking开关和revision保存于本轮audit.json的candidates字段；原始prompt和模型模板身份保留在对应开发预测目录。greedy组的temperature/top-k字段不代表实际随机采样。', '',
              'Math原生提示输出boxed，严格格式0/40不能解释为数学能力0；其1024 greedy诊断为17/40、统计9/28。Qwen3-1.7B Thinking2048为19/40，但截断37.5%。匹配512 Token的Non-thinking可比较1.7B与Math-common，但仍要分别报告严格与诊断口径。', '',
              '## 数据与容差', '', f"本轮完整划分复查：`{ {k:v['by_split'] for k,v in audit['data'].items() if k in ['statistics_full','gsm8k']} }`。", '',
              f"统计标准答案独立复算{audit['data']['statistics_gold_audit']['records_checked']}条，失败0。绝对/相对容差取值：`{audit['data']['tolerances']}`。判据为abs(pred-gold) ≤ max(atol, rtol×abs(gold))，不放宽容差。", '',
              'v1统计题按模板族分组，划分内去重与跨划分题面/族隔离检查通过；GSM按题目ID分组。共享数学技能与历史扩展模板相关性仍存在，不能声称完全结构OOD。旧100题及40题为开发集，最终400题已消费；未来模型/超参选择不得再利用这400题。', '',
              'RL池400题=GSM300+统计100；SFT=GSM1000+统计200。所有五组使用同一RL选择指纹，禁止从最终题筛RL数据。', '',
              '## 统一配置', '',
              '训练：官方Non-thinking模板，128 Token，T=.7、top_p=1、top_k=0、min_p=0，G=4、复用2次、LR=1e-5、微批1/累积4；LoRA r8/alpha16/q-k-v-o，beta=.04。E0为grpo损失。', '',
              '最终评测：同一400题，官方Non-thinking，256 Token，T=.7、top_p=1、top_k=0、min_p=0、batch4、每题一次采样。GSM来自官方train-reserved，不是官方test。完整冻结协议在本地outputs/ablation_evaluation_round1/frozen_plan.json。', '',
              '统一验证器支持受限整数、小数、分数、百分数（语义允许）、科学计数；拒绝多最终答案、冲突、NaN/Inf、非法表达式与截断奖励。boxed仅作诊断。格式奖励没有混入E0–E4，E4仅增加显式长度惩罚。']
    save('baseline_and_data_audit.md', lines)

    lines = ['# Vanilla GRPO基线验证', ''] + header + ['## 数学与源码对应', '',
             '| 环节 | 实现及验证 |', '|---|---|',
             '| Rollout和边界 | grpo_trainer.py：仅completion判题，保留EOS/有效Token；正式G=4 |',
             '| 相对优势 | group_rewards.relative_advantages；样本标准差ddof=1，epsilon=1e-4；零方差优势为0 |',
             '| 概率与比率 | 缓存旧策略两次复用，独立冻结SFT作KL参考；当前/旧/参考同温度概率 |',
             '| 损失 | grpo_math.grpo_objective独立参考；E0回答归一化，对称[.8,1.2]裁剪；明确beta=.04 |',
             '| Mask和累积 | EOS计入，padding排除；Token损失共用整优化步分母；实际安装版TRL梯度测试 |',
             '| 参数与恢复 | LoRA真实delta/哈希、Base冻结、adapter重载；Vanilla20→24与E4的2→4同机恢复证据 |', '',
             '零优势只表示正确性相对信号为0；KL与Adam动量仍可能改变参数。Dynamic Sampling预算耗尽在optimizer调用之前停止，不用零loss假装跳过更新。', '',
             '## 本轮CPU测试', '',
             'tests/test_numeric_verifier.py、test_grpo.py、test_dapo_mechanisms.py、test_sft.py等覆盖解析、均值/优势、零方差、比率/符号裁剪、padding、Token聚合、真实微型LoRA CPU反传和更新。新增diagnostic测试覆盖条件裁剪分母、末尾补采成本及真实优化输入对齐。测试构造数据不作为模型实验结果。', '']
    lines += ['| 本轮测试记录 | 测试数 | 失败/错误 | 状态 |', '|---|---:|---:|---|']
    for result in audit['tests']:
        lines.append(f"| {Path(result['file']).name} | {result.get('tests', '未运行')} | {result.get('failures', '-')}/{result.get('errors', '-')} | {result['status']} |")
    lines += ['', '## 真实训练证据（复用原运行，本轮不重跑GPU）', '',
              '| 组 | 实际步数 | 变化LoRA张量 | 独立loss最大差 | adapter/探针重载 |', '|---|---:|---:|---:|---|']
    for k,r in audit['fresh']['training']['rows'].items():
        lines.append(f"| {k} | {r['optimizer_steps']} | {r['changed_lora_tensors']} | {r['max_independent_loss_error']} | {r['reload']['adapter_weights_exact_match']}/{r['reload']['probe_logits_exact_match']} |")
    lines += ['', f"本轮RL回答/优势审查：`{audit['rl_reward_audit']}`。SFT重新编码{audit['sft']['label_rows_reencoded']}条训练/验证标签审计记录，mask失败{audit['sft']['prompt_mask_failures']}，历史300条prompt一致。", '',
              '原有E0–E4各4步GPU冒烟与正式运行均已留档；不为本轮验收重复冒烟，也不把4步结果当性能结论。具体五组参数及手动命令见训练诊断报告末尾。']
    save('grpo_baseline_validation.md', lines)
    render_diagnostics(root, audit, diagnostics, header)


def render_diagnostics(root, audit, diagnostics, header):
    lines = ['# GRPO训练稳定性诊断', ''] + header + ['## 采集与分母', '',
             '复用现有rollout_groups、sampling_audit、policy_audit、train_metrics和resource_metrics；新增离线joining模块src/evaluation/training_diagnostics.py，不改变训练器、奖励、原始日志或旧检查点。', '',
             '有效组分别报告：全部尝试中的原始二元奖励混合组、实际进入优化的原始混合组、长度整形后非零标准差组。生成成本按尝试计一次；训练Token按每次反传计曝光，包含旧rollout复用，不能称为新生成Token。', '',
             '| 指标 | 口径 |', '|---|---|']
    lines += [f'| {k} | {v} |' for k,v in METRIC_DEFINITIONS.items()]
    lines += ['', '## 真实奖励组与成本', '', '| 组 | 尝试 | 全对 | 全错 | 原始有效 | 接受后原始有效 | 整形后有效 | 生成Token | 训练Token曝光 | 停止尾部Token |', '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for key,d in diagnostics.items():
        s=d['summary'];lines.append(f"| {key} | {s['attempts']} | {s['all_correct_groups']} | {s['all_wrong_groups']} | {pct(s['raw_effective_rate'])} | {pct(s['accepted_raw_effective_rate'])} | {pct(s['accepted_shaped_effective_rate'])} | {s['generated_tokens']} | {s['training_token_exposures']} | {s['untrained_tail_tokens']} |")
    lines += ['', 'E2停止尾部没有对应的新优化步，其Token与耗时保留在采样记录和全程资源中，不伪造第31步，也不将尾部成本静默丢弃。', '']
    lines += ['', '## 首末窗口：描述性变化', '', '每组取最前/最后20%更新；E0/E1/E3/E4各20步，E2各6步。同组回答复用两次，问题与接受分布会变化，以下不是独立测试或坍塌判据。', '',
              '| 组 | 原始熵 首→末 | 原始奖励 首→末 | 长度 首→末 | KL 首→末 | 比率整体接近1的更新 |', '|---|---:|---:|---:|---:|---:|']
    for key,d in diagnostics.items():
        s=d['summary']; w=s['windows']
        val=lambda f:f"{w[f]['first']:.4f}→{w[f]['last']:.4f}"
        lines.append(f"| {key} | {val('policy_entropy_raw')} | {val('raw_reward')} | {val('mean_length')} | {val('kl')} | {s['ratio_near_one_updates']}/{s['optimizer_steps']} |")
    lines += ['', '## 裁剪分母与长度的实际读数', '',
              '| 组 | 上侧有效/全部Token | 下侧有效/全部Token | 裁剪/正优势Token | 裁剪/负优势Token | 最大回答Token |',
              '|---|---:|---:|---:|---:|---:|']
    for key,d in diagnostics.items():
        s=d['summary']; row=audit['fresh']['training']['rows'][key]
        rate=lambda v: '未定义' if v is None else f'{v*100:.4f}%'
        lines.append(f"| {key} | {rate(row['upper_effective_clip_rate'])} | {rate(row['lower_effective_clip_rate'])} | {rate(s['positive_conditional_clip'])} | {rate(s['negative_conditional_clip'])} | {max(p['maximum_length'] for p in d['updates'])} |")
    lines += ['', '## 失败模式核查', '', '| 现象 | 是否观察到、证据与解释 | 是否需要新增实验 |', '|---|---|---|',
              '| 持续熵下降/熵坍塌 | E0/E1/E3/E4末窗口熵较低，E2较高；曲线有问题组成与筛选偏差，不能据此证实持续坍塌 | 若研究探索，另设固定开发探针与多种子；本轮不追加 |',
              '| 奖励下降 | E0/E1/E3末窗口较高，E2/E4相同；局部波动不等于持续奖励退化 | 无需为制造退化增加训练 |',
              '| 全错组过多 | E0 26/50，E2 41/62；E2最后9组为8全错+1全对，导致补采停止 | 若改变补采策略，应新版本和开发集；保留本次失败 |',
              '| 全对组过多 | E0 5/50、E4 17/139；存在但不是唯一主因 | 不单凭全对率调整最终评测 |',
              '| 有效组不足 | 原始24.19%–44%；E2/E4筛选后100%是接受规则保证，并付出额外生成 | 可研究严格等Token预算，不称采样成本降低 |',
              '| 重要性比率接近1 | E0 51/100步全Token比率偏差<1e-5，E4 50/100；新rollout初次更新比率应接近1，第二次才积累偏移 | 复用次数/LR仅在明确假设下研究 |',
              '| 裁剪几乎不触发 | E0上侧有效裁剪约0.0217%、E1约0.0096%，不是完全0；不能宣称Clip-Higher缓解坍塌 | 不为触发裁剪不合理增大学习率 |',
              '| 输出长度持续增长 | 五组末窗口平均长度均低于首窗口；未观察到持续增长证据 | 当前无需加长训练来制造长度曲线 |',
              '| Thinking截断 | 旧192 Token冒烟8/8截断；40题开发0.6B Thinking1024为25/40、2048为11/40 | 不用短预算Thinking作主要能力结论 |',
              '| loss异常/NaN/Inf | 本轮逐步数值检查与独立目标核对通过；E0首步0梯度符合全错组且参考相同，不是实现失败 | 若新运行有异常再定位，不重复已通过闭环 |',
              '| 训练正确率涨但验证不涨 | 日志奖励不是固定训练集准确率，且缺少同步在线验证曲线；400题只用于冻结终点评测，不能由此作因果断言 | 下一轮另建固定开发验证，避免复用最终400题 |', '',
              '## 诊断图表', '', '以下链接均为真实原始日志生成的已有图，不再重复绘图；本轮另导出步骤CSV和题组CSV供分层查看。', '']
    for name in ['01_reward','02_entropy','03_effective_groups','04_clip_higher','05_length_truncation','08_generation_cost','10_kl_gradient_ratio']:
        lines += [f'![{name}](ablation_round1/figures/{name}.png)', '']
    lines += ['## 后续需要采集的内容', '',
              '现有要求中的奖励、loss、KL、三种熵、梯度、LR、比率极值、正负优势条件裁剪、长度、截断、成本、每步耗时与显存均可读取。尚缺固定探针熵、在线固定开发集准确率、全局比率均值/分位数及多种子波动；不能把逐微批分位数平均冒充全局分位数。它们是下一轮有明确假设时的采集项，不影响本轮真实日志的现有机制分析。', '',
              '## E0–E4配置与手动复现命令', '',
              f"共同初始化：`{audit['sft']['adapter']}`，哈希`{audit['sft']['sha256']}`；同一400题RL池、G=4、两次复用、128 Token、LR=1e-5、beta=.04、LoRA r8。", '',
              '| 组 | 配置 | 变化 | 已有步骤/生成Token/峰值allocated | 历史训练秒数 |', '|---|---|---|---|---:|']
    changes={'E0':'回答归一化、对称裁剪.2','E1':'仅epsilon_high=.28','E2':'仅有界在线补采','E3':'仅全局Token聚合','E4':'四项机制组合，soft96/max128长度惩罚'}
    for key,row in audit['fresh']['training']['rows'].items():
        lines.append(f"| {key} | configs/ablations/{key}_100.yaml | {changes[key]} | {row['optimizer_steps']}步 / {row['total_generated_tokens']} / {row['peak_allocated_bytes']/2**30:.2f} GiB | {row['training_seconds']:.2f} |")
    lines += ['', '本机RTX 5060 Laptop 8GB已经实测支持上述配置；显存allocated不含桌面占用，reserved峰值最高约3.24 GiB。耗时及吞吐是历史观测，不承诺新运行速度。不需要云GPU或付费资源。E5仅有独立长度机制配置与单元测试，没有正式独立训练结果。', '',
              '**当前无需重跑E0–E4。** 以下命令是明确选择重新实验时的训练入口，每条会产生独立run_id，不覆盖旧检查点。新一轮需先固定独立开发/最终评测计划并修改实验版本名称，不能用既有最终400题调参。', '', '```powershell',
              'Set-Location "D:\\PythonProjects\\StatReason-RL"',
              '.\\.venv\\Scripts\\python.exe scripts/24_run_ablations.py --status']
    for key in changes:
        lines.append(f'.\\.venv\\Scripts\\python.exe scripts/07_train_grpo.py --config configs/ablations/{key}_100.yaml')
    lines += ['```', '',
              '安静批量入口24默认仅E3/E4；如选E0/E1/E2，E2提前停止会终止该批任务，之后单独运行E3/E4。原有E2包含未用于更新的补采尾部，严格恢复会拒绝，不能删尾记录来强行续训。', '',
              '日志与检查点：outputs/runs/<独立run_id>/下的train_metrics、policy_audit、rollout_groups、sampling_audit、resource_metrics、run_status、adapter及checkpoints。正常运行看optimizer_step增加、有限grad_norm/loss、记录生成Token；结束核对run_status的completed或真实budget_stopped/sampling_budget_stopped，不把计划100步当作实际完成。', '',
              '支持恢复的完整周期检查点使用同一代码/配置/数据/依赖身份：', '', '```powershell',
              '.\\.venv\\Scripts\\python.exe scripts/07_train_grpo.py --config configs/ablations/E0_100.yaml --resume "原运行目录"', '```', '',
              '本轮CPU复查入口：`.\\.venv\\Scripts\\python.exe scripts/28_system_audit.py`，不运行GPU，不自动执行正式训练。']
    (root/'reports/grpo_training_diagnostics.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


def main():
    sys.stdout.reconfigure(encoding='utf-8')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tests-xml', action='append', type=Path, help='Read an actual CPU pytest XML; does not execute tests')
    args=parser.parse_args(); root=PROJECT_ROOT
    destination=root/'reports/optimization_round1'; destination.mkdir(parents=True, exist_ok=True)
    audit_id='audit_'+utc_now().replace(':','').replace('-','')+'_'+uuid.uuid4().hex[:8]
    run=destination/'runs'/audit_id;run.mkdir(parents=True)
    print('1/4 复查已保存的模型回答、统计答案与真实训练证据；不启动模型。',flush=True)
    fresh=audit_and_analyze(root,audit_only=True)
    print('2/4 核对数据划分、SFT标签、三模型开发预测与RL奖励。',flush=True)
    sft=audit_sft(root,fresh['training'])
    from trl import GRPOConfig, GRPOTrainer
    fields=['loss_type','scale_rewards','beta','epsilon','epsilon_high','num_generations','num_iterations','max_completion_length','mask_truncated_completions']
    audit={'audit_id':audit_id,'at_utc':utc_now(),'python':sys.version.split()[0],
           'versions':{k:metadata.version(k) for k in ['torch','transformers','trl','peft','accelerate','numpy','scipy','pytest']},
           'git_commit':subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True).stdout.strip(),
           'installed_trl_defaults':{k:GRPOConfig.__dataclass_fields__[k].default for k in fields},
           'installed_trl_source_sha256':file_sha256(Path(inspect.getfile(GRPOTrainer))),
           'fresh':fresh,'data':audit_data(root),'sft':sft,'candidates':audit_candidates(root),
           'rl_reward_audit':audit_rl_rewards(root,fresh['training']),
           'tests':test_results(args.tests_xml or [destination/'cpu_tests.xml', destination/'diagnostic_tests.xml']),
           'gpu_work_started':False,'paid_resources_started':False,'new_training_started':False,
           'model_selection_uses_final_test':False, 'gpu_metadata':gpu_metadata(),
           'analysis_source_sha256':{rel:file_sha256(root/rel) for rel in
                                    ['scripts/28_system_audit.py','src/evaluation/training_diagnostics.py']},
           'official_source_reference':read(destination/'official_trl_source_check.json') if (destination/'official_trl_source_check.json').is_file() else []}
    experiment_configs = {}
    for key in ['E0','E1','E2','E3','E4']:
        config = load_config(root/f'configs/ablations/{key}_100.yaml')
        validate_ablation(config)
        if config != read(root/fresh['training']['rows'][key]['run']/'training_identity.json')['config']:
            raise ValueError(f'{key}: current config differs from the actual trained config')
        experiment_configs[key] = config
    print('3/4 对齐采样、微步与实际优化步，导出完整诊断。',flush=True)
    diagnostics={k:collect_training_diagnostics(root,row) for k,row in fresh['training']['rows'].items()}
    steps=[{'arm':k,**{name:value for name,value in p.items() if name!='rollout_ids'}}
           for k,d in diagnostics.items() for p in d['updates']]
    groups=[{'arm':k,**g} for k,d in diagnostics.items() for g in d['groups']]
    write_csv(run/'training_steps.csv',steps);write_csv(run/'reward_groups.csv',groups)
    write_json(run/'diagnostics.json',diagnostics);write_json(run/'metric_definitions.json',METRIC_DEFINITIONS)
    write_json(run/'audit.json',audit)
    baseline={'model':'Qwen/Qwen3-0.6B','sft':sft,'training_config':fresh['training']['common_config'],
              'resolved_experiment_configs':experiment_configs,
              'evaluation_generation':fresh['generation'],'plan_signature':fresh['plan_signature'],
              'selection_basis':'existing development and real optimization signal; final test not used for model selection'}
    write_json(run/'baseline_manifest.json',baseline)
    write_json(destination/'latest_audit.json',{'audit_id':audit_id,'run':run.relative_to(root).as_posix(),
               'optimizer_steps':sum(r['optimizer_steps'] for r in fresh['training']['rows'].values()),
               'evaluation_predictions_regraded':fresh['prediction_count'],'cpu_tests':audit['tests'],
               'new_gpu_work':False,'official_source_reference':'official_trl_source_check.json'})
    print('4/4 保存四份阶段报告；保留旧实验与已有未提交修改。',flush=True)
    render_reports(root,audit,diagnostics)
    print('审查完成：报告在reports下，完整新审查证据：'+str(run),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
