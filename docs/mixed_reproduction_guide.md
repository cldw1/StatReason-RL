# 正式混合数据实验复现与代码导航

适用版本：2026-12-05 已完成并冻结的 Qwen2.5-1.5B-Instruct 实验。主结论见 [README](../README.md) 和 [最终报告](../reports/gsm8k_reproduction/final_frozen_evaluation.md)。历史 0.6B/SFT 与单 GSM8K 先导实验见 [历史 README](../README.history.md)，不要混用实验身份或指标。

## 1. 环境与数据准备

原环境为 Windows + RTX 5060 Laptop 8GB，训练端依赖见 `requirements.lock.windows-py313-cu128.txt`，版本要求由各阶段脚本核验。原本地模型缓存为 `D:/AIModels/HuggingFace`；基础模型固定 revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`，不得为了通过历史审计而替换权重、手改哈希或删除冻结设计。

下列命令面向新环境准备或独立复现实验；已有完整本地结果的用户无需再次运行。先恢复与导出环境一致的包版本，按 [基础环境指南](training_guide.md) 安装 CUDA/PyTorch 与其余依赖。新环境的完整轨迹重建可能受硬件、依赖和历史产物限制，不保证跨机器逐位一致。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/03_prepare_data.py --statistics none --gsm8k
.\.venv\Scripts\python.exe scripts/43_reproduce_gsm8k.py prepare-model --profile pilot
```

GSM8K 数据文件必须与 `configs/gsm8k_reproduction.json` 锁定的 RL/validation 数据指纹相符。正式混合池还依赖先前 GSM8K 实验的三个真实开发题面板（用于排除此前使用过的开发题）。这些是先导结果，不是正式测试。

| 先导产物（仓库本地路径） | 原始入口或说明 |
|---|---|
| `outputs/gsm8k_reproduction/pilot/evaluation/Base/predictions.jsonl` | `43_reproduce_gsm8k.py all --profile pilot`；[先导指南](../reports/gsm8k_reproduction/runbook.md) |
| `outputs/grpo_zero_example_v1/probe/original/evaluation/Base/predictions.jsonl` | `47_grpo_zero_example.py probe`；[示例先导报告](../reports/gsm8k_reproduction/example_pilot_analysis.md) |
| `outputs/gsm8k_reward_v2_mid_v1/v1/evaluation/Base/predictions.jsonl` | `51_run_reward_v2_mid.py run` 及其前序正式/奖励先导记录；[阶段历史](../reports/gsm8k_reproduction/reference_alignment_v2.md) |

这些产物不能用空 JSONL、当前正式测试题或伪造的哈希替代。包含历史轨迹的原实验目录可直接继续；从零复现时需要按对应历史入口恢复前序实验（`49–51` 等存在各自验证依赖），或另立新版本、预先定义新的排除规则及评估协议。后一种情况不可称为对原冻结结果的逐位复现。

Math-Verify 在独立 CPU 环境运行，避免干扰训练端依赖。在 MATH 原始训练数据审计后核对该环境版本与自检结果：

```powershell
.\.venv\Scripts\python.exe scripts/53_prepare_reference_math.py prepare
.\.venv\Scripts\python.exe -m venv outputs\math_verify_env
.\outputs\math_verify_env\Scripts\python.exe -m pip install "math-verify[antlr4_13_2]==0.9.0"
.\outputs\math_verify_env\Scripts\python.exe scripts/54_audit_math_verify.py audit
```

`53` 只读取固定版本的七个 train parquet；`54` 先验证已知正/负例，再审计真实 gold 数学答案，不把符号技术错误计作答错。当前正式实验的 280 个校准 gold 全部自检通过。

## 2. 实验运行顺序

运行入口有严格前置依赖。`run` 可能耗时数小时并生成本地文件；对已有完整实验不应借运行命令删除或覆盖输出。各阶段会检查既有设计、依赖、数据、adapter 及训练记录；不符合时应查明差异，另存新实验身份。

| 顺序 | `scripts/` 下的入口 | 目的 / 输出目录（`outputs/` 下，数据池除外） |
|---|---|---|
| 1 | `55_probe_mixed_rollouts.py run` | 训练题 G=4/8、长度探针；`mixed_rollout_probe_v1` |
| 2 | `56_prepare_mixed_pool.py prepare` | 生成 5,400 题 RL 池及 106 题开发池；`data/processed/statreason-mixed-v1` |
| 3 | `57_smoke_mixed_grpo.py run` | 多题组真实 2 步冒烟；`mixed_grpo_smoke_v1` |
| 4 | `58_train_mixed_mid.py run` | 50 步共同 GRPO 父检查点；`mixed_grpo_mid_v1` |
| 5 | `59_run_mixed_dapo_budget.py run` | 等生成成本组合先导；`mixed_dapo_budget_v1` |
| 6 | `60_train_mixed_reward_v2.py run` | 单独奖励版本对照；`mixed_reward_v2_v1` |
| 7 | `61_evaluate_mixed_holdout.py run` | 用此前未使用的 53 道开发题比较候选；`mixed_holdout_v1` |
| 8 | `62_scale_mixed_grpo.py run --target 100` | GRPO100；`mixed_grpo_scaled_v1/stage100` |
| 9 | `62_scale_mixed_grpo.py run --target 200` | GRPO200；`mixed_grpo_scaled_v1/stage200` |
| 10 | `63_run_mixed_clip_higher.py run` | ClipHigher200；`mixed_clip_higher_long_v1` |
| 11 | `64_run_mixed_dynamic_sampling.py run` | Dynamic100；`mixed_dynamic_sampling_v1` |
| 12 | `65_run_mixed_token_loss.py run` | TokenLoss200；`mixed_token_loss_long_v1` |
| 13 | `66_run_mixed_full_dapo.py run` | FullDAPO100；`mixed_full_dapo_stage100_v1` |
| 14 | `67_evaluate_frozen_gsm8k.py run --suite all` | GSM8K 官方 test 子集七策略；`frozen_gsm8k_test_v1` |
| 15 | `68_evaluate_frozen_math.py run --suite all` | MATH 官方 test 子集七策略；`frozen_math_test_v1` |

各行命令均在项目根目录使用 `.\.venv\Scripts\python.exe scripts/<入口>` 执行。具体 CLI 参数以脚本 `--help` 为准。50→100/200 继续训练时需要保留共同父 checkpoint-50 中的 adapter、optimizer、scheduler、RNG 与训练状态。以上顺序反映实际开发及校验链，`59` 与 `60` 是正式长程分支选择之前的先导，不计为最终七个策略。

正式训练流程拥有共同采样、学习率、LoRA 与 KL 配方。动态分支替换全对/全错组时使用同数据域、同 MATH 难度候补；因此并非所有分支具有完全相同的实际题面或 Token 成本。合理的单机制比较应采用相同结束步数，并同时报告实际生成成本。

## 3. 核心代码阅读顺序

| 阅读目标 | 对应实现 |
|---|---|
| 数据来源、规范化与混合池 | `src/data/gsm8k.py`、`reference_competition_math.py`、`schema.py`；脚本 `53`、`56` |
| GSM8K 奖励版本与格式约束 | `src/rewards/reference_math.py`、`reference_math_v2.py` |
| 数学等价判定、隔离 CPU worker | `src/rewards/math_verify_candidate.py`、`mixed_math_bridge.py` |
| 组内优势、损失公式与兼容性 | `src/training/group_rewards.py`、`grpo_math.py`、`trl_compat.py` |
| 多题组 rollout、原生 GRPO 接入 | `src/training/gsm8k_reproduction.py`、`mixed_group_grpo.py` 的 `MixedReward` / `MixedGroupTrainer` / `merge_group_outputs` |
| 动态采样、预算、长度整形 | `src/training/dapo_mechanisms.py`、`mixed_group_dapo.py` 的 `MixedDAPOTrainer` / `ShapedMixedReward` / `ComputeBudget` |
| 等步分支与日志审计 | 脚本 `62–66`；上侧裁剪、token 分母、候选成本与长度诊断 |
| 完整评测、题级统计 | 脚本 `67–68`、`src/evaluation/storage.py`；冻结模型身份、评估面板、逐题预测及配对区间 |

原生 TRL 处理每次 G=4 生成组的相对优势、概率、优化和 checkpoint。多题聚合对 prompt 左填充、completion 右填充，保持有效 token 计数与掩码；六个问题间不混算组内均值、方差。复用两次更新期间保持旧策略概率。动态采样依据**原始**二元正确奖励筛选；即使长度惩罚造成 shaped reward 不同，也不能让原全对/全错组假装具备判题差异。

## 4. 已完成结果与原始证据

| 产物 | 作用 |
|---|---|
| `outputs/frozen_gsm8k_test_v1/results.json` | GSM8K 七策略指标、进度与配对区间 |
| `outputs/frozen_math_test_v1/results.json` | MATH 七策略、难度/题型分层指标及配对区间 |
| 两个目录下的 `frozen_policies.json`、`panel_manifest.json`、`panel.jsonl` | 模型身份、独立测试面板和来源指纹 |
| 两个目录下的 `evaluation/<policy>/predictions.jsonl` | 每题八条原始生成与验证记录 |
| `outputs/mixed_grpo_mid_v1/checkpoints/checkpoint-50/` | 各正式分支共同父检查点及恢复状态 |
| `outputs/mixed_grpo_scaled_v1/stage100/`、`stage200/` 与各分支目录 | 训练轨迹、指标、模型和实际生成成本 |
| [最终报告](../reports/gsm8k_reproduction/final_frozen_evaluation.md) | 已核验的汇总表与结论 |

仅查看现有结果，不需要启动 GPU：

```powershell
$gsm = Get-Content outputs/frozen_gsm8k_test_v1/results.json -Raw | ConvertFrom-Json
$math = Get-Content outputs/frozen_math_test_v1/results.json -Raw | ConvertFrom-Json
$gsm.all_complete
$math.all_complete
$gsm.completed | ConvertTo-Json -Depth 5
$math.completed | ConvertTo-Json -Depth 5
```

已完成状态为两个 `all_complete = true`，各含七个策略、每题八抽。若需主动运行报告审计，`67` 和 `68` 均支持 `report`，需完整冻结输入及原始预测，且会写报告；不要将它等同于只读检查，也不要在没有原始产物的新克隆中尝试绕过前置校验。

## 5. 实验冻结与发布边界

- 正式结果已截止 2026-12-05。今后如需继续算法研究，预先准备新的开发/测试方案，不能基于本轮独立测试成绩反复调参后继续宣称独立测试。
- 数据、模型权重、完整轨迹、环境、逐题预测不随 Git 发布；代码、依赖、许可证、复现文档和汇总报告可独立阅读。公开汇总不代替原始证据。
- 不移动训练入口或删除历史产物。冻结设计包含源码指纹，随意重构 `scripts/`、`src/` 会破坏原实验身份。
- 从零手写 GRPO 的独立学习不同于此工程真实训练底座。完整 DAPO-style 不等于论文全部配置；正式实验没有证实全局准确率改善或生成成本下降。
