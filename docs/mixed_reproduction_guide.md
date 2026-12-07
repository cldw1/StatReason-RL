# 项目安装、训练与复现指南

本指南覆盖环境配置、数据工程、模型初始化、奖励验证、GRPO/DAPO 训练、机制消融以及独立评估。项目概览见 [README](../README.md)，独立评估结果见 [实验报告](../reports/gsm8k_reproduction/final_frozen_evaluation.md)。

## 1. 环境与数据准备

运行环境为 Windows + RTX 5060 Laptop 8GB，训练依赖见 `requirements.lock.windows-py313-cu128.txt`。默认本地模型缓存为 `D:/AIModels/HuggingFace`，可按机器环境配置。Qwen2.5-1.5B-Instruct 固定 revision `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`；训练和评估入口核验模型与数据指纹。

下列命令面向环境准备与独立复现实验，已有完整产物无需重复运行。先安装对应 CUDA 的 PyTorch wheel，再安装锁定依赖并核验训练环境。跨机器复现不保证逐位一致。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/01_check_env.py --require-training-stack
.\.venv\Scripts\python.exe scripts/03_prepare_data.py --statistics none --gsm8k
.\.venv\Scripts\python.exe scripts/43_reproduce_gsm8k.py prepare-model --profile pilot
```

### 模型初始化与 SFT

模型加载、Tokenizer、LoRA 和 SFT 模块支持单独训练。`configs/model.yaml`、`configs/sft_local.yaml` 配置的 Qwen3-0.6B SFT 路径可用于学习监督微调、assistant-only loss 与 adapter 导出，调用如下：

```powershell
.\.venv\Scripts\python.exe scripts/03_prepare_data.py --statistics full --gsm8k
.\.venv\Scripts\python.exe scripts/05_train_sft.py --config configs/sft_local.yaml
```

如使用自训练 SFT adapter 初始化 `07_train_grpo.py` 的 RL 路径，必须在对应配置中绑定实际导出的 adapter 路径和哈希，以同一初始策略作为冻结参考。下文的混合数学 RL 实验直接使用 Qwen2.5-1.5B-Instruct，不依赖 Qwen3 的 SFT adapter，两条路径的模型和结果分别核验。

### 奖励验证与训练数据准备

GSM8K 数据文件必须与 `configs/gsm8k_reproduction.json` 锁定的 RL/validation 数据指纹相符。为确保混合训练池与开发题面板隔离，`56_prepare_mixed_pool.py` 依赖三套开发题面板的实际预测记录。它们不属于独立正式测试。

| 必需的开发面板产物（本地路径） | 生成入口 |
|---|---|
| `outputs/gsm8k_reproduction/pilot/evaluation/Base/predictions.jsonl` | `43_reproduce_gsm8k.py all --profile pilot` |
| `outputs/grpo_zero_example_v1/probe/original/evaluation/Base/predictions.jsonl` | `47_grpo_zero_example.py probe` |
| `outputs/gsm8k_reward_v2_mid_v1/v1/evaluation/Base/predictions.jsonl` | `51_run_reward_v2_mid.py run` |

按表中顺序准备输入，具体参数和校验要求可通过各入口的 `--help` 查询。这些依赖产物不能用空 JSONL、正式测试题或伪造的哈希替代。复现不同硬件或独立实验时，可另外冻结数据排除规则与评估协议，但不能将新实验视为原运行的逐位复现。

Math-Verify 在独立 CPU 环境运行，避免干扰训练端依赖。在 MATH 原始训练数据审计后核对该环境版本与自检结果：

```powershell
.\.venv\Scripts\python.exe scripts/53_prepare_reference_math.py prepare
.\.venv\Scripts\python.exe -m venv outputs\math_verify_env
.\outputs\math_verify_env\Scripts\python.exe -m pip install "math-verify[antlr4_13_2]==0.9.0"
.\outputs\math_verify_env\Scripts\python.exe scripts/54_audit_math_verify.py audit
```

`53` 只读取固定版本的七个 train parquet；`54` 先验证已知正/负例，再审计真实 gold 数学答案，不把符号技术错误计作答错。实验的 280 个校准 gold 全部自检通过。可选 reasoning-gym 数据适配器使用单独环境，依赖在 `requirements.reasoning-gym-data.txt` 中固定；它不是混合 RL 实验的数据来源。

## 2. 实验运行顺序

运行入口有严格前置依赖。`run` 可能耗时数小时并生成本地文件；完整产物可直接读取与审计。各环节检查设计、依赖、数据、adapter 和训练状态，变更配置后应使用独立实验标识。

| 顺序 | `scripts/` 下的入口 | 目的 / 输出目录（`outputs/` 下，数据池除外） |
|---|---|---|
| 1 | `55_probe_mixed_rollouts.py run` | 训练题 G=4/8、长度探针；`mixed_rollout_probe_v1` |
| 2 | `56_prepare_mixed_pool.py prepare` | 生成 5,400 题 RL 池及 106 题开发池；`data/processed/statreason-mixed-v1` |
| 3 | `57_smoke_mixed_grpo.py run` | 多题组真实 2 步冒烟；`mixed_grpo_smoke_v1` |
| 4 | `58_train_mixed_mid.py run` | 50 步共同 GRPO 父检查点；`mixed_grpo_mid_v1` |
| 5 | `59_run_mixed_dapo_budget.py run` | 等生成成本机制对照；`mixed_dapo_budget_v1` |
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

各行命令均在项目根目录使用 `.\.venv\Scripts\python.exe scripts/<入口>` 执行。具体 CLI 参数以脚本 `--help` 为准。50→100/200 继续训练需要共同父 checkpoint-50 中的 adapter、optimizer、scheduler、RNG 与训练状态。`59` 和 `60` 用于预算与奖励策略的开发集对照，不属于独立测试的七个策略。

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

## 5. 复现与实验约束

- 独立测试前冻结模型、评估规则和题面板；基于测试成绩调整训练后，应为新实验准备独立评估方案。
- 数据、模型权重、完整轨迹、环境、逐题预测不随 Git 发布；代码、依赖、许可证、复现文档和汇总报告可独立阅读。公开汇总不代替原始证据。
- 训练与评估需要可核验的源文件、数据、模型、检查点及逐题记录；公开仓库提供复现入口和汇总，不提供全部原始产物。
- 完整 DAPO-style 保留共同 KL 用于控制变量，不等于论文全部配置；实验未证实全局准确率改善或生成成本下降。
