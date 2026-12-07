# StatReason-RL

**Qwen 数学推理模型后训练：GRPO / DAPO 复现与消融**

StatReason-RL 是一个面向数学推理任务的大语言模型后训练项目，涵盖数据构建、模型加载与 LoRA 微调、可验证奖励强化学习、算法消融、训练诊断及独立评估。针对 GRPO 中组内奖励方差退化、策略裁剪、回答长度偏差与采样成本问题，构建可控的 GRPO/DAPO 实验体系，分析不同机制对推理能力及训练效率的影响。

项目基于 Qwen 系列指令模型，在 RTX 5060 Laptop 8GB 单卡环境下实施，包含 SFT 初始化和直接基于指令模型开展 RLVR 的训练路径。独立测试实验采用 Qwen2.5-1.5B-Instruct 直接进行 GRPO/DAPO 后训练。

技术栈：Python · PyTorch · Transformers · TRL · PEFT/LoRA · Math-Verify · NumPy/SciPy。

- [安装、训练与复现指南](docs/mixed_reproduction_guide.md)
- [实验报告与统计分析](reports/gsm8k_reproduction/final_frozen_evaluation.md)

## 1. 整体架构

项目包含以下完整环节：

- 数据工程：构建参数化统计题与 GSM8K/MATH 数学数据，完成清洗、答案校验、去重及训练、开发与独立测试划分。
- 模型初始化：加载固定版本 Qwen，支持 LoRA SFT 与指令模型直接初始化 RL。
- 奖励设计：提取最终答案，使用严格数值判定或符号数学等价验证构造可验证奖励。
- 强化学习：基于 GRPO 实现多题组 Rollout、相对优势与策略更新，适配 DAPO 的四项机制。
- 训练诊断：跟踪策略熵、KL、裁剪比例、奖励方差、有效组、回复长度和生成成本，支持检查点恢复。
- 实验评估：开展受控消融，固定独立测试子集，并使用 Pass@k、难度分层及题级配对统计分析结果。

```mermaid
flowchart TD
    A[数学数据准备] --> B[训练与开发划分]
    M[Qwen 模型初始化] --> S["可选 LoRA SFT"]
    M --> C[RL 模型]
    S --> C
    B --> R[多题组 Rollout]
    C --> R
    R --> V[可验证奖励与组内优势]
    V --> T[GRPO / DAPO 策略更新]
    T --> D[训练诊断与检查点]
    D --> R
    D --> E[独立测试与消融分析]
```

## 2. 数据工程与可验证奖励

混合 RL 池由 GSM8K 官方 train 3,600 题和 MATH 官方 train 1,800 题构成，MATH 训练覆盖 Level 1–3。另设独立 106 题开发/留出池，按规范化题面去重，并排除已用于诊断的题目。测试面板独立于训练和开发，MATH Level 4–5 用于难度外推诊断。

| 模块 | 实现 |
|---|---|
| GSM8K | 提取回答末尾 `\boxed{}` 中的数值，处理格式、截断和数值容差 |
| MATH | 使用隔离 CPU 进程中的 Math-Verify 判定数学表达式等价，区分判错与验证异常 |
| RLVR | 原始奖励为 0/1；在组合分支中附加超长回复惩罚 |
| 数据隔离 | 固定数据来源、题面去重、数据指纹和独立评估面板 |

## 3. 模型微调与强化学习

LoRA SFT 模块提供监督样本构造、assistant-only 标签掩码、训练/验证损失和适配器导出；SFT 路径已在 Qwen3-0.6B 上完成真实训练验证。下表为 Qwen2.5-1.5B-Instruct 的混合数学 RL 实验配置，直接从指令模型初始化，未将其他模型的 SFT 权重混入对照。

| 配置 | 混合数学 RL 实验 |
|---|---|
| 基础模型 | Qwen/Qwen2.5-1.5B-Instruct（固定 revision） |
| LoRA | r=8，alpha=16，q/k/v/o attention 投影 |
| Rollout | 6 个独立问题 × 每题 4 个回答；采样结果复用 2 次更新 |
| 生成参数 | temperature=0.8，prompt/completion 上限均为 1024 Token |
| 优化参数 | AdamW，学习率 1e-5，KL 系数 0.04，训练种子 42 |
| 奖励 | GSM8K 训练使用 V1 数值与末尾 boxed 核验（正式评估 V2 主判分）；MATH 隔离 Math-Verify 符号判分 |
| 显存适配 | BF16、SDPA、梯度检查点、微批梯度累积 |

GRPO 对每道题独立计算组内相对优势，将六组 Rollout 合并为训练批次；保持旧策略概率在两次更新期间固定，通过概率比、裁剪和 KL 约束更新 LoRA 参数。项目使用 TRL 0.23.1 的原生策略损失、优化更新和检查点机制，自定义多题 Rollout、奖励核验、动态补采、长度整形、训练审计和独立评估。

## 4. DAPO 算法适配与机制消融

所有分支从同一已验证的 GRPO50 检查点继续训练，原生恢复 adapter、优化器、scheduler、RNG。GRPO 基线保留 100/200 步两个终点；分支按相同终止步数分析，不把 100 步与 200 步的差异归因于单一机制。

| 分支 | 处理变量 | 累计更新 |
|---|---|---:|
| Vanilla GRPO | 对称裁剪、回答级损失 | 200 |
| Clip-Higher | 上侧裁剪阈值 0.20 → 0.28，下侧不变 | 200 |
| Dynamic Sampling | 过滤原始奖励全同组，按数据域与难度预算补采 | 100 |
| Token-level Loss | 使用 TRL 原生 token 归一化损失 | 200 |
| 完整 DAPO-style | 上述三项 + 896–1024 Token 超长软惩罚 | 100 |

### 训练诊断与采样成本

| 50→100 步等更新对照 | GRPO | Dynamic Sampling | 完整 DAPO |
|---|---:|---:|---:|
| 进入更新的混合奖励组 | 71/150 | 150/150 | 150/150 |
| 全部生成 Token（含丢弃） | 199,001 | 426,086 | 466,826 |
| 每有效组生成 Token | 2,802.83 | 2,840.57 | 3,112.17 |

Clip-Higher 在 50→200 步的上侧实际裁剪均值由 0.03910% 降至 0.01778%，相对降低 54.53%，但末窗策略熵未改善。基线前/后 10 步熵由 0.1437 降至 0.1142，零方差组窗口峰值 66.67%。这些实测诊断不足以证明持续熵坍塌或探索能力改善。

完整 DAPO-style 保留共同 KL 系数以控制变量，不是论文大规模去 KL 的全部配方；长度整形仅在组合分支启用，尚无独立长度消融。完整 DAPO 在 MATH Pass@8 相对 GRPO100 下降 5.71pp。当前单种子、有限题数和算力条件不足以证明 DAPO 全面优于 GRPO。

## 5. 实验评估与结果

在首次正式测试前冻结七个策略、模型权重与评估配置。GSM8K 使用官方 test 的固定 128 题子集；MATH 使用官方 test 七题型、五难度的平衡分层 70 题子集。每题每策略实际生成 8 次，共 198 道题、11,088 条评估回答。以下为独立测试子集结果，并非全量 benchmark 成绩。

| 策略 | GSM8K Pass@1 | GSM8K Pass@4 | GSM8K Pass@8 | MATH Pass@1 | MATH Pass@4 | MATH Pass@8 |
|---|---:|---:|---:|---:|---:|---:|
| Base | 52.54% | 77.34% | 87.50% | 42.50% | **67.14%** | 72.86% |
| GRPO100 | 54.98% | 76.56% | 85.16% | 43.75% | 62.86% | 71.43% |
| Dynamic100 | 55.47% | 82.03% | 89.06% | 43.21% | 61.43% | 70.00% |
| FullDAPO100 | 55.37% | 76.56% | 86.72% | 43.04% | 61.43% | 65.71% |
| GRPO200 | **60.35%** | 85.16% | 91.41% | 43.75% | 64.29% | 70.00% |
| ClipHigher200 | 60.06% | **85.94%** | **92.97%** | 45.71% | 65.71% | **75.71%** |
| TokenLoss200 | 58.11% | 82.03% | 86.72% | **45.89%** | 64.29% | 71.43% |

注：加粗为各列最佳。Pass@1 是八次抽样的平均单次正确率；Pass@4/8 是对应前 4/8 次回答中至少一次正确的题目比例。

- Vanilla GRPO 累计 200 次优化器更新，实际训练 600 道题、2,400 条回答。GSM8K Pass@1 由 52.54% 提升至 60.35%，增加 7.81 个百分点（题级配对 bootstrap 95% 区间 [+4.59,+11.13] pp）。
- Clip-Higher 分支在 GSM8K 和 MATH 上的 Pass@8 分别达到 92.97% 和 75.71%，相对 Base 增加 5.47 和 2.86 个百分点，与等步 GRPO 的差异仍需谨慎解释。
- Token-level Loss 分支的 MATH Pass@1 为 45.89%，相对等步 GRPO 增加 2.14 个百分点（题级配对区间 [+0.36,+3.93] pp），但 GSM8K 有回落。
- Dynamic Sampling 将进入优化的有效混合奖励组比例由 47.33% 提升至 100%，完整计入补采后单位有效组 Token 成本并未下降。

完整实验结果、难度分层、统计区间与局限见[实验报告](reports/gsm8k_reproduction/final_frozen_evaluation.md)。

## 6. 项目结构与运行入口

| 路径 | 职责 |
|---|---|
| `configs/` | 模型 revision、训练、数据与实验配置 |
| `src/data/` | GSM8K/MATH 数据准备、答案候选与题面去重 |
| `src/rewards/` | 数值、boxed、符号判分及技术异常处理 |
| `src/models/`、`src/training/` | 模型加载、LoRA/SFT、多题组 GRPO、DAPO 适配及损失诊断 |
| `src/evaluation/` | 逐题预测、指标、固定面板与统计分析 |
| `scripts/` | 数据准备、SFT、RLVR、消融分析及评估入口 |
| `tests/` | 奖励、采样、训练损失和评估协议回归检查 |
| `docs/`、`reports/` | 复现指南、实验报告与来源核验材料 |
| `data/`、`outputs/` | 本地数据、权重、评估原始记录及运行快照（不随 Git 分发） |

环境为 Windows、Python 3.13、PyTorch 2.8.0+cu128、Transformers 4.57.1、TRL 0.23.1、PEFT 0.17.1、Accelerate 1.10.1。依赖见 `requirements.lock.windows-py313-cu128.txt`；Math-Verify 使用单独的 CPU 虚拟环境。

核心运行入口：

| 环节 | `scripts/` 下的入口 |
|---|---|
| 环境检查与数据准备 | `01_check_env.py`、`03_prepare_data.py`、`53_prepare_reference_math.py` |
| LoRA SFT（可选路径） | `05_train_sft.py` |
| 数学验证器与混合数据池 | `54_audit_math_verify.py`、`55_probe_mixed_rollouts.py`、`56_prepare_mixed_pool.py` |
| GRPO 基线与长程训练 | `57_smoke_mixed_grpo.py`、`58_train_mixed_mid.py`、`62_scale_mixed_grpo.py` |
| DAPO 机制消融 | `63_run_mixed_clip_higher.py` 至 `66_run_mixed_full_dapo.py` |
| 独立测试与统计评估 | `67_evaluate_frozen_gsm8k.py`、`68_evaluate_frozen_math.py` |

请按[安装、训练与复现指南](docs/mixed_reproduction_guide.md)中的完整顺序准备环境、数据、验证产物与共同检查点。原始结果 JSON、权重身份、逐题回答及训练轨迹保存在 `outputs/`，公开仓库包含代码、配置、复现指南与汇总报告；完整重新审计需要本地原始产物。

## 7. 参考与第三方来源

- [DAPO 论文](https://arxiv.org/abs/2503.14476) / [DAPO 官方项目](https://dapo-sia.github.io/)
- [TRL](https://huggingface.co/docs/trl/v0.23.1/grpo_trainer)、[Open-R1](https://github.com/huggingface/open-r1)、[Qwen2.5-Math](https://github.com/QwenLM/Qwen2.5-Math)
- [第三方来源与贡献说明](THIRD_PARTY_NOTICES.md)、[第三方许可证](THIRD_PARTY_LICENSES/)
