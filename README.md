# StatReason-RL

**Qwen 数学推理强化学习：GRPO / DAPO 机制复现与消融**

在 RTX 5060 Laptop 8GB 单卡上，基于 Qwen2.5-1.5B-Instruct、LoRA 和可验证数学奖励，完成 GRPO 长程训练、DAPO 四机制适配、受控消融以及独立测试子集评估。重点分析组内优势退化、裁剪行为、回复长度、有效采样信号与生成成本，而非仅比较最终准确率。

技术栈：Python · PyTorch · Transformers · TRL · PEFT/LoRA · Math-Verify · NumPy/SciPy。

**项目状态（2026-12-05）：正式训练和评估已完成，七个策略及结果已冻结。**

- [最终实验报告](reports/gsm8k_reproduction/final_frozen_evaluation.md)：完整指标、机制诊断及配对区间。
- [复现指南与代码索引](docs/mixed_reproduction_guide.md)：环境、阶段依赖、运行入口和原始证据。
- [历史实验与开发记录](README.history.md)：早期 Qwen3-0.6B、SFT、先导及参考迁移实验，保留其原始口径。

## 1. 正式实验结果

评估对象为首次正式测试前已冻结的七个策略。GSM8K 使用官方 test 的固定 128 题子集；MATH 使用官方 test 七题型、五难度的平衡分层 70 题子集。每题每策略实际生成 8 次，共 **198 道题、11,088 条评估回答**。以下均为真实评测子集结果，并非全量 benchmark 成绩。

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

- Vanilla GRPO 累计 200 次优化器更新，实际训练 600 道题、2,400 条回答。GSM8K Pass@1 从 52.54% 提升到 60.35%，增加 7.81 个百分点（题级配对 bootstrap 95% 区间 [+4.59,+11.13] pp）。
- Clip-Higher 分支在两套测试子集上的 Pass@8 分别达到 92.97% 和 75.71%，相对 Base 增加 5.47 和 2.86 个百分点。与同阶段 GRPO 的差异区间需要谨慎解释。
- Token-level Loss 分支的 MATH Pass@1 为 45.89%，相对等步 GRPO 增加 2.14 个百分点（题级配对区间 [+0.36,+3.93] pp），但 GSM8K 有回落。
- Dynamic Sampling 将新增 50 步进入优化的有效混合奖励组比例从 47.33% 提升至 100%，完整计入补采后单位有效组 Token 成本并未下降。完整 DAPO 未取得全面领先，保留负面结果。

## 2. 数据、奖励与训练设计

混合 RL 池由 GSM8K 官方 train 3,600 题和 MATH 官方 train 1,800 题构成，MATH 训练覆盖 Level 1–3。另设独立 106 题开发/留出池，按题面去重，并排除历史诊断题。正式测试面板独立于训练和开发；MATH Level 4–5 用于难度外推诊断，不代表完整数据集泛化。

| 配置 | 正式混合实验 |
|---|---|
| 基础模型 | Qwen/Qwen2.5-1.5B-Instruct（固定 revision） |
| LoRA | r=8，alpha=16，q/k/v/o attention 投影 |
| Rollout | 6 个独立问题 × 每题 4 个回答；采样结果复用 2 次更新 |
| 生成参数 | temperature=0.8，prompt/completion 上限均为 1024 Token |
| 优化参数 | AdamW，学习率 1e-5，KL 系数 0.04，训练种子 42 |
| 奖励 | GSM8K 训练使用 V1 数值与末尾 boxed 核验（正式评估 V2 主判分）；MATH 隔离 Math-Verify 符号判分 |
| 显存适配 | BF16、SDPA、梯度检查点、微批梯度累积 |

```mermaid
flowchart TD
    A[混合训练池] --> B[多题组 Rollout]
    B --> C[答案验证与原始奖励]
    C --> D{动态筛选开启且组内奖励一致?}
    D -->|是| B
    D -->|否| E[可选长度奖励与组内优势]
    E --> F[TRL 策略损失与 KL]
    F --> G[LoRA 更新与检查点]
    G --> B
    G --> H[冻结后独立评测]
```

项目使用 TRL 0.23.1 的原生策略损失、优化更新与检查点机制，自定义多题 rollout、奖励核验、动态拒绝/补采、长度整形、诊断及冻结评测。独立公式与审计用于核对计算语义，不将本实验描述为从零实现完整 GRPO 训练框架。

## 3. GRPO / DAPO 消融与训练诊断

所有分支从同一已验证的 GRPO50 检查点继续训练，原生恢复 adapter、优化器、scheduler、RNG。GRPO 基线保留 100/200 步两个终点；分支按相同终止步数分析，不把 100 步与 200 步的差异归因于单一机制。

| 分支 | 处理变量 | 累计更新 |
|---|---|---:|
| Vanilla GRPO | 对称裁剪、回答级损失 | 200 |
| Clip-Higher | 上侧裁剪阈值 0.20 → 0.28，下侧不变 | 200 |
| Dynamic Sampling | 过滤原始奖励全同组，按数据域与难度预算补采 | 100 |
| Token-level Loss | 使用 TRL 原生 token 归一化损失 | 200 |
| 完整 DAPO-style | 上述三项 + 896–1024 Token 超长软惩罚 | 100 |

### 机制收益和实际成本

| 50→100 步等更新对照 | GRPO | Dynamic Sampling | 完整 DAPO |
|---|---:|---:|---:|
| 进入更新的混合奖励组 | 71/150 | 150/150 | 150/150 |
| 全部生成 Token（含丢弃） | 199,001 | 426,086 | 466,826 |
| 每有效组生成 Token | 2,802.83 | 2,840.57 | 3,112.17 |

Clip-Higher 在 50→200 步的上侧实际裁剪均值由 0.03910% 降至 0.01778%，相对降低 54.53%，但末窗策略熵未改善。基线前/后 10 步熵由 0.1437 降至 0.1142，零方差组窗口峰值 66.67%。这些是实测训练诊断，不构成参考项目所述熵坍塌或探索能力改善的充分证据。

完整 DAPO-style 保留共同 KL 系数以控制变量，不是论文大规模去 KL 的全部配方；长度整形仅在组合分支启用，尚无独立长度消融。完整 DAPO 在 MATH Pass@8 相对 GRPO100 下降 5.71pp。当前单种子、有限题数和算力条件不足以证明 DAPO 全面优于 GRPO。

## 4. 项目结构与运行入口

| 路径 | 职责 |
|---|---|
| `configs/` | 模型 revision、训练、数据与实验配置 |
| `src/data/` | GSM8K/MATH 数据准备、答案候选与题面去重 |
| `src/rewards/` | 数值、boxed、符号判分及技术异常处理 |
| `src/training/` | 多题组 GRPO、DAPO 适配、奖励整形及损失诊断 |
| `src/evaluation/` | 逐题预测、指标、固定面板与统计分析 |
| `scripts/53–68*.py` | 正式混合数据实验的分阶段运行入口 |
| `tests/` | 奖励、采样、训练损失和评估协议回归检查 |
| `docs/`、`reports/` | 复现指南、原理讲解、正式与历史实验报告 |
| `data/`、`outputs/` | 本地数据、权重、评估原始记录及运行快照（不随 Git 分发） |

环境为 Windows、Python 3.13、PyTorch 2.8.0+cu128、Transformers 4.57.1、TRL 0.23.1、PEFT 0.17.1、Accelerate 1.10.1。依赖见 `requirements.lock.windows-py313-cu128.txt`；Math-Verify 使用单独的 CPU 虚拟环境。

正式阶段入口如下（需已准备本地数据、前序开发记录及共同 GRPO50 检查点；**不能在新克隆仓库里跳过前序阶段直接执行**）：

```powershell
.\.venv\Scripts\python.exe scripts/62_scale_mixed_grpo.py run --target 100
.\.venv\Scripts\python.exe scripts/62_scale_mixed_grpo.py run --target 200
.\.venv\Scripts\python.exe scripts/63_run_mixed_clip_higher.py run
.\.venv\Scripts\python.exe scripts/64_run_mixed_dynamic_sampling.py run
.\.venv\Scripts\python.exe scripts/65_run_mixed_token_loss.py run
.\.venv\Scripts\python.exe scripts/66_run_mixed_full_dapo.py run
.\.venv\Scripts\python.exe scripts/67_evaluate_frozen_gsm8k.py run --suite all
.\.venv\Scripts\python.exe scripts/68_evaluate_frozen_math.py run --suite all
```

已完成的本地实验应保留原始产物，不必重新训练。全阶段依赖、环境恢复和证据位置见[复现指南](docs/mixed_reproduction_guide.md)。最终结果的原始 JSON、权重身份、逐题回答及训练轨迹均保存在 `outputs/`，仓库发布范围仅包括源代码、配置及筛选后的汇总报告；完整重新审计需要本地原始产物。

## 5. 参考与第三方来源

- [DAPO 论文](https://arxiv.org/abs/2503.14476) / [DAPO 官方项目](https://dapo-sia.github.io/)
- [TRL](https://huggingface.co/docs/trl/v0.23.1/grpo_trainer)、[Open-R1](https://github.com/huggingface/open-r1)、[Qwen2.5-Math](https://github.com/QwenLM/Qwen2.5-Math)
- [第三方来源与贡献说明](THIRD_PARTY_NOTICES.md)、[第三方许可证](THIRD_PARTY_LICENSES/)

历史探索与未通过的实验保留在 [历史 README](README.history.md) 及各阶段报告中，不与本轮独立测试混合比较。
