# GRPO可靠基线复现报告

## 当前后续阶段（2026-11-23）

Math SFT120步及前后136条开发回答已完成；旧严格分数均0/68，数值诊断45/68→47/68，旧关卡do_not_start_RL。已按用户要求直接接入有许可证的Datawhale原生boxed提示/提取组件并保留原评分，新协议只完成CPU接口及部分短GPU验证；3条新回答因小预算全部截断，不算有效RL信号。完整8×4训练题探针与1.5B原生协议GRPO均未运行，正式共同模型仍为历史0.6B。309项CPU测试通过。见[参考接入验收](reference_round1/stage_report.md)与[当前人工交接](reference_round1/manual_handoff.md)，下文保留历史复现证据。

日期：2026-11-18。本轮真实短程验证与历史正式结果分开保存。没有下载新模型、覆盖检查点或调用付费服务。

## 后续开发先导的完成状态

16×8奖励探针及独立数据版本的E0/E4各20步先导现已完成，204条验证回答重新判题一致。SFT/E0/E4各68题正确数为15/14/13，原统计均0/28；两组均224个LoRA张量更新且重载一致。E4接受后有效组100%，生成成本为E0的2.56倍，未观察到验证收益。完整机制曲线与局限见[先导分析](curriculum_round1/completed_analysis.md)，不将先导或原最终400题互相替代。

因此暂停扩大该0.6B配方，改为探索本地Math-1.5B的SFT能力关卡。真实2步SFT冒烟已通过，224个LoRA张量更新、重载一致，峰值allocated约3.84 GiB。120步及前后各68题验证尚未执行，1.5B双模型GRPO也未运行。候选检查未替换已完成消融的共同主模型。见[候选阶段验收](math_sft_round1/stage_report.md)及[人工交接](math_sft_round1/manual_handoff.md)。最新CPU回归262通过；下文保存最初底座复现时的参数及证据。

## 训练底座与主模型

实际运行环境：Windows / Python 3.13.15 / RTX 5060 Laptop 8151 MiB；PyTorch 2.8.0+cu128、Transformers 4.57.1、TRL 0.23.1、PEFT 0.17.1、Accelerate 1.10.1。依赖检查无冲突，沿用已锁定 requirements.txt 与 Windows 锁文件。

- 主模型：Qwen/Qwen3-0.6B，revision `c1899de289a04d12100db370d81485cdf75e47ca`，复用 `D:/AIModels/HuggingFace` 本地快照。
- 共同初始化：`outputs/runs/sft_local_epoch1_20261115T173458Z_7e5291a1/adapter`，权重 SHA256 `1ba65fe7e4537b6c5a18684adf4a6223e6fce8a4347414cba568e72062070cfa`。
- Qwen3-1.7B / Qwen2.5-Math-1.5B 存在开发推理记录，但未发现可替代的同等完整 SFT/GRPO 训练链；本轮不切换模型、不混合实验分数。
- 算法：Vanilla E0，loss_type=grpo、scale_rewards=group、beta=.04、epsilon=.2、epsilon_high=.2；G=4、旧rollout复用2次、微批1/累积4、LR=1e-5、128 Token、Non-thinking、temperature=.7、top_p=1/top_k=0。独立冻结同一SFT作为KL参考。

## 本轮真实GPU闭环

训练运行：`outputs/runs/opensource_e0_smoke_20261118T065808Z_138f9883`。命令：

```powershell
.\.venv\Scripts\python.exe scripts/07_train_grpo.py --config configs/integration_round1/E0_smoke.yaml
```

| 验收项 | 实际结果 | 证据 |
|---|---|---|
| 模型/LoRA加载 | 复用本地权重，BF16、LoRA r8/alpha16 | training_identity.json、model_snapshot.json |
| 实际训练步数 | 4 | run_status.json |
| Rollout | 2组×4回答；706个生成Token，复用后1412个训练Token曝光 | rollout_groups.jsonl、resource_metrics.json |
| 有效组信号 | 首组奖励为一对三错，原始有效；第二组全错 | reward_diagnostics.jsonl |
| 优势 | 每组与独立 ddof=1/epsilon=1e-4 参考一致 | rollout_groups.jsonl |
| 策略目标 | 独立目标与TRL损失最大绝对误差0；无NaN/Inf | policy_audit.jsonl、run_status.json |
| 参数更新 | 224/224 LoRA张量变化，2,293,760可训练参数；最大变化约3.93e-5 | parameter_updates.json |
| 冻结参数 | 抽查Base权重不变，参考LoRA与抽查Base哈希不变，参考无梯度 | parameter_updates.json、reference_verification.json |
| 保存重载 | 全部adapter张量逐位一致；探针logits逐位一致 | reload_verification.json |
| 资源 | 训练20.75秒，总流程29.63秒；峰值allocated 2,874,834,944字节（约2.68 GiB），reserved约3.08 GiB | resource_metrics.json |

新日志总体严格/数值正确率为1/8，格式5/8，截断3/8；有效组1/2。这些是极小训练诊断，不是验证/测试正确率，更不能据此估计模型性能变化。全错组的KL和Adam动量仍可能使参数更新，不把非零参数差异单独当作奖励有效的证明；首组的真实混合奖励与独立优势是额外证据。

## 独立评测入口

训练后在另一个进程重新加载adapter，以现有验证划分2题验证评测入口。最终带实际采样核验的运行是：`outputs/evaluations/sft_development_20261118T070432Z_752df9dd`。该通用入口目录名沿用 sft_development，实际adapter由命令与adapter_identity.json指定为本轮GRPO冒烟导出。

```powershell
.\.venv\Scripts\python.exe scripts/06_evaluate_sft.py --config configs/integration_round1/evaluation_smoke.yaml --adapter outputs/runs/opensource_e0_smoke_20261118T065808Z_138f9883/adapter
```

结果：status=completed、2条逐题回答，包含仅Completion判题、EOS/截断边界和实际参数核验。每条保存 `effective_generation_verified=true` 与实际 top_p=1/top_k=0。Transformers可能先打印模型默认top_p=.95的回退警告，但显式kwargs随后覆盖，代码会核验最终参数；本轮不依赖警告文本判断采样行为。

## 测试与历史证据

CPU最终回归242项通过，1项GPU标记测试未在CPU回归中运行；本轮目标预训练模型的GPU训练与评测采用上述真实命令独立完成。新增测试覆盖：分数/百分数/科学计数等价、严格/数值分离、多答案拒绝、截断拒绝、会话边界、原始/整形方差、TRL默认/API保护、实际HF默认回退、生成器优先级复算、去重、原条目保存、追加数据哈希/跨划分泄漏、n=8才输出pass@8。测试构造数据不算模型实验。

原E0–E4总430步与4800条评测回答已重新审查，新的逐Completion诊断不改变历史严格奖励。已有目标函数、上下裁剪梯度、全局Token分母与真实TRL累积梯度、在线补采预算耗尽、长度惩罚边界测试继续通过。

完整机器证据由以下CPU命令生成，新建版本目录，不改原始训练记录：

```powershell
.\.venv\Scripts\python.exe scripts/29_audit_opensource_integration.py --smoke-run outputs/runs/opensource_e0_smoke_20261118T065808Z_138f9883 --evaluation-run outputs/evaluations/sft_development_20261118T070432Z_752df9dd
```

## DAPO与后续状态

四项机制已存在并通过测试，历史五组真实实验和11张曲线位于 `reports/ablation_round1/`，未重画或替换为上游结果。E2实际30步提前停止，不能与其他100步视作等步数；论文配方去KL、多GPU规模等未复现，统一称DAPO-style。E5有机制配置/单测但无独立正式运行。新一轮pass@8、多种子、算术混合训练均未完成。

下一步是训练题上的16组×8回答信号探针，按任务检查格式、截断和有效组，再冻结新配方。较长任务由用户执行，命令见 [manual_handoff.md](opensource_round1/manual_handoff.md)。

本轮新增依赖代码使训练身份发生变化。旧实验若需继续，必须恢复其原始代码/配置/依赖，不能删除身份检查或修改哈希强行恢复。新一轮使用新的run目录；新代码下启动的运行可在完整rollout周期检查点通过 `--resume` 恢复，若已有未提交采样尾部则拒绝恢复并保留证据。
