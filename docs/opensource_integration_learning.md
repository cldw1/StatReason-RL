# 开源整合后的项目学习路线

本轮来源与实现分工见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。先读可验证闭环，再读大规模框架；无需先掌握分布式、Unsloth 或 PyTRIO。

| 顺序 | 阅读文件 | 应能解释的问题 |
|---|---|---|
| 1 | src/models/prompts.py、src/training/rl_data.py | 题面怎样进入模型，为什么标准答案不会拼进Prompt？ |
| 2 | src/rewards/numeric.py、src/rewards/diagnostics.py | 数值正确、严格正确、格式有效和截断各是什么意思？ |
| 3 | src/training/group_rewards.py | 同一题一对三错怎样产生正/负优势？全错组为何没有正确性梯度？ |
| 4 | src/training/grpo_math.py | 为什么需要旧策略比率？裁剪如何依赖优势正负？KL参考是谁？ |
| 5 | TRL 0.23.1 GRPOTrainer._compute_loss | 回答平均与整优化批次Token平均如何影响长短回答权重？ |
| 6 | src/training/grpo_trainer.py | 为什么保存旧概率、冻结SFT参考，并逐步核对独立损失？ |
| 7 | src/training/dapo_mechanisms.py | 在线补采与预筛数据有什么区别？为什么预算耗尽要在optimizer前停止？ |
| 8 | src/models/inference.py、src/training/trl_compat.py | 默认值可能怎样改变算法/采样？为什么检查安装版本与实际生效参数？ |
| 9 | src/data/reasoning_gym_adapter.py | 为什么不能直接把部分分数当数学正确？怎么验证生成器标准答案？ |
| 10 | reports/ablation_round1/final_report.md、reports/data_reward_optimization.md | 哪些结论来自独立题目，哪些只是训练过程诊断？成本和不确定性怎样影响结论？ |

## 三种容易混淆的计数

一次生成的Token只计一次，旧回答再训练两遍是训练Token曝光增加，不是又生成了两遍。动态采样丢弃的候选仍有生成成本。原始正确性全错但长度不同的一组，整形后可能有非零优势；这并不表示该组提供了正确推理的区分信号，所以同时记录 raw_effective_group_rate 与 shaped_effective_group_rate。

## 用本轮真实证据学习

4步训练在第一组出现混合奖励、第二组全错；验证其优势、旧概率、loss、KL和LoRA更新时，对照对应run目录的训练身份和代码快照。若看到全错组参数仍变化，要检查KL与Adam动量，而不是直接认定实现错误。

独立评测每条保存实际采样参数；模型默认值回退警告不等于最终采用了该值，要检查显式kwargs和effective_generation_parameters。旧实验不能按新代码假设重新解释。

先看原始回答再讨论奖励。对于唯一末尾boxed，本项目可记录数学诊断正确，但训练严格奖励仍要求FINAL_ANSWER；分数/百分数/科学计数等价在原容差下判断，不做“取最后数字”的猜测。多个最终答案不择优给分。

## 面试表述边界

可以说基于成熟TRL训练器，独立实现概率统计数据、严格奖励、有界在线补采、长度整形、逐Token审计与统计分析。不能说从零实现整套TRL，或在未运行reasoning-gym前声称完成其训练集集成。历史E4相对E0的差值区间跨0，不说DAPO显著优于GRPO；E2提前停止的生成成本和未改善的统计题结果也应主动说明。

当前正式评测每题一次，没有正式pass@8。只有真实每题8个样本时探针才输出pass@8，而且训练题探针不等于独立测试成绩。

## 本轮新增面试问答

**为什么没有直接换成reasoning-rl整套代码？** 它采用的Unsloth/vLLM/4bit路线与本机已验证的BF16 TRL路线不同，且根许可证不明确。我参考原始回答探针和失败定位方法，继续复用已验证的训练底座。

**怎么证明真实训练而非只跑loss？** 有真实rollout、混合奖励与独立优势核对、逐Token旧/当前/参考概率及loss检查，并保存224个LoRA张量的前后哈希/差值。保存后在新模型实例加载adapter，参数与探针logits逐位一致。

**为什么数值正确却不给训练奖励？** 数值诊断和任务约定是两个指标。唯一末尾boxed可用于定位格式失败，但当前严格协议要求唯一FINAL_ANSWER；训练奖励不随诊断调整，不取过程中的数字凑正确答案。

**整形后有效组提升意味着数学能力提升吗？** 不一定。全错回答只要长度不同也能产生长度奖励差异。我分别报告原始正确性与整形后的方差，并保留在线筛选/补采成本；独立评测才能支持能力结论。

**TRL默认就是Vanilla GRPO吗？** 已安装0.23.1的默认loss_type是dapo，beta默认0。本项目E0显式设grpo、对称裁剪、组标准化和固定KL，运行前核对官方源码与配置。

**当前性能该怎么说？** 在已冻结的400题上，SFT为16%、E0为19%、E4为21%。E4相对E0的配对区间跨0，统计题效果仍弱。我将项目定位为预算受限的机制分析，不说完整复现论文或获得显著SOTA提升。
