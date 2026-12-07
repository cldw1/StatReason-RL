# 参考实现优先：Datawhale原生boxed协议接入

日期：2026-11-23（北京时间）。继续当前项目，未重跑已完成SFT、0.6B先导或旧最终测试。用户明确要求加大参考项目权重，本阶段直接采用有许可证的上游组件。

## 已完成SFT的真实结论

Math-1.5B实际120步，内部监控loss选择120步；224个LoRA张量更新，参数及probe logits重载逐位一致。136条开发回答已独立核验，评测adapter与导出权重哈希一致。严格FINAL_ANSWER得分前后均0/68，数值诊断45/68→47/68；原统计15/28→14/28，GSM6/12→8/12，简单统计24/28→25/28。不能据此宣称数学能力提升。

内部teacher-forcing loss由2.5767降至1.8335，训练约155.78秒，峰值allocated约3.84 GiB，约0.429 epoch。旧资格检查仍为`do_not_start_RL`。详见[完整SFT审计和曲线](../math_sft_round1/completed_analysis.md)。

此前另一个36.25秒内部诊断中，启用adapter确实改变logits，两个题的最大绝对差约2.125/2.047，参考答案标记的teacher-forcing NLL有所下降；自由生成仍不符合严格标记。该小诊断只定位故障，不能作为新评测成绩；其源码哈希在进程末尾记录，未提供启动时全源码快照。新入口改为启动前保存源码快照。

## 直接复用与本地适配

| 模块 | 成熟来源 | 本阶段处理 |
|---|---|---|
| 单轮数学提示 | Datawhale dapo/rollout.py | 原样抽取build_prompt_tokens和QUESTION_SUFFIX，实际生成逐题核对token化后的prompt |
| boxed提取 | Datawhale dapo/reward.py | 原样抽取extract_last_boxed；本地额外拒绝多答案、非末尾答案及混合协议 |
| 超长惩罚 | Datawhale dapo/reward.py | 原样抽取soft_overlong_penalty并测试边界；本阶段没有启动使用它的RL |
| 数值验证 | StatReason已有标量验证器 | 同一分数/百分数/科学计数语法、授权规则和容差；不执行任意表达式，不搜索最后数字 |
| GRPO奖励回调 | 已安装TRL 0.23.1接口 | ReferenceMathReward通过真实TRL CPU构造及_calculate_rewards调用；没有重写优化目标，也没有把CPU接口测试称为训练 |
| 训练底座 | 已验证TRL/Transformers/PEFT | 保留当前依赖；未安装Unsloth/vLLM、math_verify或迁移PyTRIO |

上游固定revision为`75fbe27f94593501bff5dbd4dd99998fc8e4d3b1`。复制代码在`src/third_party/datawhale_dapo.py`，完整Apache许可证在`THIRD_PARTY_LICENSES/datawhale-agentic-rl-lab.txt`；上游源码快照、AST一致性及哈希由[来源清单](source_manifest.json)和`scripts/42_prepare_reference_probe.py`维护。reasoning-rl仍未发现明确根许可证，只参考失败分析，没有复制其代码。

新协议命名`datawhale_boxed_scalar_v1`，只接受唯一末尾boxed标量，保留截断拒绝和原容差；奖励适配为0/1，上游使用±1并支持math_verify，二者不是完全相同的奖励语义。旧FINAL_ANSWER判题完全保留，每条新回答同时记录legacy_verification，不通过换协议伪造准确率提升。兼容性重分析另存retrospective_compatibility.json，只解释已有输出和协议的匹配，不是新生成或SFT收益。

## 当前验收及局限

完整CPU回归309项通过，1个GPU标记测试从本次CPU回归排除，XML在本目录，冻结范围由readiness.json记录。覆盖唯一标量、混合/多答案、截断、非法表达式、百分数授权、boxed后额外右括号漏洞、Prompt/Completion边界、真实TRL回调、内部/外部隔离、损坏或不兼容回答拒绝及完成入口不重启GPU。

真实GPU运行`outputs/runs/reference_boxed_smoke_20261123T074158Z_33921ba4`计划2题×2回答，因60秒软预算停止，实际保存3条/595 Token，耗时68.66秒、峰值allocated约2.91 GiB。每回答仅12秒，三条均在EOS前停止，截断率100%、奖励全0；只有1个完整组，另1组不完整，不将其计入有效组比例。原始记录和预算停止状态保留。

这次只证明加载、上游提示、实际生成参数、Token边界、保存与判题接口能连通；**没有证明新协议已产生可训练的奖励差异**。不反复重跑短预算来挑漂亮结果。随后仅修正超时提示、增加逐次运行成本记录并测试TRL回调；已测生成/判题路径与奖励函数AST保持一致，原源码快照保留。

## 待用户执行的完整训练题探针

配置为8题×4回答、每回答最多1024 Token/120秒、单次运行900秒软预算；每题独立seed，单回答生成后立即保存。题组为7类原统计RL题和1道GSM RL题，与SFT、内部监控池及外部68题按ID/题面/统计参数隔离；题型均衡，不代表实际RL池自然分布。没有读取旧最终测试题正文。7道统计标准答案单独独立复算。

入口`scripts/41_probe_reference_baseline.py`支持默认完整探针的同命令恢复、--status、--plan-only和--check-only。--smoke每次创建独立短运行，不作为正式探针的恢复入口。完整探针尚未启动，不使用短运行替代它。旧SFT关卡保持失败；新阶段只是不同协议的可行性研究，不能凭借命名变更宣称已通过旧关卡或替换主模型。

完成后检查严格数学奖励、格式、截断、有效/零方差组和返回Token成本，再决定是否有条件做1.5B GRPO显存及参数更新验证；不会自动启动RL。G=4无法报告pass@8。成本包含已返回并保存的回答；各次进程时间写入sessions.jsonl，中断且未返回的生成成本不可精确观测。

完整命令、完成标志和恢复方式见[人工交接](manual_handoff.md)。
