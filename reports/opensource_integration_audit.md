# 开源训练底座整合审查

## 2026-11-23后续更新

Math候选120步SFT及136条开发回答已核验，严格FINAL_ANSWER均0/68，数值诊断45/68→47/68，原统计15/28→14/28，旧关卡保持失败。用户要求加大参考项目权重后，直接抽取Datawhale固定版本的提示构造、boxed提取和超长惩罚函数，保留Apache许可证并通过AST一致性检查；本地新增唯一末尾标量、混合答案和截断防护，使用独立编号协议，不改旧奖励/分数。309项CPU测试通过，含已安装TRL的奖励接口调用。短GPU因预算停止保存3条且全部截断，完整8×4训练题探针待用户运行，新协议RL尚未启动。见[直接接入验收](reference_round1/stage_report.md)及[来源清单](reference_round1/source_manifest.json)。以下是最初整合阶段的审查记录，关于“未复制源码”的描述仅指该时点或无明确许可证的reasoning-rl。

检查日期：2026-11-18（北京时间）。范围为实际源码、当前安装依赖、已有训练与评测原始记录。本轮直接修改现有项目，不重建训练底座，不覆盖已有检查点。

## 实施结论

继续使用 **TRL 0.23.1 + Transformers 4.57.1 + PEFT 0.17.1**，主模型保持 Qwen3-0.6B。原实现已经具备真实 GRPO、四项 DAPO-style 机制与 E0–E4 受控实验。最低成本的升级是补充运行前源码核验、独立评测的有效采样配置核验、训练奖励诊断及可选算术数据适配，而非更换训练器。

### 模块对照

| 模块 | 当前实现 | 参考仓库 | 本轮修改/处理 | 优先级 |
|---|---|---|---|---|
| 训练底座 | 继承 GRPOTrainer，保留其优化目标 | TRL v0.23.1 配置及训练器源码 | 新增 trl_compat.py：版本、官方源码 Git blob 哈希和显式参数校验，加载模型前失败保护 | P0，完成 |
| Vanilla 命名 | E0 显式 loss_type=grpo、对称 .2、beta=.04 | TRL 默认 loss_type=dapo、beta=0 | 保留显式配置；不能将默认 TRL 配方命名 Vanilla GRPO | P0，已核实 |
| 模型/LoRA | 0.6B 的可验证 SFT 权重，其他候选仅有开发推理证据 | reasoning-rl 使用 Qwen2.5-1.5B-Instruct、4bit/Unsloth/vLLM | 保留现有 BF16 LoRA，无需迁移训练依赖；Math-1.5B 不等同该样板模型 | P0，已核实 |
| 格式与数学判题 | 唯一 FINAL_ANSWER，Decimal 容差、分数/科学计数/授权百分数 | reasoning-rl 提取 answer 标签或最后数字，正确性与格式分别奖励 | 不采用最后数字奖励；补充唯一末尾 boxed 的诊断口径，严格训练奖励不变 | P0，完成 |
| Prompt/Completion 边界 | 字符串 completion 判题，已有助手消息转换函数 | TRL 支持字符串或会话式 completion | 奖励回调接入 completion_text，拒绝 user/system/完整会话 | P0，完成 |
| Thinking/截断 | RL 关闭 Thinking，128 Token，缺 EOS 严格判错 | reasoning-rl README 的格式不匹配/长度不足失败记录及 probe.py | 分开记录数值、格式、截断；不将预算截断全归于数学能力 | P0，完成 |
| 采样策略 | 正式消融已冻结 top_p=1/top_k=0；独立评测仅传 GenerationConfig | TRL 源码、reasoning-rl 的 rollout 探针思路 | 修复 HF 模型默认值回退；显式 kwargs，并核验/保存实际生效参数 | P0，完成 |
| Group Advantage | ddof=1，epsilon=1e-4，逐组与 TRL 核对 | Datawhale DAPO 使用 ddof=1、epsilon=1e-8 | 保留 TRL 数值语义，不为表面一致改动 epsilon | P0，保留 |
| Clip-Higher | epsilon_low=.2，epsilon_high=.28；符号条件裁剪审计 | Datawhale dapo/train.py 自定义 PPO loss | 保留 TRL 裁剪；独立目标和梯度测试已有覆盖，不重复造优化器 | P1，已核实 |
| 在线 Dynamic Sampling | 仅按原始二元正确性筛选，一组/更新，有界补采 | Datawhale dapo/rollout.py 的候选组/接受组及成本 | 逻辑一致；保留预算耗尽在 optimizer 前停止，记录被拒绝和停止尾部成本 | P1，已核实 |
| Token Loss | TRL dapo 聚合，共享整优化批次有效 Token 分母 | Datawhale dapo/train.py 的 sample/token 两种聚合 | 保留已通过真实 TRL 微批梯度等价测试的实现 | P1，已核实 |
| Overlong | soft=96/max=128，线性[-1,0]，EOS计长度 | Datawhale dapo/reward.py | 保留；与截断判错、截断 loss mask 分开说明；不声称完整论文配方 | P1，已核实 |
| 奖励组诊断 | 原有逐题、组优势和逐 Token 日志 | reasoning-rl 失败记录、Datawhale 分开候选/接受日志 | 新增 reward_diagnostics.jsonl；按任务/难度记录严格、数值、格式、截断和原始/整形有效组 | P0，完成 |
| 算术扩展 | GSM8K + 自建概率统计，原始划分保留 | reasoning-gym factory、dataset、basic_arithmetic 源码 | 可选 scalar adapter、独立答案复算、去重后划分、原条目保存、RL附加数据入口；真实包安装仍阻塞 | P1，适配测试通过，包未运行 |
| pass@8 | 旧最终评测每题一次，无法重建8采样 | 成熟样板将训练奖励和独立成绩分开报告 | 探针增加真实 n=8 时的 pass@8，非8采样时明确为空；不冒充最终测试成绩 | P1，完成接口 |
| 统计分析 | 4800条原始预测、Bootstrap/McNemar/Holm及11图 | 不借用任何上游实验数值 | 重用已核实证据，保留 E2 提前停止与统计题低正确率 | P1，保留 |

## 实际读取的上游源码

版本、文件路径、Git blob SHA 和固定链接见 [来源清单](opensource_round1/source_manifest.json)。

- [TRL v0.23.1](https://huggingface.co/docs/trl/v0.23.1/grpo_trainer)：读取官方 grpo_config.py 与 grpo_trainer.py，并与安装文件按 LF 规范化后的 Git blob 哈希逐字节核对。默认 loss_type=dapo、scale_rewards=group、epsilon=.2、epsilon_high=None、beta=0；mask_truncated_completions=False。group 使用样本标准差，分母额外加1e-4；epsilon_high=None 在 Trainer 初始化时回退到 epsilon。
- [reasoning-rl](https://github.com/vukrosic/reasoning-rl/tree/1296e10a7b40d4de82565504a6cca025bb93d33e)：读取 grpo_train.py、probe.py、eval_gsm8k.py 和 README 失败分析。该训练脚本未显式设定 loss_type，不能将其默认目标作为本项目 Vanilla 的规范。其最后数字正则不适合本项目的分数、百分比、科学计数与多答案防护；参考的是先看原始回答再定位格式/截断的工程方法。
- [Datawhale](https://github.com/datawhalechina/agentic-rl-lab/tree/75fbe27f94593501bff5dbd4dd99998fc8e4d3b1/experiments)：实际 GRPO 入口为 grpo/03-grpo.py，采用 PyTRIO；DAPO 读取 train.py、rollout.py、reward.py、prepare_data.py。四项机制可在现有 TRL 上实现，未调用远程训练 API。其奖励±1与本项目0/1不同，长度惩罚相对正确性奖励的尺度也不同，不能直接搬实验数值。
- [reasoning-gym](https://github.com/open-thought/reasoning-gym/tree/5aea50d292a6427f12c63c77873ec8ae945cd2c0)：读取 dataset.py、factory.py、arithmetic/basic_arithmetic.py、pyproject.toml。按 seed+index 生成，不能用相邻 seed 的长序列划分训练/验证。默认 score_answer 存在子串部分分数，因此只复用题目生成接口，用本项目严格判题。基本算术选择括号分支、限制运算符，并逐题重算标准答案。

## 许可证与来源

TRL、Datawhale、reasoning-gym 的根许可证均为 Apache-2.0。reasoning-rl 检查根文件列表及 LICENSE 路径，没有找到明确根许可证；本轮只参考实现思想与失败定位方法，没有复制其代码。新增适配模块是本项目独立实现，当前没有将第三方源码整文件放入仓库。

项目训练目标/优化与保存基础能力来自 TRL/Transformers/PEFT；自定义贡献是概率统计数据、严格奖励、同一SFT参考策略的校验、有界在线补采、长度奖励、逐Token诊断、数据/代码身份与统计分析。详见 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

## 已有成果与本轮边界

已有 E0/E1/E3/E4 各100步、E2为30步；总430步，12检查点×400题=4800条预测。它们是历史真实成果，本轮未重跑正式训练。新增4步GPU冒烟验证代码和日志闭环，单独编号，不能并入正式消融结果。

旧最终400题已消费。新一轮只在训练题探针和验证集设计改进，不反复利用旧最终题调参。新增算术尚未从真实 reasoning-gym 包生成，也未完成新的配比/长度消融。没有新增模型能力提升结论，没有新正式 pass@8 或多种子结果。
