# StatReason-RL｜历史实验与开发记录

> 本文件保留正式混合数据实验完成前的 README 原始内容，以下进度、配置及指标仅属于各自历史阶段。最新正式结果与复现入口以 [README.md](README.md) 和 [最终实验报告](reports/gsm8k_reproduction/final_frozen_evaluation.md) 为准。

GRPO-Zero 参考实验对比了具体示例、格式说明和格式奖励对 GSM8K 的影响。实测、适用范围和运行命令见[迁移报告](reports/gsm8k_reproduction/grpo_zero_transfer.md)。

示例训练的两组 20 步先导均已完成。原定 8 题上用原提示评测，示例训练 E0 为 17/64、E4 为 18/64，原训练 E0/E4 为 25/64、21/64。实际补采成本和配对结果见[示例先导分析](reports/gsm8k_reproduction/example_pilot_analysis.md)。

## GSM8K 五组复现（2026-11-27）

标准 Qwen2.5-1.5B-Instruct 的 20 步五组 pilot 已完成并核验。GSM8K 固定 12 题 validation 上 Base、E0、E4 的 sampled pass@1 分别为 56.25%、58.33%、53.13%；pass@8 分别为 91.67%、91.67%、83.33%。E4 的有效组比例由 E0 的 60% 提高到筛选后 100%，每个接受的混合奖励组生成 token 由 2,251.5 降至 1,496.9，总生成 token 增加约 10.81%。短程未证明 DAPO 提升准确率。详见[先导实测分析](reports/gsm8k_reproduction/pilot_analysis.md)。200 步正式实验仍待运行。

按截图的实验设计新增独立入口。正式配置固定 Qwen2.5-1.5B-Instruct，以 TRL 和 LoRA 运行 Vanilla GRPO、Clip-Higher、在线 Dynamic Sampling、Token-level Loss 和四机制组合。训练池为 4,000 道 GSM8K；支持 20 步先导与 200 步正式实验。每题实际采样 8 次评测 pass@1、pass@8。本地 Math-1.5B 的两步功能验证单独保存。详见[运行指南](reports/gsm8k_reproduction/runbook.md)。

基于 **Qwen3-0.6B** 的数学推理可验证奖励强化学习项目：在 **RTX 5060 Laptop 8GB** 上完成 LoRA SFT、GRPO 与 DAPO-style 受控实验。

项目基于TRL、Transformers和PEFT，在RTX 5060 Laptop 8GB上完成SFT、受控GRPO/DAPO训练与统一评测。重点研究有效奖励组、裁剪行为、长度归一化和采样成本。训练器基于TRL集成，数据、验证、在线补采、长度整形及审计由项目实现。

## 背景与目标

小模型数学推理训练可能出现同题回答奖励全部相同、有效策略优势稀缺的问题；在线补采、裁剪与长度处理又会改变样本分布和计算成本。本项目固定 SFT 初始化与训练池，通过五组对照区分算法机制、能力变化和采样开销，并保留未改善及提前停止的结果。

**主要结果：** 同一400题上，SFT、Vanilla GRPO、四机制组合的严格正确率分别为 **16%、19%、21%**。组合方案较 SFT 高 **5 pts**、较 GRPO 高 **2 pts**（点估计）；与 GRPO 的差异未获统计显著性支持。GSM题来自官方 train 的预留划分。

## 系统与实现

| 模块 | 代码与职责 |
|---|---|
| 数据 | src/data：GSM8K处理、统计题生成、独立数值校验、分组隔离 |
| 奖励 | src/rewards/numeric.py：唯一最终标量、容差、格式与截断防护 |
| SFT | src/training/sft*.py：助手标签mask、LoRA、检查点验证 |
| GRPO审计 | grpo_trainer.py、grpo_math.py：旧/参考概率、损失与Token指标 |
| DAPO适配 | dapo_mechanisms.py：在线补采、长度奖励、非对称裁剪与Token损失接入 |
| 评测统计 | src/evaluation：冻结协议、逐题输出、配对统计与图表 |

固定SFT → G=4 Rollout → 严格奖励 → 可选在线筛选/补采 → 相对优势 → TRL裁剪目标与KL → LoRA更新 → 冻结评测。每批旧概率复用两次，参考策略为独立冻结的同一SFT副本。

- **GRPO：** 同题生成4个回答，组内标准化优势，固定旧策略概率复用两次更新，并以独立冻结的SFT模型提供KL参考。
- **Clip-Higher：** 将上侧裁剪epsilon从0.20调至0.28，下侧保持0.20。
- **Dynamic Sampling：** 依据原始二元正确性在线筛除无差异组，在次数与Token预算内补采；预算耗尽则在下一次优化器更新前停止。
- **Token损失与长度奖励：** 使用优化器批次全局有效Token分母，核对梯度累积缩放；对超过96 Token的回答施加线性惩罚，训练长度上限128 Token。

LoRA配置为r=8、alpha=16，作用于q/k/v/o投影，共2,293,760个可训练参数。使用BF16、SDPA、梯度检查点和微批梯度累积适配单卡；未采用量化、vLLM或分布式训练。

## 数据和协议

原v1统计题900条、28个模板族，按模板族划分SFT/RL/validation/test，标准答案由确定程序计算并独立校验。GSM8K官方train共7473条，固定版本与来源指纹。主SFT使用GSM1000条、统计200条，训练300步后导出验证loss选中的150步。RL共同池400题：GSM300、统计100。

最终评测400题：封存统计200题全部保留，另含GSM8K train的reserved题200道，**不是官方GSM8K test成绩**。相关数学结构出现在历史扩展开发中，不宣称完全未知结构泛化。原100题只作开发使用。最终评测后停止调参。

所有模型使用同一官方Non-thinking模板、256 Token、temperature=0.7、top_p=1、top_k=0、batch=4，每题采样一次。严格正确率、数值正确率、格式有效率、截断与成本分开记录。没有pass@8结果。

## 实验设计

| 组别 | 变化 | 实际更新步数 |
|---|---|---:|
| E0 | Vanilla GRPO，回答归一化，对称裁剪 | 100 |
| E1 | 仅上裁剪epsilon 0.20→0.28 | 100 |
| E2 | 仅在线Dynamic Sampling | 30，达到预定补采上限停止 |
| E3 | 仅全局有效Token归一化 | 100 |
| E4 | 四机制组合，包括超长奖励 | 100 |

各组固定初始SFT、RL池、LoRA、优化器、学习率1e-5与KL系数0.04；E4保留共同KL，是受控四机制适配，不是论文去KL的大规模配方。五组共同30步公平比较，四个100步终点另列。生成成本受限比较按Token而非准确率选择保存检查点，明确离散预算差。

## 真实结果

| 模型 | 全部400题 | GSM train-reserved/200 | 统计/200 |
|---|---:|---:|---:|
| Base | 9/400 (2.25%) | 8 | 1 |
| SFT | 64/400 (16.00%) | 61 | 3 |
| E0_step100 | 76/400 (19.00%) | 75 | 1 |
| E1_step100 | 80/400 (20.00%) | 78 | 2 |
| E2_step30 | 78/400 (19.50%) | 75 | 3 |
| E3_step100 | 81/400 (20.25%) | 75 | 6 |
| E4_step100 | 84/400 (21.00%) | 81 | 3 |

E4相对Vanilla点估计 **+2.00 pts**，题目级配对Bootstrap 95%区间[-1.25,5.25] pts跨0，不能宣称DAPO显著优于GRPO。E4相对SFT点估计 **+5.00 pts**，未调整区间[1.75,8.50] pts；14项探索性比较的Holm校正后p=0.0717，单种子不支持跨seed稳健结论。

E4接受训练的有效组比例100%，E0为38%，但总生成Token为44,832与16,157，约2.77倍。E1上侧有效裁剪仅约0.0096%，E4有53个接受回答触发长度惩罚。统计正确率仍低，实验结论采用机制分析路线，不包装成全面数学能力提升。

![真实训练奖励](reports/ablation_round1/figures/01_reward.png)
![有效组与成本](reports/ablation_round1/figures/03_effective_groups.png)
![GSM留出准确率](reports/ablation_round1/figures/06_gsm8k_accuracy.png)
![配对区间](reports/ablation_round1/figures/11_paired_intervals.png)

完整12检查点表、训练与成本曲线、Wilson区间、配对Bootstrap、McNemar与Holm校正见[实验报告](reports/ablation_round1/final_report.md)。完整原始回答保存在本地outputs/ablation_evaluation_round1，训练日志与代码快照保存在本地outputs/runs，未随公开仓库分发。

成本口径：汇总图与CSV的检查点Token列只累计至对应检查点；完整运行成本还包含后续尝试。E2第30步为17,876 Token，加上停止前未进入新更新的2,733 Token补采，合计20,609 Token。

## 项目结构

| 路径 | 内容 |
|---|---|
| `configs/` | 模型、数据、SFT、GRPO及E0–E4实验配置 |
| `src/data/`、`src/rewards/` | 数据生成/划分、独立答案校验与严格数值奖励 |
| `src/models/`、`src/training/` | 模型加载、LoRA、SFT、GRPO和DAPO-style机制 |
| `src/evaluation/` | 冻结评测、逐题保存、诊断与配对统计 |
| `scripts/` | 数据准备、训练、评测与报告入口 |
| `tests/` | 判题、损失、采样预算与评测协议检查 |
| `docs/` | 架构、算法协议和运行指南 |
| `reports/ablation_round1/` | 真实结果JSON/CSV、实验报告、11张图及错误样例 |

## 安装与数据准备

环境：Windows、Python 3.13、PyTorch 2.8.0+cu128、Transformers 4.57.1、TRL 0.23.1、PEFT 0.17.1、Accelerate 1.10.1。依赖锁文件为requirements.lock.windows-py313-cu128.txt；安装与基础训练见docs/training_guide.md。模型权重和虚拟环境不提交。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe scripts/00_validate_configs.py
.\.venv\Scripts\python.exe scripts/03_prepare_data.py --statistics full --gsm8k
```

模型固定为`Qwen/Qwen3-0.6B`的指定revision，见[模型配置](configs/model.yaml)。默认缓存为`D:/AIModels/HuggingFace`，新机器可按实际磁盘修改`model.hf_home`。GSM8K只获取官方train；统计题按模板族划分，不以模型答题成败筛选数据。

## 训练与评测

以下是已有模型缓存及数据时的SFT入口；新机器缺少缓存时，先按[运行指南](docs/training_guide.md)下载模型。

```powershell
.\.venv\Scripts\python.exe scripts/05_train_sft.py --config configs/sft_local.yaml
```

SFT完成后，从新生成的`adapter_metadata.json`读取真实适配器路径与哈希，更新`configs/grpo.yaml`的共同初始化；数据指纹也需与实际准备版本一致。配置保留原实验身份，不能将缺失的历史检查点视为已下载，也不能伪造哈希绕过检查。

**产物范围：** 公开仓库提供代码、配置、报告、CSV、结果JSON、图表和少量错误样例。完整处理后数据、评测JSONL、冻结计划、训练日志与模型/适配器检查点保留本地。克隆仓库即可阅读结果；执行完整审计、重新评测或重建报告，需要先准备对应原始产物，不能仅凭公开结果JSON重建审计证据。以下命令面向原实验的完整本地环境；新机器准备步骤见[运行指南](docs/training_guide.md)。

```powershell
.venv\Scripts\python.exe scripts/07_train_grpo.py --config configs/ablations/E0_100.yaml
.venv\Scripts\python.exe scripts/24_run_ablations.py --status
.venv\Scripts\python.exe scripts/26_evaluate_ablations.py --execute
.venv\Scripts\python.exe scripts/27_finalize_ablation_report.py
```

训练日志自动保存，批量运行入口提供中文进度；评测可中断后用同一命令续跑。已有完整运行会保留，配置、代码、数据或权重改变时应建立新实验版本。完整运行与迁移说明见[运行指南](docs/training_guide.md)。

## 验证与局限

覆盖严格奖励边界、不同长度和Padding损失、实际TRL梯度累积、补采预算与停止、生成配置回退、冻结测试ID及配对统计。所有正式运行有224个LoRA张量变化与重载证据；Vanilla与E4短程恢复通过同机逐位一致性校验。

局限包括单训练种子、每题单样本、较弱统计迁移、E2提前停止、成本匹配存在离散剩余、缺少独立E5长度消融，以及共享模板相关性。没有证实熵坍塌，也没有证明Clip-Higher单独改善探索。项目达到预算受限机制分析目标后停止扩展，不用最终测试集继续优化。

参考：[TRL 0.23.1](https://huggingface.co/docs/trl/v0.23.1/grpo_trainer)、[Open-R1](https://github.com/huggingface/open-r1)、[Qwen2.5-Math](https://github.com/QwenLM/Qwen2.5-Math)、[DAPO官方项目](https://dapo-sia.github.io/)、[论文](https://arxiv.org/abs/2503.14476)。

## 开源整合升级（2026-11-18）

本轮核对 TRL、reasoning-rl、Datawhale Agentic RL Lab 和 reasoning-gym 的实际源码及许可证，继续使用已验证的 TRL 0.23.1。新增官方源码/版本保护、Completion边界处理、逐Rollout奖励诊断，以及可选的 reasoning-gym 严格标量数据适配。独立评测改为显式传递采样参数，并核验保存实际生效值，防止模型默认top_p悄悄覆盖协议。历史实验数据和结论保持原样。

本轮4步真实GPU冒烟中，224个LoRA张量更新，保存重载逐位一致；独立评测入口验证通过。CPU回归242项通过。上述是功能验证，未新增正式性能提升结果；reasoning-gym 包安装/真实生成仍待执行。已有最终400题不再用于调参，后续先进行训练题信号探针。

参见[源码整合审查](reports/opensource_integration_audit.md)、[GRPO复现报告](reports/grpo_reproduction_report.md)、[数据与奖励报告](reports/data_reward_optimization.md)、[后续手动操作](reports/opensource_round1/manual_handoff.md)及[来源与贡献说明](THIRD_PARTY_NOTICES.md)。[学习路线](docs/opensource_integration_learning.md)按数据、奖励、优势、损失、机制和证据组织。

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not gpu and not integration" -q
.\.venv\Scripts\python.exe scripts/07_train_grpo.py --config configs/integration_round1/E0_smoke.yaml
```

新运行保存 `trl_compatibility.json`、`reward_diagnostics.jsonl` 及原有完整日志。新增代码会改变训练身份；旧运行的恢复须使用对应代码快照，不删除签名保护或修改原始记录。

## 统计题难度与训练信号先导

16题×8回答的训练题探针得到15/128严格正确、5/16有效组，截断仅1/128。进一步加入独立版本的140条精确小参数统计题，保持严格判题与原有数据，完成独立答案复算及E0/E4短程GPU验收。

同一SFT初始化的E0/E4各20步开发先导已完成，训练池224题，验证分为原统计28题、GSM12题和新统计28题。204条回答独立重判一致；两组均有224个LoRA张量更新及逐位重载证据。

| 检查点 | 原统计/28 | GSM/12 | 新简单统计/28 | 全部/68 |
|---|---:|---:|---:|---:|
| SFT | 0 | 5 | 10 | 15 |
| E0，20步 | 0 | 5 | 9 | 14 |
| E4，20步 | 0 | 4 | 9 | 13 |

E4接受后有效组100%，但生成6621 Token，对比E0的2585 Token为2.56倍，训练耗时约2.51倍。本先导未观察到准确率收益；不继续扩大这一0.6B配方。小开发集、单种子和组合机制不足以推断DAPO普遍更差，新增简单题也不能证明原统计能力改善。旧400题未用于本轮调参。

详见[已完成先导分析与真实曲线](reports/curriculum_round1/completed_analysis.md)、[探针分析](reports/curriculum_round1/probe_analysis.md)和[数据与训练验收](reports/curriculum_round1/stage_report.md)。

## Math-1.5B候选SFT能力关卡

复用本地已有的Qwen2.5-Math-1.5B-Instruct缓存，沿用Transformers Trainer与PEFT。准备1120条SFT（统计560、GSM560）、独立内部监控64条，与外部开发验证68题按ID、题面和统计参数隔离。真实2步GPU冒烟已完成：224个LoRA张量更新、参数/logits重载一致，峰值allocated约3.84 GiB。另进程完成2题adapter评测接口验证；128 Token冒烟上限下两题均截断，不作能力结论。

120步SFT及训练前后各68题评测已完成，内部监控loss由2.5767降至1.8335，选中120步；224个LoRA张量更新及逐位重载通过。严格FINAL_ANSWER得分均0/68，独立数值诊断45/68→47/68，原统计15/28→14/28。模型主要输出boxed答案，预先冻结的资格检查为do_not_start_RL，不能宣称数学能力提升。完整审计和曲线见[已完成SFT分析](reports/math_sft_round1/completed_analysis.md)。该greedy/1024 Token协议与0.6B先导不同，不能作纯模型规模因果比较。

## 直接复用参考组件（2026-11-23）

直接抽取Datawhale固定版本的数学提示构造、boxed提取和超长惩罚代码，保留Apache许可证，核对函数AST与上游一致。独立协议datawhale_boxed_scalar_v1增加唯一末尾标量、混合答案、截断和原数值容差检查；使用0/1标量奖励，未执行上游math_verify或PyTRIO。来源及适配区别见[第三方声明](THIRD_PARTY_NOTICES.md)。超长函数已测试，本阶段尚未用于新的RL训练。

旧分数与失败关卡保持原样。新入口先做训练题奖励信号验证，每条记录同时保存新协议和旧协议评分，不能将协议切换解释成模型提升。309项CPU回归通过，含真实TRL奖励接口调用；短程GPU因60秒预算停止，保存3条/595 Token，每回答12秒导致全部截断，尚未证明有效训练信号。1.5B GRPO显存与参数更新、完整新协议评测/消融均待验证。

下一项为8题×4回答的完整训练题探针，1024 Token/回答、120秒/回答、900秒单次软预算，支持同命令恢复。只读已隔离的RL题，不使用旧最终400题调参。运行观察和完成标志见[参考接入验收](reports/reference_round1/stage_report.md)和[当前人工交接](reports/reference_round1/manual_handoff.md)。

```powershell
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py --check-only
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py
```
