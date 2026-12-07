# StatReason-RL开发进度

## 当前交付状态：正式实验已冻结，文档整理完成（2026-12-05）

最新项目首页为 `README.md`，原 README 完整内容归档在 `README.history.md`，不再使用历史先导结果替代 1.5B 正式实验。正式混合数据实验入口、前置依赖、代码阅读顺序及原始证据位置汇总到 `docs/mixed_reproduction_guide.md`；`docs/resume_materials.md` 与 `docs/interview_guide.md` 顶部更新为本轮正式结果和口述稿（个人材料继续保留本地）。README 七策略 42 项 Pass@1/4/8 指标已逐项与原始结果 JSON 核对，两套评估均 `all_complete=true`。已调整 `.gitignore` 以允许正式汇总报告和复现指南随代码发布，原始数据、检查点、训练轨迹和预测仍不进入 Git。训练入口、模型、冻结计划、原始预测均未改动。本轮不再安排训练或测试，不自动提交或推送；下方仅保留历史开发日志，不应继续执行其中已完成的人工操作。

## 两套官方测试子集七组均完成（2026-12-05）

MATH 七组均完成70题×8抽，各560回答，共3920条；GSM8K七组7168条，总计198题、11,088条真实评估回答。重新核对两套冻结身份、脚本及权重、面板哈希、七组题序和抽样数、原始记录重算指标及配对区间全部通过。MATH原始5000题，固定七题型×五等级各2题；实际记录排除1条规范化重复/重合、90条gold不合格，选出70题且无额外gold自检失败。MATH Base/GRPO100/Dynamic100/FullDAPO100/GRPO200/ClipHigher200/TokenLoss200的Pass@1为42.50%/43.75%/43.21%/43.04%/43.75%/45.71%/45.89%，Pass@8为72.86%/71.43%/70.00%/65.71%/70.00%/75.71%/71.43%。TokenLoss200相对同阶段GRPO200的MATH Pass@1 +2.14pp（题级分层配对95%区间[+0.36,+3.93]），GSM8K则-2.25pp；ClipHigher200两套Pass@8最高（92.97%、75.71%），相对同阶段GRPO的区间尚需谨慎解释。FullDAPO100相对GRPO100的MATH Pass@8 -5.71pp（[-10.00,-1.43]），无稳定统一优势。完整最终结论、训练成本、不确定性、难度分层与简历真实指标见 `reports/gsm8k_reproduction/final_frozen_evaluation.md`。正式实验阶段已结束，保留全部冻结策略与原始结果，不再根据正式测试调训练；尚未修改README或提交外部仓库。

## GSM8K 官方七组评估完成、MATH 独立评估准备（2026-12-05）

固定128题、每题8抽的七策略GSM8K官方子集评估完整，七组各1024答，共7168条，结果 `outputs/frozen_gsm8k_test_v1/results.json`，`all_complete=true`。Base/GRPO100/FullDAPO100/GRPO200/Dynamic100/ClipHigher200/TokenLoss200的Pass@1依次52.54%/54.98%/55.37%/60.35%/55.47%/60.06%/58.11%；Pass@4 77.34%/76.56%/76.56%/85.16%/82.03%/85.94%/82.03%；Pass@8 87.50%/85.16%/86.72%/91.41%/89.06%/92.97%/86.72%。GRPO200最高单次准确率，较Base +7.81pp（题级配对95%区间[+4.59,+11.13]）；Clip-Higher200最高Pass@8，较Base +5.47pp、较同阶段GRPO200 +1.56pp（[-2.34,+6.25]），不能宣称该机制显著提升。Dynamic100对GRPO100 Pass@1 +0.49pp、Pass@8 +3.91pp（区间[-0.78,+9.38]）；FullDAPO100对GRPO100 +0.39pp/+1.56pp，未证实稳定优势；TokenLoss200对GRPO200 -2.25pp/-4.69pp。保留所有预注册策略，不按测试成绩调训练或筛题，不混淆不同训练步数与原参考DAPO对GRPO结果。

新增 `scripts/68_evaluate_frozen_math.py`，继续使用GSM首次官方测试前冻结的七个模型和同一模型/采样/判分环境，正式MATH test固定revision共5000原始题、七类×Level1–5各2题（70道可核验分层子集，含未用于混合训练的Level4–5）。按固定题号SHA排序排除与7473 GSM train、7500 MATH train、已冻结128 GSM评估题及test内规范化精确重复；预先定义唯一完整box、prompt≤1024、gold符号自检通过的资格规则，记载排除，不根据模型输出选题。每题8抽（2×4）、同温度.8、max1024、原Math-Verify独立worker与严格终止boxed判分，技术核验错误中止而非记错。报告总体平衡分层、难度、题型、Pass@1/4/8、token/截断和分层题级配对bootstrap；非全5000题或自然难度分布。`plan`及8项相关CPU测试通过，已冻结身份，尚未下载/读取本轮MATH test。用户先执行 `.\.venv\Scripts\python.exe scripts/68_evaluate_frozen_math.py run --suite core`，4×70×8=2240回答，预计约3–4.5小时（MATH长度和符号判题成本影响）；余下3个预冻结策略用 `--suite ablations` 或一次 `--suite all` 共3920回答。支持逐题续跑，结果 `outputs/frozen_math_test_v1/results.json`。全部完成后整理最终实验报告，不重新训练。

## 官方 GSM8K 128题核心四模型评估完成（2026-12-04）

用户已完成 `scripts/67_evaluate_frozen_gsm8k.py run --suite core`。固定官方128题（原1319题规范化题面与训练集/测试集内重复核查排除0题），每策略8抽，共4,096回答，四策略每题8抽齐全，结果于12-03 03:12保存。Base/GRPO100/FullDAPO100/GRPO200 pass@1 为52.54%（538/1024）/54.98%（563/1024）/55.37%（567/1024）/60.35%（618/1024），pass@4 77.34%/76.56%/76.56%/85.16%，pass@8 87.50%/85.16%/86.72%/91.41%。GRPO200对Base pass@1 +7.81pp（题级配对95%区间[+4.59,+11.13]），pass@8 +3.91pp（[-0.78,+9.38]）；FullDAPO100对同阶段GRPO100 pass@1 +0.39pp（[-2.34,+3.13]）、pass@8 +1.56pp（[-3.91,+7.03]），未证实DAPO更优。区分官方128题子集与此前53题开发面板，不能将两者直接比较。

当前Dynamic100、ClipHigher200、TokenLoss200尚未评估（0/128各），已在首次读取官方测试前冻结权重与比较对。用户继续执行 `.\.venv\Scripts\python.exe scripts/67_evaluate_frozen_gsm8k.py run --suite ablations`，新增3×128×8=3072回答，复用已完成核心结果与同一固定题集，预计3.5–4.5小时；可逐题续跑，无需训练或重跑核心四组。完成后再安排独立MATH测试与最终报告整理。

## 完整 DAPO 实测、冻结模型并进入官方 GSM8K 评估（2026-12-02）

用户完成 `scripts/66_run_mixed_full_dapo.py run`，同原GRPO50完整父checkpoint累计至100步、追加50更新/25完整rollout、150混合组/600更新回答；342候选组/1368生成回答（150接受、192拒绝，候选接受率43.86%），466,826全部生成token、248,440丢弃、218,386提交、0接受未提交，未用130,177预算。224个LoRA张量变化，172.79分钟、峰值allocated约5.37 GiB。候选账本、原/整形奖励、优势、全部预算、checkpoint adapter SHA、224 AdamW step100与scheduler step100重新核验通过。原53题开发面板 Base/GRPO100/Dynamic100/FullDAPO100整体pass@1 65.57%/68.40%/70.75%/69.34%；FullDAPO对GRPO100 +0.94pp（配对95%区间[-4.72,+6.13]），对Dynamic100 -1.42pp（[-6.60,+3.77]），整体pass@4 90.57%（与Dynamic100相同）；GSM8K 74.22%、MATH 61.90%。单位有效组成本GRPO 2,802.83 / Dynamic 2,840.57 / FullDAPO 3,112.17，完整DAPO较GRPO增加11.04%，全部生成token约为其2.35倍。MATH训练提交200回答中22条被长度惩罚，5条正确回答也受惩罚，属于风险诊断，不能单独归因准确率下降。未达到参考截图中完整DAPO显著增加pass@1或减少成本的效果，不继续投入6–7小时扩至200或依据重复使用的53题开发集反复调配方。

新增 `scripts/67_evaluate_frozen_gsm8k.py`，将在首次读取本轮官方测试数据前冻结七个策略（Base、GRPO100、FullDAPO100、GRPO200、Dynamic100、ClipHigher200、TokenLoss200）、模型revision/权重/adapter配置、版本、判分协议和配对比较。真实 `plan` 已完成并写入 `outputs/frozen_gsm8k_test_v1/frozen_policies.json`，未下载/读取official test。按OpenAI GSM8K固定revision的1319道官方test，以固定seed42的题号散列排序，排除与7473官方GSM train和7500官方MATH train规范化题面完全重合及test内重复，固定128题；不按模型表现选题，不因为判分结果改变题集。每题8抽（2×4批，固定逐题/组种子、temperature .8、max1024），主判分V2，另保留V1严格格式；Pass@1为8抽平均单次成功率、Pass@4前4抽、Pass@8至少1次成功；题目级配对区间。支持逐题恢复，仅对完整策略汇总。计划及7项相关CPU测试通过。先执行核心四模型（4×128×8=4096回答），预计4–6小时，命令 `.\.venv\Scripts\python.exe scripts/67_evaluate_frozen_gsm8k.py run --suite core`。如网络失败保留冻结身份和旧数据，用户正常环境重试。余下3个消融已事前冻结，后续用 `--suite ablations` 补齐（总7168回答），不依据官方测试结果重选模型或训练配方；后续再安排预先冻结的独立MATH评估。结果 `outputs/frozen_gsm8k_test_v1/results.json`，明确为官方测试集固定子集而非完整1319题benchmark。

## Token-level Loss 长程实测、完整 DAPO 阶段准备（2026-12-02）

用户完成 `scripts/65_run_mixed_token_loss.py run`，同原GRPO50父checkpoint追加150次更新至200（450题/1800回答、613,762生成token、218混合组、224个LoRA张量变化，186.99分钟、峰值allocated 5.35 GiB）；源轨迹、导出adapter、AdamW 224状态step200及scheduler step200核验通过。原53题开发面板Base/GRPO200/TokenLoss200整体pass@1 65.57%/73.58%/72.17%，E3相对GRPO -1.42pp（题目级配对95%区间[-5.66,+2.83]），GSM8K 79.69%→74.22%，MATH 64.29%→69.05%，整体pass@4 88.68%→92.45%（+3.77pp，区间[0.00,+9.43]）。51–60与191–200熵0.1422→0.1215，末窗高于GRPO200 0.1142；未证明稳定性或整体准确率显著提高。训练生成token减少0.63%，混合组215→218。评估513–896长度桶正确率9/20→10/16（45%→62.5%，MATH 5/15→8/12），两策略长度桶样本不同且分母很小，只作诊断，不宣称确定的长回复因果收益。保留E3作为组合组成部分。

新增 `scripts/66_run_mixed_full_dapo.py`，E4 从共同原GRPO50完整checkpoint追加最多50步至100，与已完成Dynamic100共享冻结的全部150初始槽位、4,290候补、每槽20–32次总候选及597,003生成token预算；同GRPO100的学习率、KL、初始权重、G4×6、reuse2及评测协议。四项机制全启用：Clip-Higher上侧.28/下侧.20；原始二值奖励全同组拒绝/补采；native `loss_type=dapo`；896–1024长度线性整形。候选选择按未整形正确性（不让纯长度差异使全错/全对组入选），优势用整形reward，另外记录被惩罚正确答案、截断、raw/shaped曲线，避免误标。完整候选成本、未提交与重放token继续纳入预算，早停按实际步数而非宣称100。原53题复用Base/GRPO100/Dynamic100，达100才进行等更新比较（E1/E3为200步，不作不等步结论）。选择100步关卡是因为此前完整DAPO等预算低步数下降且动态采样成本高，先确认组合方向再决定是否扩至200。`plan`和13项相关CPU测试通过，GPU未执行。用户运行 `.\.venv\Scripts\python.exe scripts/66_run_mixed_full_dapo.py run`，预计3–4小时依拒绝率，结果 `outputs/mixed_full_dapo_stage100_v1/results.json`。不读官方test，保留以后的独立Pass@1/8评估。

## Dynamic Sampling 阶段100完成、Token-level Loss 长程准备（2026-12-01）

用户完成 `scripts/64_run_mixed_dynamic_sampling.py run`，共同50步后实际再50更新至100（25完整rollout、150混合组/600进入更新回答），317个候选组/1268生成回答（150接受、167拒绝），全部候选426,086 token（212,227丢弃、213,859提交、0接受未提交），未耗尽597,003上限；224个LoRA张量变化，197.65分钟、峰值allocated 5.35 GiB。候选序号、真实二值reward、优势、提交关系、分层替换、预算及adapter/AdamW 224状态step100/scheduler step100核验全部通过。候选接受率47.32%，已提交有效组150/150（100%）；对原GRPO50→100真实71/150（47.33%），有效组数量+111.27%。全生成token 199,001→426,086（+114.11%），每有效组2,802.83→2,840.57（+1.35%），没有单位生成成本降低证据，不把100%接受组混合当作采样效率提升。

原53题开发面板Base/GRPO100/Dynamic100整体pass@1 65.57%/68.40%/70.75%，动态对相同步数GRPO +2.36pp（配对95%区间[-1.42,+6.60]），GSM8K 72.66%→75.78%、MATH 61.90%→63.10%、pass@4 88.68%→90.57%。方向正向但未确证泛化提升；考虑该分支再追加100步预计约6–7小时且生成成本超过两倍，暂不单独扩为200步，保留等100步单机制结果，优先完成Token-level Loss和完整DAPO。后续完整实验如需论证节省更新次数，应对预设准确率阈值而非因预算/成本停止的实际步数进行比较。

新增 `scripts/65_run_mixed_token_loss.py`，E3从同一原GRPO50完整checkpoint续训至200步，固定450新增独立题、1800回答、G4×6/reuse2、上下裁剪.20、V1+符号reward与原生优化器等，唯一核心配置变更 `loss_type=grpo→dapo`，即已完成token的全rollout归一化（不是启用完整DAPO）；不启用动态采样或长度惩罚。保留每10步熵、零方差、KL、裁剪、token成本，并新增按回复长度分桶（1–256/257–512/513–896/897–1024）的正确率、截断、token与理论相对归一化权重（非实测梯度范数），训练侧严格V1、评估侧统一V2/符号。实测原生TRL拆24个microbatch后均保留六组的全部有效token分母，计划及9项专项CPU测试通过。尚未启动GPU，用户运行 `.\.venv\Scripts\python.exe scripts/65_run_mixed_token_loss.py run`，预计3.5–4.5小时（上一Clip-Higher实际训练3.11小时另加评测），结果 `outputs/mixed_token_loss_long_v1/results.json`。不读取官方test、保留所有旧权重和结果。

## Dynamic Sampling 单机制阶段准备完成（2026-12-01）

新增 `scripts/64_run_mixed_dynamic_sampling.py`，E2单机制按原GRPO50完整checkpoint原生恢复，继续预先冻结的600题序第151–300题对应槽位、计划再50次更新至100；每个rollout仍6题×4回答、reuse2，原GRPO损失、上下裁剪.20、V1+符号奖励、KL及学习率保持不变，不加入Clip-Higher或长度惩罚。记录二值奖励全部相同的候选组（全对/全错）及替换组；每槽位用完全排他的训练候补池，按GSM8K域/MATH难度匹配，排除完整600题序、开发与留出面板、冒烟/探针及之前DAPO的已采样题。冻结4,290道候补，单槽含原题共20–32次候选；只让6个完整混合组进入更新，不允许不满批次触发优化器。

生成预算上限597,003 token（原50→100真实199,001的3倍），按每4抽最坏4,096 token提前预留，记录全部已落盘候选、丢弃、接受未提交及重放的费用。达100步时等更新数比较；若预算或候补提前耗尽则按真实偶数步结束，不假冒100步。成本比较使用相同已完成步数的GRPO前缀，原50→100阶段71个有效组、199,001 token（2,802.83 token/有效组）；Dynamic目标150有效组，实际总费用除真实提交组，不能把已接受组100%混合直接视为生成成本下降。复核同一53题面板，每策略4抽，原Base和GRPO100结果复用；若早停则准确率是不同更新数的探索性比较。全部10项专项CPU测试及plan通过，尚未运行GPU。用户执行 `.\.venv\Scripts\python.exe scripts/64_run_mixed_dynamic_sampling.py run`，预计2–3.5小时（依候选拒绝率而变，最长预算约3倍生成成本），结果 `outputs/mixed_dynamic_sampling_v1/results.json`。完成后决定是否扩到200，保留旧实验与官方test。

## Clip-Higher 长程单机制完成（2026-12-01）

用户完成 `scripts/63_run_mixed_clip_higher.py run`，前50步与原GRPO共享，后150步实际训练450题/1800回答、615,721生成token、214个混合组，224个LoRA张量更新，186.63分钟、峰值allocated约5.36 GiB。原生恢复轨迹、adapter SHA、AdamW 224状态step200、scheduler last_epoch200重新核验通过。连接中断后已恢复原Windows项目访问；旧文件及权重保持不变。

同一53题开发面板 Base/GRPO200/ClipHigher200 整体pass@1 为65.57%/73.58%/74.06%（139/156/157，分母212答），Clip-Higher对原GRPO +0.47pp（配对95%区间[-3.77,+5.19]），GSM8K同为79.69%，MATH 64.29%→65.48%，整体pass@4 88.68%→90.57%，GSM8K pass@4 93.75%→96.88%。上侧实际裁剪均值0.03910%→0.01778%（相对下降54.53%），追加生成token仅减少0.31%，混合组215→214。51–60与191–200熵均值0.1369→0.1054，末窗低于GRPO的0.1142，不能声称Clip-Higher阻止熵坍塌或证明准确率显著提高。保留该机制结果，不再重复调裁剪阈值追求好数字。

下一项计划为 Dynamic Sampling 单机制 E2：仍以共同GRPO50及原vanilla配置为控制（上侧.20、GRPO loss、无长度惩罚），在线拒绝原始二值奖励全同的组、按同域/难度从预先冻结的训练专用候补池补采，记录全部候选/丢弃/已更新token；不能使用开发集挑选题目。长程动态补采成本预计高于普通GRPO，建议先完成50个新增更新的阶段以对照GRPO100，并依据真实完成步数、有效组单位生成成本、准确率再决定是否扩至200。等更新数与等生成预算的结论分别表述，不人为制造参考图的结果。本次尚未准备新入口或执行下一阶段GPU训练。

## Vanilla GRPO 200步完成、长程 Clip-Higher 消融准备（2026-12-01）

用户完成阶段200：累计200次更新、600独立题、2400回答、820,931训练生成token、293/600混合组；阶段100→200新增100步、300题、1200回答、418,634 token、144/300混合组，224个LoRA张量相对阶段100变化，新增训练163.47分钟，峰值allocated 5.37 GiB。源轨迹、最终权重SHA、AdamW 224个状态step200和scheduler last_epoch200重新审计通过。原53题开发面板 Base/GRPO50/100/200 pass@1 65.57%/67.45%/68.40%/73.58%，200步对Base +8.02pp（题目级配对95%区间[+2.36,+13.68]），GSM8K 70.31%→79.69%（+9.38pp），MATH 58.33%→64.29%（+5.95pp）。整体pass@4维持88.68%。这是单种子反复监控的开发面板结果，非最终官方test，不能把GRPO对Base增益混同参考截图的DAPO对GRPO增益。

熵10步窗口从0.1437（1–10）降至0.1142（191–200），降20.53%，160步窗口零方差达到66.67%、末窗60%，但窗口仍波动，没有两阶段持续熵坍塌的充分证据；上侧实际裁剪比例约0.019–0.061%，Clip-Higher在当前低裁剪占比下可能影响有限。原GSM8K开发集pass@4已93.75%，继续追加采样时pass@8上升空间有限，最终评价必须冻结更大的未用官方测试面板，不能刻意改变统计口径追求参考图+10pp。

新增 `scripts/63_run_mixed_clip_higher.py`，第一项长程受控消融：同一原始checkpoint-50、同样600题冻结序列、原生AdamW/scheduler/RNG恢复、G4×6/reuse2、V1+数学符号判分，追加150更新至200，唯一区别epsilon_high .20→.28、下侧.20不变；原200步基线与新分支共享前50步，比较51–200而非冒充全200步从零单机制实验。阶段100的optimizer已随checkpoint保留策略清理，因此不假设可原生从其恢复；不修改旧文件。全程核验恢复权重/optimizer/scheduler和题序，保存相同10步熵、KL、裁剪与零方差轨迹，评测原53题/212回答并复用Base及GRPO200预测，分别统计实际生成token及配对区间。`plan`与6项专项CPU测试通过，尚未执行GPU。用户运行 `.\.venv\Scripts\python.exe scripts/63_run_mixed_clip_higher.py run`，预估3.5–4.5小时，结果 `outputs/mixed_clip_higher_long_v1/results.json`。后续根据实际机制结果推进受控动态采样、token-level loss与完整DAPO，不将预算耗尽的低步数视为训练效率提升。

## Vanilla GRPO 100步完成、继续至200步（2026-11-30）

用户完成 `scripts/62_scale_mixed_grpo.py run --target 100`。原50步检查点成功原生恢复，追加50次更新、150题/600回答、199,001生成token、71/150混合组及224个adapter张量变化；训练60.81分钟、峰值allocated 5.35 GiB。累计100步、300独立题/1200回答、402,297生成token、149/300混合组。检查全部新rollout、advantage、optimizer trace及10步窗口与status一致，checkpoint-100 adapter与导出SHA一致，AdamW 224状态均step100，scheduler last_epoch100，`plan --target 200`通过。

原53题开发面板 Base/GRPO50/GRPO100整体pass@1 65.57%/67.45%/68.40%，GSM8K 70.31%/71.88%/72.66%，MATH 58.33%/60.71%/61.90%，整体pass@4 88.68%/86.79%/88.68%。100步对Base +2.83pp（题目级95%区间[-2.37,+8.02]），对50步 +0.94pp（[-4.72,+7.08]），无明确退化或已确证的稳定增益。推理token 78,659→76,162（对50步-3.17%）。仅为原开发集监控，未复测保留53题留出面板或官方test。

当前10步窗口熵1–10 0.1437、51–60 0.1493、91–100 0.1179；追加阶段前后熵均值下降21.03%，零方差组窗口40%→56.67%（1–10到41–50），之后在40–60%间波动，91–100为50%，尚不能视为参考图的65–68%持续高位或两阶段坍塌。追加阶段MATH Level1/2/3混合组1/5、7/30、9/15，Level2与前期的65%不同，提示小样本分层信号会随题序及训练变化；不事后调整冻结序列，后续机制对照另外诊断采样。保持同一GRPO基线、现有超参和600题冻结序列，继续到200步以覆盖参考长程150步节点。用户运行 `.\.venv\Scripts\python.exe scripts/62_scale_mixed_grpo.py run --target 200`，自动从checkpoint-100原生恢复，仅新增100次更新、300新题/1200回答（200 GSM、MATH 10/60/30 Level1/2/3），预计2–2.5小时含评测，关键结果 `outputs/mixed_grpo_scaled_v1/stage200/results.json`。保留阶段100导出，不重跑前100步；200步后再按长程实测决定Clip-Higher、动态采样及后续五组消融的方案。

## 独立留出验证完成、参考图长程基线续训（2026-11-30）

用户完成 `scripts/61_evaluate_mixed_holdout.py run`，53题×4抽×3策略共636回答。新留出面板 Base/GRPO V1/V2 pass@1 61.32%（130/212）/65.09%（138/212）/59.91%（127/212），pass@4 同为81.13%。V1 对 Base +3.77pp（题目级95%区间[-1.42,+8.96]），V2 对 Base -1.42pp（[-6.60,+3.77]），次要对照 V2 对 V1 -5.19pp（[-9.91,-0.94]），GSM8K 差 -7.81pp（69/128 vs79/128），MATH差 -1.19pp。原开发+留出106题的描述性合计 Base 269/424=63.44%、V1 281/424=66.27%、V2 270/424=63.68%；但这不是全新的独立测试。选择原 V1 作下一轮长程分支，保留 V2 数学判分为诊断，不能因为训练标签更宽松就认定 V2 更优，也不能据单种子小样本证明 V1 普遍优于 V2。冻结本次留出结果，不再用其选择后续检查点。

用户补发清晰参考截图，明确项目目标：长程 vanilla GRPO 的熵及零方差变化、Clip-Higher 稳定性、Dynamic Sampling 效率、Token-level Loss、Overlong Reward Shaping 及五组消融；参考叙述中完整 DAPO 相比 vanilla GRPO 在 GSM8K pass@1/8 +7.5/+10pp，动态采样训练步数减少46%。原始代码/样本/评价口径未知；这些是对照目标而非本项目已有结果。不得把本项目因预算提前停止的22/50步算成有效训练加速，不人为制造熵坍塌。当前前50步10步窗口熵 0.1437→0.1431、零方差组40.0%→56.7%，与参考的初始熵及零方差值不同。先观察100/200步真实趋势，后续最终评估加入同一固定GSM8K测试题的8抽 pass@8，按等更新及等生成预算分别解释；暂不重跑完整DAPO。

新增 `scripts/62_scale_mixed_grpo.py`：原V1 checkpoint-50 的 adapter SHA与评测导出完全一致，原AdamW 224状态均step50、scheduler last_epoch50，训练参数、adapter/optimizer/scheduler/RNG完整。冻结600独立题顺序（原150前缀+450新题），新增题从5400候选池中排除已用题、冒烟/探针/验证及DAPO已记录采样；新增MATH按10/60/30% Level1/2/3，题序确定无重叠。目标100步先新增150题/600回答（100 GSM、MATH 5/30/15），再根据原开发集监控决定是否续至200。原生Trainer恢复与现有固定LR策略，首个新rollout核对题序、父adapter、optimizer全部步数及scheduler；每个rollout核对题序。10步窗口记录真实组零方差、熵、KL、裁剪、回复长度、截断及token成本，连接原50步日志。专项7项CPU测试（包括原生RepeatSampler+Accelerate跳过50/60/100/198步的正确题组）、计划及旧50步指标汇总通过；尚未实际续训，不宣称GPU恢复已通过。用户执行 `.\.venv\Scripts\python.exe scripts/62_scale_mixed_grpo.py run --target 100`，预估新增训练80分钟+评测约20分钟（1.5–2小时），结果 `outputs/mixed_grpo_scaled_v1/stage100/results.json`。不重跑原50步、不改旧文件、保留官方test。

## V2 奖励对照完成、冻结模型的独立留出验证（2026-11-30）

用户已完成 `scripts/60_train_mixed_reward_v2.py run`；50次更新、25个rollout、150独立题/600回答、72/150混合组、201,380生成token、224个LoRA张量变化，81.91分钟，峰值allocated 5.35 GiB。原53题开发面板的 Base / GRPO / DAPO / GRPO_V2 pass@1 为65.57% / 67.45% / 62.74% / 67.45%，pass@4为88.68% / 86.79% / 81.13% / 88.68%。V2对GRPO的 GSM8K 为71.88%→72.66%（+1题回答），MATH 60.71%→59.52%（-1题回答），整体差0pp（题目级配对95%区间[-4.72,+5.19]pp）。V2对Base +1.89pp（区间[-1.89,+5.66]），没有确证稳定提升。推理生成token 78,659→74,433（相对原GRPO -5.37%），训练token 203,296→201,380（-0.94%）；V2训练中的74个单位格式误判得到修正。V2奖励语义更符合统一评测，暂定为后续优化的优先方案，不声称显著优于V1。

V2训练MATH Level1/2/3的混合组分别为1/10、13/20、8/20，原GRPO分别2/10、13/20、11/20。V2每个混合组采样token约11,410 / 2,495 / 5,569，Level2具备较好的有效信号/成本，但样本较少，只用于提出后续训练课程先验，不证明最优比例。V2熵前后十步0.1394→0.1418、平均KL 0.000347、平均上裁剪比例0.0364%，未见已证实的熵坍塌。主要瓶颈仍可能是50步只接触150题、原始严格奖励及训练信号分布，不能仅凭低KL断定学习率不当。

为减少重复在同一开发面板上的调参，新增 `scripts/61_evaluate_mixed_holdout.py`，从原106题冻结验证池取尚未参与这些混合实验评测的完整补集53题（32 GSM8K+21 MATH、每类别×Level1–3各1题），核验与训练池5400题、冒烟/探针及旧开发面板的规范化题目键零重叠。冻结Base/GRPO/GRPO_V2权重及判分、seed、1024长度和每题4抽协议；主比较预先固定V2对Base，原GRPO为次要诊断。`plan`和5项相关CPU测试通过，待用户运行 `.\.venv\Scripts\python.exe scripts/61_evaluate_mixed_holdout.py run`，只生成636个评测回答，无训练，约45–60分钟，可逐题续跑。结果 `outputs/mixed_holdout_v1/results.json`。并非官方test，不作为后续无限调参目标。

用户进一步要求尽可能靠近原参考截图表现。计划从50步小规模反复比较转向有控制的训练规模扩展：先验证目前V2是否出现明显退化；在未出现明显负向证据且奖励审计可靠的条件下，拟固定V2并利用既有50步权重/可恢复状态，分阶段扩至100、200次更新（最多600独立训练题/2400回答，而非150/600），新增题按固定种子无重复取样，优先MATH Level2、保留Level1/3；用已有开发面板监控训练及稳定性，不继续在留出面板上选择检查点。该计划尚未实现或执行，不承诺达到截图未知的精确指标；官方test仅在最终方案冻结后进行。

## 等预算 DAPO 完成、奖励对齐 GRPO 准备（2026-11-30）

用户完成 `scripts/59_run_mixed_dapo_budget.py run`。实际 22 次更新、11 个完整 rollout，142 个候选/70 个 V1 混合候选、66 个进入更新的混合组。生成 199,975/203,296 token（98.37% 上限），其中拒绝 101,443、接受但未进入完整更新 4,546、实际提交 93,986；剩余 3,321 小于下一候选 4,096 的保守预留，按预算正常结束。224 个 LoRA 张量变化，训练64.80分钟，峰值 allocated 5.38 GiB。53题同评测 GSM V2/MATH symbolic pass@1：Base 65.57%、GRPO 67.45%、DAPO 62.74%；整体 pass@4 88.68%、86.79%、81.13%。DAPO 相对 GRPO 的 pass@1 -4.72pp，题目级95%区间[-9.43,0.00]pp，单种子尚不能证明机制普遍有害，但本地生成预算下没有收益；暂不扩大 DAPO。单位有效组生成成本 2,606.36→3,029.92 token（+16.25%），更新减少56%。

同轨迹 GSM8K 奖励诊断：此前 GRPO V1 183/400、V2 258/400；本轮 DAPO 候选 V1 146/340、V2 226/340，恢复的80条均为严格末尾格式失败。已提交的44个 GSM8K V1混合组里14个在 V2 下成为全同组（31.82%），说明严格奖励可能将单位后缀差异误当成数学能力差异。不能用离线重判直接推断训练收益；需单变量验证。MATH 保留符号奖励。

已新增 `src/training/mixed_reward_v2.py` 与 `scripts/60_train_mixed_reward_v2.py`：与冻结混合 GRPO 相同原始初始化、150题题序、50更新、G4×6、reuse2、1024 token、TRL GRPO 损失/裁剪/KL/采样配置，仅 GSM8K 二值训练奖励 V1→保守 V2，保留V1诊断，不做动态补采或长度惩罚。沿用53题开发评测（只新增212回答），比较 Base/GRPO/DAPO/GRPO_V2、实际 token 及配对区间。`plan` 通过，43项相关CPU测试通过，未启动新GPU训练。用户运行 `.\.venv\Scripts\python.exe scripts/60_train_mixed_reward_v2.py run`，输出 `outputs/mixed_reward_v2_v1/results.json`。先判断奖励对齐能否提高数学正确性，再决定扩展训练与独立留出评估；仍未读取官方 test。

## 混合 GRPO 50 步完成、等生成预算 DAPO 准备（2026-11-30）

用户已完成 `scripts/58_train_mixed_mid.py run`，50 次优化器更新、150独立题/600回答、78/150混合组（两个数据域各52%）、203,296生成 token、224张量实际变化、峰值 allocated 5.35 GiB、训练79.16分钟。53题同口径开发集 Base→GRPO：整体 V2/符号 pass@1 65.57%→67.45%（+1.89pp，题目级95%区间[-3.30,+7.55]），GSM8K 70.31%→71.88%，MATH 58.33%→60.71%，整体 pass@4 88.68%→86.79%。未证明稳定提升；熵前后10步均值0.1437→0.1431、上侧有效裁剪0.0331%，未出现已证实熵坍塌。GSM8K 用 V1 训练 183/400、V2离线诊断258/400，对应混合组52/100与41/100；MATH 122/200、13截断，19条长度>896、其中2条严格正确。旧与新开发面板不同，不直接比较效果。数据/权重/训练轨迹及原结果重新核对通过。

新增 `src/training/mixed_group_dapo.py` 与 `scripts/59_run_mixed_dapo_budget.py`，从同一原Base独立初始化，复用固定初始题调度与53题评测，动态按原始正确性拒绝全对/全错并在同性数据域、同MATH level内补采（每初始题预分配15个不重复备选，16次总尝试）；Clip-Higher=0.28，native token-level DAPO loss，896–1024软惩罚。最大计划50步，硬生成预算=GRPO实际203,296 token，拒绝/恢复重放/不完整rollout的已记录token均计入；每候选按最坏4096预留，预算不足停止，不对未填满6组更新。比较实际步数与成本，而非声称等步/equal compute（仅等生成预算）。CPU `plan` 和5项专项验证通过（含拒绝整形后非零方差但原正确性全同、预算耗尽不返回不完整batch），尚未执行GPU。等待用户运行 `.\.venv\Scripts\python.exe scripts/59_run_mixed_dapo_budget.py run`，只额外评测DAPO 212回答，复用Base/GRPO；结果 `outputs/mixed_dapo_budget_v1/results.json`。预计1.5–2小时，依实际补采与长度变化。未读官方test、未扩大旧200步。详见 `reports/gsm8k_reproduction/reference_alignment_v2.md`。

## 多题 GRPO 冒烟完成、中期基线准备（2026-11-29）

用户已完成 `scripts/57_smoke_mixed_grpo.py run`：6题/24回答、两次优化器更新、3/6 混合组、10,465 生成 token、224 个 LoRA 张量变化，导出校验通过，峰值 allocated 4.92 GiB，212.47 秒。两个 MATH 组均全错但无截断，三个混合组来自 GSM8K；样本仅两道 MATH，不能据此判定混合数据失败。原始记录 `outputs/mixed_grpo_smoke_v1/status.json` 与 `sessions/*/multi_groups.jsonl`。新增 `scripts/58_train_mixed_mid.py`：从相同 Base 重新初始化（不接着冒烟权重），固定 50 次更新、25 rollouts、每轮 4 GSM+2 MATH、G4、max1024、复用2，共150独立题/600回答；MATH 10/20/20题 Level1/2/3，排除冒烟六题。新固定 53 道开发题（32 GSM+21 MATH）每种策略4次采样，Base/GRPO 各212回答；主指标 GSM V2/MATH symbolic pass@1，另报 pass@4、题目级配对区间及 GSM V1。`plan` 成功、三项专项 CPU 测试（含实际 TRL RepeatSampler 重复顺序）通过。未启动中期 GPU 训练，等待用户运行 `.\.venv\Scripts\python.exe scripts/58_train_mixed_mid.py run`，每10步 checkpoint，训练与评测阶段分进程，逐题续跑。按冒烟与探针估计合计2–2.5小时（实际取决于长度/负载）。结果 `outputs/mixed_grpo_mid_v1/results.json`。先检查稳定性和真实收益，不提前启动 DAPO 或正式 test。

## 混合 rollout 探针完成、训练池构建及多题 GRPO 冒烟准备（2026-11-29）

用户已完成 `scripts/55_probe_mixed_rollouts.py run`，33 道训练池诊断题（12 GSM8K、21 MATH），264 条回答，实际生成 1,239.98 秒、峰值 allocated 3.11 GiB。Math-Verify 校准实际 15/15 已知用例、280/280 gold 自比较通过。相同轨迹 512/1024 预算下：GSM8K 39/96→42/96、截断 5→0；MATH 80/168→98/168、截断 50→8；整体 correct 119→140、生成 token 94,714→106,686。用相同 1024 轨迹划分 G4 两组得到 30/66 混合组，G8 得 19/33，每混合组 token 分别 3,556.20/5,615.05；选 G4、1024，不将重放视为 G8 实际训练。新增 `scripts/56_prepare_mixed_pool.py`，已完成 3,600 GSM8K + 1,800 MATH 的 5,400 题训练池、64+42 的 106 题独立开发池，MATH train 分级 300/700/800，1,842 条已入选 MATH gold 全部真实自比较通过，排除3条解析失败与1条超长候选；最大 prompt 947 token，未读 official test，数据与 manifest 在 `data/processed/statreason-mixed-v1/`。

已新增 `src/rewards/mixed_math_bridge.py`、`src/training/mixed_group_grpo.py`、`scripts/57_smoke_mixed_grpo.py`；采用 6 个独立题组（4 GSM8K+2 MATH）× G4 =24 回答的单轮 rollout，逐组生成以控制显存，再聚合 mask/旧概率/优势及 token 总数，复用 TRL native GRPO 两次更新；GSM8K 训练沿用 V1，MATH 使用隔离 CPU 验证器，运行异常停止而不是误记为0。固定设计、真实跨虚拟环境验证器预检和两项合并/奖励路由 CPU 测试已完成，尚未开始 GPU 实际更新。等待用户运行 `.\.venv\Scripts\python.exe scripts/57_smoke_mixed_grpo.py run`，结果 `outputs/mixed_grpo_smoke_v1/status.json`；完成后核查组内优势、实际 LoRA 更新、显存和耗时，决定多题中期训练预算。不启动旧 200 步。详见 `reports/gsm8k_reproduction/reference_alignment_v2.md`。

## MATH 数据审计完成，准备数学验证器（2026-11-29）

用户已经下载固定 revision 的 MATH 官方 train 七类共 7,500 题，候选文件哈希复核通过、未读 test。5,734 条标量可解析、1,762 条需要数学验证器、4 条不完整；114 条多框、1 条重复，与 GSM8K RL/validation 重叠 0。Level 4–5 占 53.25%，优先探针 Level 1–3，而非全量均匀混合。新增独立 CPU 数学验证器校准模块和入口 `scripts/54_audit_math_verify.py`，15 个已知等价/非等价/格式拒绝例及 280 个分层真实 gold，`plan` 与 12 项专项 CPU 测试已通过。Math-Verify 0.9.0 的 Windows 内置超时存在已知问题，使用独立进程外部超时，保留现有训练环境及 V1/V2。等待用户创建 `outputs/math_verify_env`、安装 `math-verify[antlr4_13_2]==0.9.0` 并执行 `.\outputs\math_verify_env\Scripts\python.exe scripts/54_audit_math_verify.py audit`。结果保存 `outputs/math_verify_reference_v1/audit.json`，之后依真实校准确定混合数据与采样探针。详见[对齐记录](gsm8k_reproduction/reference_alignment_v2.md)。

## 参考截图重新对齐与 MATH 数据源（2026-11-29）

用户已完成 DAPO E4 50 步：统一 V2 pass@1 61.72%（与 GRPO 持平，相对 Base +4.30 个百分点），pass@8 90.63%（GRPO 93.75%），E4 25/25 混合组、总生成 66,793 token、18.42 分钟，E0 12/25、29,576 token、7.61 分钟。不扩展旧 200 步配置。重新核对原参考截图，确认作者使用 Qwen2.5-0.5B/1.5B-Instruct+LoRA、GSM8K 和 MATH，因而保留现有 1.5B，不直接改用上游 3B 全参。新增 MATH 源审计模块及 `scripts/53_prepare_reference_math.py`：固定 `EleutherAI/hendrycks_math` 七类官方 train 共预期 7,500 行，区别标量与需要数学等价验证的答案，不涉及 test，`plan` 和四项专项 CPU 测试通过。尝试下载被系统代理权限拒绝，尚无 MATH 数据产物。等待用户执行 `.\.venv\Scripts\python.exe scripts/53_prepare_reference_math.py prepare`；完成后读取 `data/processed/statreason-reference-math-v1/manifest.json`，再依结果设计奖励、长度和 G=8 探针。详见[对齐记录](gsm8k_reproduction/reference_alignment_v2.md)。

## GRPO 奖励 V1/V2 50 步对照（2026-11-29）

用户已完成 `scripts/51_run_reward_v2_mid.py run`。两臂各 50 步、224 个变化张量、相同初始权重与训练题调度。新 32 题的 768 条评测回答、200 条训练回答及 100 个优化器步已通过 `scripts/52_run_dapo_mid.py plan` 重新核查。统一 V2 口径的 Base/V1-GRPO/V2-GRPO pass@1 为 57.42% / 61.72% / 60.16%，V1-GRPO 相对 Base +4.30 个百分点、题目级 95% 区间 [+0.78, +7.81]；V2-GRPO 相对 V1-GRPO −1.56 个百分点、区间跨零。选择 V1 作下一轮训练奖励、V2 继续作为评测协议，仍不启动 200 步正式训练。新增 50 步 E4 对照入口 `.\.venv\Scripts\python.exe scripts/52_run_dapo_mid.py run`，已固定同一开发面板并复用 Base 与 V1-GRPO 结果。等待用户运行，结果保存 `outputs/gsm8k_dapo_mid_v1/results.json`。详见[中期对照报告](gsm8k_reproduction/reward_v2_mid_results.md)。

## 奖励 V2 离线验证（2026-11-28）

暂停原提示 200 步正式训练，优先处理奖励误判。新增独立 `src/rewards/reference_math_v2.py` 与 `scripts/50_replay_reward_v2.py`，不修改冻结的 V1 评分、训练器或历史产物。在 960 条原评测回答、344 条训练回答、86 个候选组上完成回放。原提示合并 20 题时，Base/E0/E4 的正确数由 74/81/72 变为 100/102/98（各 160 条），仅是新判分口径，非模型训练收益。原提示训练混合组由 39/58 变为 35/58，说明部分原奖励差异由格式导致。CPU 回归 361 passed、1 deselected（含 TRL 实际 CPU 奖励调用）。详细结果见[奖励 V2 离线重放](gsm8k_reproduction/reward_v2_replay.md)。已准备 V1/V2 各 50 步 GRPO 中期对照，`scripts/51_run_reward_v2_mid.py plan` 已成功固定 4,000 条训练题及另外 32 条开发题。等待用户运行 `.\.venv\Scripts\python.exe scripts/51_run_reward_v2_mid.py run`，支持断点续跑；结束后优先查看 `outputs/gsm8k_reward_v2_mid_v1/results.json`。正式实验及新中期训练尚未启动。

## GRPO-Zero 迁移（2026-11-28）

已检查 policy-gradient/GRPO-Zero 的固定版本，复核旧先导 100 个优化步和 576 条评测回答。历史 58 个训练候选组的额外格式奖励重放只增加 3 个纯格式差异组。第一轮同种子 Base 提示比较完成，严格正确数从 26/48 降为 15/48。第二轮改用一个具体输出示例，独立建立 4,000 题训练输入及另外 8 道固定验证题，两种输入的逐题分词检查通过。脚本 45、46、47 的作用、原始结果路径和完整命令见[迁移报告](gsm8k_reproduction/grpo_zero_transfer.md)。原 200 步正式实验仍未启动。

第二轮 Base 配对推理全部完成，原提示 20/64，完整示例 34/64，pass@8 都是 7/8。GPU smoke 已完成，E0 首组全对，前两步权重没有变化；E4 在线补采得到混合组，两个优化步后 224 个张量改变。已从一份经过校验的 E0 checkpoint-2 副本恢复，实际运行至第 6 步，224 个张量改变。CPU 回归为 321 passed、1 deselected。最近执行 `scripts/47_grpo_zero_example.py probe`、`scripts/47_grpo_zero_example.py smoke`、`scripts/46_replay_grpo_zero_reward.py --plot` 及 `scripts/44_audit_gsm8k_results.py --profile pilot`。

恢复后已补齐新 8 题的两个旧权重对照并执行 `scripts/46_replay_grpo_zero_reward.py --controls`。E0 25/64、E4 21/64；合并两批 20 题后分别 81/160 与 72/160，pass@1 差 −5.63 个百分点，区间跨零。核验数据和原始回答在 `outputs/grpo_zero_example_v1/pilot/pilot_control/`。

用户已完成 `scripts/47_grpo_zero_example.py pilot`，使用示例训练的新 E0/E4 均完成 20 步、224 个 LoRA 张量改变且导出权重哈希一致。独立重新评分 384 条评测回答、112 条新训练回答，检查 40 个优化器步，均与保存结果相符。在相同 8 题和原评测提示下，原训练提示 E0/E4 为 25/64、21/64，使用示例训练后为 17/64、18/64；两组均未观察到绝对准确率改善。新 E4 把接受的混合组比例从 E0 的 7/10 提高到 10/10，但总生成 token 从 12,713 增至 23,399，平均每混合组成本也上升。示例目前只在冻结 Base 的推理探针中显示正向结果，不将其宣称为 RL 训练收益。详见[迁移报告](gsm8k_reproduction/grpo_zero_transfer.md)。建议本轮不扩展示例训练，回到冻结的原提示 formal 配方，优先完成 E0/E4 两个核心组，每组 200 步，正式评测使用预定 128 道官方 test；其余三个消融组后续补齐。当前正式训练尚未开始。

## 当前状态（2026-11-28）

本地标准 Instruct-1.5B 的 pilot 已由用户执行完毕，五组各 20 步，合计 100 次更新；12 道验证题、Base 加五个 adapter 共 576 条评测回答。新增 `scripts/44_audit_gsm8k_results.py --profile pilot` 独立核验成功。真实结果和机制分析见 [pilot_analysis.md](gsm8k_reproduction/pilot_analysis.md)。E4 相对 E0 的 pass@1 低 5.21 个百分点（配对区间跨 0），接受组有效比例从 60% 到 100%，每有效组生成 token 减少约 33.52%，总 token 增加约 10.81%。正式配置保持原预设。

已执行 `.venv/Scripts/python.exe scripts/43_reproduce_gsm8k.py plan --profile formal` 与 `prepare-model --profile formal`，计划和标准模型 SHA-256 校验成功。本机按 pilot 同模型速度外推训练+评测约 10.42 小时。正式 5×200 步未启动，由用户在本机 `python scripts/43_reproduce_gsm8k.py all --profile formal` 或云卡执行；见[运行指南](gsm8k_reproduction/runbook.md)。用户回报完成后，读取正式产物并运行核验脚本的 formal 模式，比较长程熵、裁剪、有效组与独立 test 子集 pass@k，整理项目结论及简历。历史下载失败已解决。

## 当前状态（2026-11-27）

更新：用户已启动本机 pilot，E0 加载权重时 HTTP 连接被重置（10054）。只读检查发现缓存已保存 6 个配置/分词器文件及 954,204,160 字节的权重分片，pilot 仅有 identity.json，实际更新 0 步。当前 Codex 对权重地址的只读 HEAD 遭系统拒绝（10013）。入口 `scripts/43_reproduce_gsm8k.py all --profile pilot` 现先续传并核对官方 SHA-256，再开始训练，临时 HTTP 传输失败最多尝试 3 次。也可用 `prepare-model --profile pilot` 单独完成下载。由用户在原 PyCharm 终端重跑原命令。下一次先检查实际缓存和 pilot 产物。

用户改为优先复现截图的 GSM8K 五组消融，使用 TRL，不再以手写 GRPO 为本轮目标。正式模型固定 Qwen2.5-1.5B-Instruct，权重 revision、训练配置和划分哈希在 `configs/gsm8k_reproduction.json`。本地已完成五组 Math-1.5B GPU 功能验证，当前等待用户启动标准 Instruct 先导或正式训练。旧 SFT、旧消融及新协议探针均保留。

- 上轮 `reports/reference_round1/manual_probe_index.json` 实际已完成，重新对 32 个原始回答独立打分与原 summary 一致。8 组中 2 个混合组，13/32 正确；唯一一道 GSM8K 为 2/4。
- 新增 `scripts/43_reproduce_gsm8k.py`、训练和独立评测模块、双配置先导/正式实验以及单卡 Linux 命令。复用 Datawhale 奖励组件，训练/损失/旧策略/参考概率使用 TRL。
- 实际执行 `scripts/43_reproduce_gsm8k.py train --profile smoke`、`evaluate --profile smoke` 及正式 `plan`。本机每组 2 步，各 224 个张量改变，合计 7,210 个训练 token，约 3.84 GiB 峰值显存。重载后的六种策略各生成 8 个回答，验证样本仅 1 题。训练和评测的所有回答已从文本重新核分。见[本轮实测](gsm8k_reproduction/local_results.md)。
- CPU 回归 `.venv/Scripts/python.exe -m pytest -m "not gpu and not integration" -q --junitxml=reports/gsm8k_reproduction/cpu_tests.xml` 得到 315 passed，1 deselected。云运行包 `reports/gsm8k_reproduction/gsm8k_reproduction.zip` 在干净临时目录验包，正式 plan 读到 4,000 条训练数据，6 项专项测试通过。Linux 云运行和真实断电后的正式恢复仍待用户环境验证。
- 本地没有缓存标准 1.5B-Instruct，当前执行进程请求 Hugging Face 返回 WinError 10013。可用运行包在自选云 GPU 上执行 `bash scripts/run_gsm8k_cloud.sh formal`；本地 Windows 用户终端也可运行 `.venv/Scripts/python.exe scripts/43_reproduce_gsm8k.py all --profile formal`。短程可选 `pilot`。尚未产生费用。完整步骤见[运行指南](gsm8k_reproduction/runbook.md)。
- 用户回报运行结束后先读对应 `outputs/gsm8k_reproduction/{pilot,formal}/results.json`、各 arm 的 status、rollout 及预测明细。核对真实步数、mixed 组成本、熵/裁剪与 pass@k，正式等步结果再比较配对区间，最后更新学习文档与简历素材。

## 历史状态（2026-11-23）

环境已恢复，Datawhale参考协议接入、309项CPU回归、部分短GPU验证及运行前冻结检查已完成。当前等待用户执行的是 **8题×4回答的参考boxed协议训练题探针**，不是重跑SFT或0.6B先导。完整探针尚未启动，没有创建reports/reference_round1/manual_probe_index.json；本轮原生协议RL训练也没有启动。

### 已完成的关键证据

- Math SFT批次`outputs/batches/math15b_sft_gate_20261118T145523Z_d7aefd6e`为completed。实际120步、内部loss选中120步，训练run `outputs/runs/math15b_sft_pilot120_20261118T150527Z_4ed8cf19`；224个LoRA张量更新、参数/logits重载一致。前后136条回答重新判题、评测adapter与导出权重核验通过。严格FINAL_ANSWER前后均0/68，数值诊断45/68→47/68，原统计15/28→14/28；旧资格关卡保持do_not_start_RL，不宣称能力提升。
- 独立SFT分析由`scripts/39_analyze_math_sft.py`再次核验，最新目录`reports/math_sft_round1/analysis_20261123T074157Z_214e7556`，latest_analysis.json定位；公开摘要completed_analysis.md及figures/sft_diagnostics.png已保存。未重跑模型SFT或旧最终400题。
- 用户要求“加大参考项目权重，结果不好可直接参考使用代码”已纳入实施。直接抽取Datawhale固定revision `75fbe27f94593501bff5dbd4dd99998fc8e4d3b1`的build_prompt_tokens、extract_last_boxed、soft_overlong_penalty和QUESTION_SUFFIX，存放src/third_party/datawhale_dapo.py；完整Apache许可证在THIRD_PARTY_LICENSES。固定版本上游2个Python源码与LICENSE快照已保存，函数和常量AST与上游一致，来源清单在reports/reference_round1/source_manifest.json。reasoning-rl仍只参考原理，未复制无明确许可证的代码；未调用PyTRIO。
- 独立协议datawhale_boxed_scalar_v1：同一标量语法/容差、唯一末尾答案、多答案/混合协议拒绝、EOS截断检查。0/1奖励与上游±1/math_verify不同，不宣称完全相同的奖励语义。修复boxed后额外右括号可能绕过末尾检查的问题并测试。旧numeric.py未修改，旧分数不重写。
- ReferenceMathReward可直接作为TRL自定义reward_func，已在真实安装的TRL 0.23.1上用微型CPU模型初始化GRPOTrainer并调用_calculate_rewards验证。只是接口测试，没有把它计为GRPO训练；策略损失仍由成熟TRL承担。
- `scripts/41_probe_reference_baseline.py`与configs/reference_round1/probe.yaml在上次断线时未保存，本次已补齐。支持默认完整探针的同命令恢复、--check-only/--plan-only/--status、启动前源码快照、逐回答fsync记录、部分尾行备份修复、身份和采样参数检查、完成后不重启GPU；每次进程的时间追加sessions.jsonl。--smoke每次创建短运行，不是正式探针的恢复命令。
- 新GPU短运行`outputs/runs/reference_boxed_smoke_20261123T074158Z_33921ba4`计划2×2，实际因60秒软预算停止，保存3条/595 Token，耗时68.6556秒，allocated 3125132800 bytes（约2.91 GiB）。每条12秒生成预算，三条均无EOS并截断、奖励0；仅1个完整组，另1组不计有效组分母。状态budget_stopped如实保留，不能当成有效RL奖励信号或完整4条验证。
- 短GPU后仅澄清超时消息、补充逐进程成本记录/返回成本指标及CPU奖励回调；已测生成/判题代码路径与verify_boxed_completion函数AST保持一致。原源码快照不改动。不重复短GPU来挑更好结果。独立复核了其prompt、Token解码、停止原因、截断与生成Token成本。
- 正式探针选择来自已核对的原RL共4400条，7统计任务各1题+GSM1题，固定seed，不按答对/答错筛题；SFT/内部监控池及外部68题的ID/题面/统计参数重合为0，未读取旧最终测试正文。7道选中统计标准答案独立复算通过。题型均衡探针不代表自然训练分布。
- 最终CPU回归309 passed、1 GPU标记测试从CPU回归排除，耗时14.66秒，XML位于reports/reference_round1/cpu_tests.xml。新增TRL接口测试中错误异常类型断言已改正，最终回归通过。数学旧判题、损失、采样、数据隔离及新协议边界均通过。
- `scripts/42_prepare_reference_probe.py`已实际运行，冻结上游AST/许可证、独立审计与GPU记录、82个源码/测试文件、30个输入（含模型、adapter、数据、配置）。readiness.ready只表示可由用户运行信号探针，不表示有训练资格或收益。`41 --check-only`通过，`--plan-only`显示8×4/1024 Token/ready true，`--status`为not_started。
- 对旧136条回答的boxed兼容性检查另存retrospective_compatibility.json，得到45/47条可接受数值，和旧严格0/0分同时保留；这是同一批回答的协议比较，不是新生成、SFT效果或模型提升。
- README、来源声明、开源审查、GRPO/数据报告、当前交接已更新。未提交/推送GitHub，未覆盖检查点/训练日志，RL-learn用户目录未改动，未安装新依赖或租用GPU。

### 当前未完成与阻塞

1. 完整8×4原生协议探针属于较长生成，按用户规则等待手动执行。现在仅证明功能路径，尚未证明有效组充足；不能宣称新协议GRPO完成。
2. Math-1.5B的GRPO显存、LoRA RL参数更新、新协议独立评测与五组消融未验证。旧0.6B的430步正式消融/4800条预测与后续20步开发先导均已完成，不能和新协议混合报分，也不再扩展已无收益的0.6B配方。
3. reasoning-gym原网络安装问题仍未解决，当前路线不依赖该包，没有重试安装或产生费用。
4. 小开发集、单训练种子、共享模板、旧最终集已消费等局限不变。G=4不能报告pass@8；没有新增多seed、E5或正式性能提升成果。

### 当前用户执行的完整命令

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py
```

配置为32条回答、每回答最多1024 Token/120秒、每次900秒软预算；预算检查在新回答开始前，已开始回答可能使总时长略超出。中断或budget_stopped后运行同一命令，已保存回答不重生成；不要传--smoke，也不要改源码/数据/依赖/配置或删除签名。已返回回答成本包含恢复前记录，各次进程时间追加sessions.jsonl；强制终止且未返回的生成成本不可精确观测。

总索引在正式启动后创建于reports/reference_round1/manual_probe_index.json，指向outputs/runs/reference_boxed_signal_*/。完成标志：status completed、completed_answers 32，summary.json中completed_groups/expected_groups均为8。reward全0或全对也属于可分析的真实结果，不表示流程失败。

回复“参考探针运行完了，继续”后，先读本节、实际索引、全部32条回答、summary和身份信息，再核对奖励、组内优势、格式、截断、成本与题组隔离。只有出现足够的有效信号才准备短程GRPO与显存验证；不自动扩大长训练，不调整旧评分或放宽容差。完整交接格式见[manual_handoff.md](reference_round1/manual_handoff.md)。

### 最近执行的命令与实际结果

```powershell
.\.venv\Scripts\python.exe scripts/39_analyze_math_sft.py
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py --smoke
.\.venv\Scripts\python.exe -m pytest -m "not gpu and not integration" -q --junitxml=reports/reference_round1/cpu_tests.xml
.\.venv\Scripts\python.exe scripts/42_prepare_reference_probe.py
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py --check-only
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py --plan-only
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py --status
```

依次：SFT审计一致；GPU保存3条后预算停止（exit 2，不假装完整通过）；309通过/1排除；来源AST、许可证、数据/模型/adapter与输入冻结通过；检查通过且未启动GPU；ready true；not_started。当前没有长任务在执行。

## 历史记录（以下不是当前待办）

## 环境恢复检查点（2026-11-23，优先于历史状态）

已从环境断开恢复。实际确认：Math SFT120步及前后136条评测已完成，旧FINAL_ANSWER关卡为do_not_start_RL；独立数值诊断45/68→47/68，严格均0/68。用户明确要求加大参考项目权重，已移植Datawhale的提示构造、boxed提取及超长惩罚，采用新编号协议，不覆盖旧分数。上轮相关33项测试通过，尚非本次全量结果。

中断时scripts/41_probe_reference_baseline.py与configs/reference_round1/probe.yaml没有保存；已存在reference_probe.py、reference_math.py和第三方代码/许可证。当前补齐入口、严格边界/隔离与恢复检查，随后做CPU全量测试和2×2短程GPU功能探针。正式8×4参考探针尚未启动，后续较长运行仍交用户执行。不要重跑旧SFT、旧先导或旧协议GPU诊断。

本轮readiness、来源声明、README、交接和进度的最终状态尚待验收后写回。当前不是可交付的正式探针状态。

## 当前状态（2026-11-18，最高优先级）

已从“余额用完暂停”恢复，用户完成的16×8探针、E0/E4各20步先导及204条验证均已核验。当前等待用户运行Math-1.5B的120步SFT与前后各68题能力关卡；正式长任务尚未启动。不要重跑旧探针、旧先导或已完成的GPU冒烟。下方历史记录中的“未运行”“等待探针”是过去状态，以本节及实际索引为准。

### 本次已经完成

- 0.6B先导批次：`outputs/batches/exact_curriculum_pilot_20261118T075510Z_a4744cf7`；`reports/curriculum_round1/manual_pilot_index.json`为completed。两组真实各20步、224个LoRA张量变化、参考冻结/独立loss/adapter重载均核验；204条回答重新判题一致。
- 开发验证原统计/GSM/新简单统计分别为SFT 0/5/10、E0 0/5/9、E4 0/4/9（分母28/12/28，总分15/14/13）。原统计均0/28。E4候选19组接受10组、接受后100%有效；6621生成Token相对E0的2585为2.56倍，训练187.36秒相对74.71秒为2.51倍；丢弃3739 Token。没有观察到本轮验证收益，不扩大同配方到五组长训练。
- `scripts/36_analyze_curriculum_pilot.py`已对实际日志生成奖励、熵、有效组、上下裁剪、长度、截断、成本、KL八面板图。最新原始分析为`reports/curriculum_round1/analysis_20261118T083227Z_92060ea8`，由latest_analysis.json定位；公开摘要为`completed_analysis.md`，图为`figures/training_diagnostics.png`，与原分析图字节相同。
- Math候选复用`outputs/model_cache`已有Qwen/Qwen2.5-Math-1.5B-Instruct revision aafeb0fc6f22cbf0eaeed126eff8be45b0360a35；没有重新下载模型。
- `scripts/37_prepare_math_sft.py`、`configs/math_sft_round1/`与独立版本`data/processed/statreason-math-sft-v1`已准备。1120 SFT=560统计+560GSM，监控64=56统计+8GSM，与外部68按ID/题面/统计参数隔离；过滤仅依据内容重合，未按模型奖励筛题。1184条标签审计、统计答案独立复算通过。最长实际训练序列523、配置上限768，101646监督Token。旧数据版本保留。
- Math真实2步SFT冒烟`outputs/runs/math15b_sft_memory_smoke_20261118T083313Z_640881f6`：224个LoRA张量更新、2179072个可训练参数、参数/logits重载逐位一致；allocated 4123446272 bytes（3.84 GiB），reserved约4.18 GiB；训练1.40秒，整进程18.89秒。源快照与当前训练实现一致，实际选中训练集与准备记录一致。
- 独立adapter接口评测`outputs/evaluations/adapter_development_20261118T143329Z_a82b9ac2`完成2条，模型/adapter身份及实际生成参数核验通过。128 Token小预算下均截断、合计256 Token；这是功能验收，不能当作完整1024 Token关卡成绩。
- `scripts/38_run_math_sft.py`已实现基础68题评测→独立120步SFT→选中权重68题评测→分来源/配对报告。源码/配置/输入哈希保护、逐阶段日志、检查点恢复、已完成任务no-op、实际执行/最佳检查点步数区分均已实现。`src/evaluation/math_sft_report.py`严格分数与boxed数值诊断分开。
- `configs/math_sft_round1/gate.json`在长任务前冻结：原统计严格至少4/28、全体格式率≥80%、截断率≤20%、原统计数值诊断不低于基础模型。只决定是否继续RL信号/显存检查，不是显著性或模型提升证明，不自动启动RL。
- CPU回归最终262 passed、1个GPU标记测试从CPU回归排除，耗时13.93秒，XML为`reports/math_sft_round1/cpu_tests.xml`。新增报告生成、提示篡改拒绝、完成任务不重启GPU等测试通过。开发中新加测试的语法与辅助函数引用错误已修正，最终全量回归通过。
- `reports/math_sft_round1/stage_evidence.json`与readiness.json已保存，冻结77个源码/测试文件及36个输入（含完整缓存模型SHA256），状态ready仅指可由用户运行。`38 --check-only`通过；`--plan-only`为ready true；`--status`为not_started。没有创建正式manual_sft_index或启动长训练。
- README、GRPO/数据报告、阶段验收、手动交接已更新，旧先导交接明确标记完成。未提交/推送GitHub，原检查点与训练日志未覆盖，用户RL-learn目录未改动。

### 当前阻塞与未完成

1. 按用户“长时间训练由我执行”的规则，等待手动运行Math SFT能力关卡；120步、基础/后评测136条、资格结果均未完成，不能假定成功。
2. Math双模型1.5B GRPO显存、在线奖励差异与正式五组机制消融尚未验证。正式共同模型仍是已有0.6B，候选SFT不等于切换主模型。
3. reasoning-gym原安装网络/代理WinError 10013未解决；未重试，当前自建数据路线不依赖该包。未申请云GPU、付费或账户授权。
4. 当前验证均为开发集；旧400题已经消费，不重新用于调参。单训练种子、共享模板、小开发样本的局限保留；未新增正式pass@8、多seed或E5成果。

### 用户接下来执行的完整命令

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv\Scripts\python.exe scripts/38_run_math_sft.py
```

严格交接格式与运行观察/恢复方式见[manual_handoff.md](math_sft_round1/manual_handoff.md)。正常完成最后输出`Status: completed. Gate: ... Report: ...`。Gate为do_not_start_RL也是检查完成的有效负结果。总索引在正式启动后创建于`reports/math_sft_round1/manual_sft_index.json`，所有阶段路径由索引定位，日志/报告在`outputs/batches/math15b_sft_gate_*/`。

用户回复“SFT运行完了，继续”后，先读本节、索引、实际run状态与136条回答，核验参数/重载/实际步数及所选检查点，区分格式改善与数学解题改善；达标才继续准备短程RL信号与显存验证。失败时保留目录并提供当前阶段和日志最后30行。没有完整检查点时不伪造续训，不绕过签名。

### 最近执行与结果

```powershell
.\.venv\Scripts\python.exe scripts/34_evaluate_adapter.py --config reports/math_sft_round1/evaluation_smoke_config.yaml --adapter outputs/runs/math15b_sft_memory_smoke_20261118T083313Z_640881f6/adapter --mode non-thinking
.\.venv\Scripts\python.exe -m pytest -m "not gpu and not integration" -q --junitxml=reports/math_sft_round1/cpu_tests.xml
.\.venv\Scripts\python.exe scripts/38_run_math_sft.py --check-only
.\.venv\Scripts\python.exe scripts/38_run_math_sft.py --plan-only
.\.venv\Scripts\python.exe scripts/38_run_math_sft.py --status
```

依次为：2条功能评测完成；262 passed、1 deselected；全部冻结校验通过且未启动GPU阶段；ready true；not_started。Readiness与数据快照已保存，不重跑训练来获取更好结果。



## 暂停恢复检查点（2026-11-18，当前最高优先级）

已收到“余额用完暂停，现在继续”。实际文件核验：E0/E4各20步先导及204条验证均已完成，0.6B先导未显示收益（SFT/E0/E4为15/14/13，原统计均0/28）；不要再运行旧先导或旧探针。

暂停前已完成scripts/36独立分析与真实曲线，latest_analysis.json指向reports/curriculum_round1/analysis_20261118T083227Z_92060ea8。Math-1.5B候选缓存实际在outputs/model_cache，不需重新下载。新SFT数据1120条=统计560+GSM560，内部监控64题与外部68题已隔离；脚本37与configs/math_sft_round1已准备。

Math真实2步SFT冒烟已完成：outputs/runs/math15b_sft_memory_smoke_20261118T083313Z_640881f6，224个LoRA张量更新、重载一致，峰值allocated约3.84 GiB。不要重复训练该冒烟。

恢复后正在补齐：scripts/38_run_math_sft.py、src/evaluation/math_sft_report.py、能力关卡、测试、独立评测接口验收与readiness/交接文档。完整120步SFT与前后68题评测尚未执行，应在验收完成后由用户运行。此检查点完成前，不把入口视为已验证可交付。下方“最新状态”和历史记录是旧阶段状态。

## 最新状态（2026-11-18，优先于下方历史记录）

用户已完成16组×8回答探针，本轮已读取真实输出继续开发。当前等待执行的是 **E0/E4各20步先导和自动验证**，不是重新执行旧探针。

### 本轮已完成

- 实际探针目录：outputs/runs/rl_signal_probe_20261118T071929Z_a9579741。128回答重新判题、身份/奖励/优势/有效采样参数和14条统计标准答案均通过；严格正确15/128、有效5/16、全错11组、截断1/128、9879 Token。
- 错误分类：98条解析成功但数值错、14条格式/解析失败、1条截断、15条正确。当前主要问题是计算/公式能力与难度匹配；不放宽容差、不把旧最终400题拿来调参。
- 新增src/data/exact_curriculum.py：7任务精确小参数课程，112条RL、28条validation。140题独立NumPy/SciPy标准答案复算全部通过，未按模型奖励筛单题；原数据保留。
- 新数据使用独立source，训练/验证题面与参数隔离但共享模板，明确不声称模板外泛化；它不是reasoning-gym生成结果，原代理阻塞尚未解除。
- 新7组×4回答短探针完成：10/28严格正确、11/28数值诊断正确、3/7混合组、1/28截断；只验证可学习信号，不与旧探针当作性能提升比较。
- 配置冻结于configs/curriculum_round1：同一0.6B SFT，224题训练池=112新统计+84GSM+28原统计；E0/E4各计划20步，生成上限256，G=4，复用2次，LR=1e-5，beta=.04。RL指纹6f4b5df62a96c72623d168a7a8178d1846e7cd01db640fd26508064059f14994。
- 验证池68题=原统计28+GSM12+新统计28，训练与验证不重叠，按来源分开报告。只使用validation，不新增最终测试访问。
- E0新数据真实冒烟：outputs/runs/exact_v1_e0_smoke4_20261118T073626Z_bd8e0d16，4步、443生成Token、224个LoRA张量变化、独立loss误差0、参数/logits重载逐位一致。
- E4真实冒烟：outputs/runs/exact_v1_e4_smoke_20261118T073741Z_9b1ad59a，2步、555生成Token、224张量更新、独立loss误差0、重载一致；拒绝全对组172 Token，补采383 Token获得混合组，上下裁剪均实际触发。
- 保留失败的2步E0冒烟：outputs/runs/exact_v1_e0_smoke_20261118T073437Z_e6a8fe31。首组全对、优势0、无LoRA变化，因此参数验收拒绝；未删除日志或包装成功。
- 跨来源独立评测接口：outputs/evaluations/adapter_development_20261118T073946Z_70e5e2ed，1道GSM+1道新统计题完成，实际生成参数核验通过。不是完整68题成绩。
- 最终CPU回归253 passed，1个GPU测试被CPU筛选排除。reports/curriculum_round1/cpu_tests.xml与stage_evidence.json保存真实结果。
- scripts/35_run_curriculum_pilot.py已准备：先SFT验证，再E0训练/验证，再E4训练/验证；自动日志、阶段指针、检查点恢复与配对Bootstrap报告。只执行过--plan-only/--status，尚未运行长先导。
- reports/curriculum_round1/readiness.json为通过的真实验收及源码指纹；probe_analysis.md、stage_report.md、manual_handoff.md已保存。未提交/推送GitHub。

### 当前未完成与阻塞

1. E0/E4各20步和三个检查点共204条验证回答等待用户手动运行，不能计为已完成结果。
2. 完整68题上的课程效果/原题迁移、多种子、新五组消融和新曲线均未完成。
3. reasoning-gym原代理WinError 10013仍在，本轮未重试安装；自建课程先导不依赖该包。未启动云GPU或付费服务。

### 用户下一步完整命令

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv\Scripts\python.exe scripts/35_run_curriculum_pilot.py
```

同一命令支持继续已记录阶段；若身份/未提交采样尾部保护拒绝恢复，保留日志交回分析，不修改哈希或删除记录。详细交接在reports/curriculum_round1/manual_handoff.md。

### 结果与下次继续

长任务首次启动后生成reports/curriculum_round1/manual_pilot_index.json，精确定位五个阶段目录。总日志与最终报告保存于outputs/batches/exact_curriculum_pilot_*/；模型/检查点在对应训练run，逐题回答在对应评测run。

用户回复“先导运行完了，继续”后，先读本最新状态及manual_pilot_index，再核验真实步数/每个评测68条回答。分别比较原统计、GSM、新统计及成本；不能用简单题占比变化声称原难题改善，也不能由E0/E4组合比较归因某个单独机制。根据实际结果决定是否扩展五组正式训练。

### 最近关键命令

```powershell
.\.venv\Scripts\python.exe scripts/32_prepare_curriculum_round.py
.\.venv\Scripts\python.exe scripts/12_probe_rl_signal.py --config configs/curriculum_round1/probe.yaml --adapter outputs/runs/sft_local_epoch1_20261115T173458Z_7e5291a1/adapter --groups 7 --generations 4 --max-new-tokens 128 --max-seconds 60
.\.venv\Scripts\python.exe scripts/07_train_grpo.py --config configs/curriculum_round1/E0_smoke4.yaml
.\.venv\Scripts\python.exe scripts/07_train_grpo.py --config configs/curriculum_round1/E4_smoke.yaml
.\.venv\Scripts\python.exe -m pytest -m "not gpu and not integration" -q --junitxml=reports/curriculum_round1/cpu_tests.xml
.\.venv\Scripts\python.exe scripts/35_run_curriculum_pilot.py --plan-only
```

---

## 第一轮历史记录（以下状态已被上方更新取代）

更新时间：2026-11-18（北京时间）。

## 当前阶段

第一轮开源底座审查、必要修改和可靠GRPO真实闭环已完成。已继续完成奖励重新核验与可选数据适配；现在等待用户执行较长的16组×8回答奖励探针，以及处理可选reasoning-gym代理访问。

## 已完成

- 核实Windows/Python 3.13.15/RTX 5060 Laptop 8151 MiB；PyTorch 2.8.0+cu128、TRL 0.23.1、Transformers 4.57.1、PEFT 0.17.1。pip check无冲突，训练依赖未被替换。
- 保留开始时已有的.gitignore、README、requirements、scripts/27与诊断模块改动；未提交或推送GitHub。
- 读取四个指定仓库的实际核心源码、根许可证与固定版本，来源在reports/opensource_round1/source_manifest.json。reasoning-rl无明确根许可证，未复制源码。
- 新增src/training/trl_compat.py：启动前核对官方0.23.1源码Git blob与显式算法配置。
- 修复Completion助手消息边界和独立评测HF默认生成参数回退；逐条核验实际采样参数并保存。
- 新增src/rewards/diagnostics.py：每次Rollout记录严格/数值/格式/截断，原始/整形有效组及任务/难度分层；严格奖励与容差保持不变。
- 新增可选reasoning-gym适配器及追加RL数据入口：原条目、独立整数标准答案复算、先去重再划分、哈希/全部原划分泄漏检查；真实包生成仍未运行。
- 增强scripts/12奖励探针：逐回答诊断、真实n=8时的pass@8、身份保护和续跑；scripts/31提供16×8固定参数、完整日志及自动恢复指针。
- 最终CPU回归242通过，1个GPU标记测试从CPU回归排除。新增导入与测试替身签名问题已修正，以最终XML为准。
- 新4步真实GPU训练：outputs/runs/opensource_e0_smoke_20261118T065808Z_138f9883，224个LoRA张量更新，706生成Token、1412训练Token曝光；独立loss误差0、冻结检查通过、adapter/logits重载逐位一致。
- 新独立评测验证：outputs/evaluations/sft_development_20261118T070432Z_752df9dd，2题完成；实际top_p=1/top_k=0核验通过。这些均为功能验证，不是性能结果。
- 新1组×8真实探针及恢复验证：outputs/runs/rl_signal_probe_20261118T070647Z_d3bbea39。Bayes题8个回答全错，464生成Token、截断0，pass@8=0；只验证接口，不能替代16组探针。恢复后仍1组/8回答，无重复追加。
- CPU重新核验原E0–E4总430步与4800条预测，并按新诊断重新判定全部返回RL候选；保留历史11张图，不重新训练、不改原始日志。
- 已保存opensource_integration_audit、grpo_reproduction_report、data_reward_optimization、来源说明、学习/面试文档、本地简历材料及manual_handoff。

## 未完成/不能计为成果

- 16组×8、每回答256 Token的较长RL题信号探针尚未运行；scripts/31仅执行过--plan-only。
- reasoning-gym真实安装、64条RL/16条验证题生成与实际训练尚未完成。只完成接口/边界测试，未伪造数据文件。
- 根据新探针冻结的新配比/长度实验、自动评测及新的正式训练尚未开展。
- 独立正式pass@8、多训练种子、E5独立正式训练未完成；旧400题不再用于调参。

## 当前阻塞

1. 较长GPU工作按用户要求手动执行，不由Codex等待。
2. 可选依赖：首次pip包源无发行版；已创建独立.venv-gym并尝试固定GitHub源码安装，访问代理127.0.0.1:7890时WinError 10013。失败日志reports/opensource_round1/gym_install_attempt.log；已停止重试，未修改系统代理。

未产生云GPU或付费服务费用。

## 最近关键命令与结果

```powershell
.\.venv\Scripts\python.exe -m pytest -m "not gpu and not integration" -q --junitxml=reports/opensource_round1/cpu_tests.xml
.\.venv\Scripts\python.exe scripts/28_system_audit.py --tests-xml reports/opensource_round1_cpu_before.xml
.\.venv\Scripts\python.exe scripts/07_train_grpo.py --config configs/integration_round1/E0_smoke.yaml
.\.venv\Scripts\python.exe scripts/06_evaluate_sft.py --config configs/integration_round1/evaluation_smoke.yaml --adapter outputs/runs/opensource_e0_smoke_20261118T065808Z_138f9883/adapter
.\.venv\Scripts\python.exe scripts/29_audit_opensource_integration.py --smoke-run outputs/runs/opensource_e0_smoke_20261118T065808Z_138f9883 --evaluation-run outputs/evaluations/sft_development_20261118T070432Z_752df9dd
.\.venv\Scripts\python.exe scripts/31_run_signal_probe.py --plan-only
```

最终CPU XML：242 tests / 0 failures / 0 errors。最新整合审查指针：reports/opensource_round1/latest.json。旧审查与中间修复记录保留，不将旧失败XML作为最终状态。

## 需要用户手动执行

完整说明见reports/opensource_round1/manual_handoff.md。先运行：

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv\Scripts\python.exe scripts/31_run_signal_probe.py
```

同一命令支持中断恢复；确切输出目录保存在reports/opensource_round1/manual_probe_index.json（该16组任务实际启动后才产生）。完成后回复“探针运行完了，继续”。可选包安装在代理可用的用户终端执行，不影响主线。

## 下一步开发计划

先读本文件、Git实际状态及manual_probe_index；若指针尚不存在，不假定用户任务成功。读取真实探针逐题/分任务结果后决定是否扩展算术或提高长度预算，再冻结新的共同配置。新代码训练身份与旧实验不同，不删除签名校验强行续训；历史结果保持原始来源，不重复已经通过的正式实验。
