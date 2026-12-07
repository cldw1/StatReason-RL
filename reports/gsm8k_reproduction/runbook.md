# GSM8K 五组复现

2026-11-28 更新：标准 Instruct 先导五组已完成。实测时间约 59.76 分钟，正式规模简单外推约 10.42 小时。本地模型已缓存并通过 SHA-256。直接运行正式命令即可。先导结果见 [pilot_analysis.md](pilot_analysis.md)。完成正式运行后，在同一运行环境执行 `python scripts/44_audit_gsm8k_results.py --profile formal`，复核保存的实际回答、奖励和参数更新记录。云端使用 `.venv/bin/python` 调用该脚本。

正式配置复现截图中的五项对照，固定 Qwen2.5-1.5B-Instruct、LoRA 和 GSM8K。截图提供了实验描述，缺少原作者的代码地址、随机种子、初始化权重散列及原始日志，本项目可复现其设计。目标是测量新运行所得的熵、训练成本和 pass@k。截图中的数值仅用于事后讨论。此次使用 GSM8K 单数据集，省去 MATH 混训、手写 GRPO 和额外 SFT。

## 选择运行规模

| 配置 | 模型 | 每组优化器步数 | 独立评测 | 用途 |
|---|---|---:|---|---|
| smoke | 本地缓存 Qwen2.5-Math-1.5B-Instruct | 2 | 1 道验证题 × 8 | GPU 集成测试，起始训练题来自先前探针 |
| pilot | Qwen2.5-1.5B-Instruct | 20 | 12 道验证题 × 8 | 尽快取得同款模型的初步五组对照 |
| formal | Qwen2.5-1.5B-Instruct | 200 | 128 道官方 test 子集题 × 8 | 观察 150 步前后、估计配对差异 |

每个配置从同一公开指令微调检查点独立初始化五个 LoRA，固定 seed 42。KL 参考使用关闭新 LoRA 的冻结基座。训练池取自已核验的 GSM8K 官方 train 划分，共 4,000 行。smoke 使用其中 16 行及固定的首题。pilot、formal 在完整训练池上打乱采样。正式评测按题目 ID 与固定种子的哈希抽取，不依据模型回答选题。难度代理为参考解答中标注的计算步骤数，按 0–2、3–4、5+ 分桶。

| 组 | 裁剪下/上界 | 动态补采 | Loss 归一化 | 长度惩罚 |
|---|---|---|---|---|
| E0 Vanilla GRPO | 0.8 / 1.2 | 关 | 每个回答各自平均 | 关 |
| E1 Clip-Higher | 0.8 / 1.28 | 关 | 每个回答各自平均 | 关 |
| E2 Dynamic Sampling | 0.8 / 1.2 | 开 | 每个回答各自平均 | 关 |
| E3 Token-level Loss | 0.8 / 1.2 | 关 | 全优化批有效 token | 关 |
| E4 Combined | 0.8 / 1.28 | 开 | 全优化批有效 token | 开 |

TRL 0.23.1 负责生成、旧策略概率、适配器关闭后的参考概率、梯度累积及裁剪损失。项目复用 Datawhale 的提示后缀、boxed 提取和线性长度惩罚。每题生成 4 个回答，每个接受组复用 2 次；实际优势与独立公式逐组核对。温度 0.8，top-p 1，top-k 0，KL 系数 0.04，LoRA 秩 8，学习率 1e-5。formal、pilot 取最多 512 个回答 token，E4 超过 384 个 token 后惩罚线性增大，到上限为 −1。数值容差与 EOS 检查对所有实验一致。截断回答的正确奖励为 0，仍参与损失。准确性只按唯一末尾 boxed 标量计分，重复作答、混合答案协议不计分。

E2/E4 在线按原始正确奖励筛选混合组。首组全对或全错时换训练题现场生成，正式实验至多 16 次候选、每个更新批最多生成 32,768 token。预算耗尽时记录实际步数并导出当时的适配器，然后继续下一个实验。表中步数是上限。不同步数的终点评测单独标注，配对优势只对两个都跑满规定步数的 E0/E4 计算。

## 本地 Windows

~~~powershell
Set-Location "D:\PythonProjects\StatReason-RL"
$env:HF_HOME = "D:\AIModels\HuggingFace"
.\.venv\Scripts\python.exe scripts/43_reproduce_gsm8k.py all --profile pilot
~~~

若目标是直接完成正式复现，把最后一条换为以下完整命令。pilot 和 formal 分目录，均从上游指令模型独立开始。

~~~powershell
.\.venv\Scripts\python.exe scripts/43_reproduce_gsm8k.py all --profile formal
~~~

## Linux 云 GPU

建议单卡 RTX 4090 24GB 或同级支持 BF16 的 GPU，Python 3.11/3.12、兼容 CUDA 12.8 的 NVIDIA 驱动、可访问 PyPI 与 Hugging Face 的环境及持久化磁盘。实测硬件为本地 RTX 5060 Laptop，云端吞吐和费用待实测。可先在云平台自行确认价格、开机时长及关机后的磁盘费用。上传 `gsm8k_reproduction.zip` 到云端家目录，进入终端。

~~~bash
cd "$HOME"
python3 -m zipfile -e gsm8k_reproduction.zip statreason-gsm8k
cd statreason-gsm8k
bash scripts/run_gsm8k_cloud.sh formal
~~~

若只想先看短程对照，最后一条运行 `bash scripts/run_gsm8k_cloud.sh pilot`。脚本安装固定版本的依赖，检查 CUDA，首次下载指定模型，逐组训练并评测 Base 与五个导出 adapter，最后生成图表。训练包携带 GSM8K 训练/验证划分及来源许可。官方测试 parquet 仅在 formal 评测阶段按固定 revision 获取。

## 断点与输出

云端中断后在原机器的同一持久化目录执行以下命令。Windows 重复原运行命令。

~~~bash
cd "$HOME/statreason-gsm8k"
bash scripts/run_gsm8k_cloud.sh formal
~~~

正式训练每 10 步保存一次 LoRA、优化器、调度器、Trainer 状态和随机数状态，保留最近两个检查点。重试从同一实验的最新检查点恢复。训练会话各自记录日志，汇总曲线按恢复步去掉回放部分，实际已返回 token 的成本包含回放。强制中断时尚未返回的生成成本无法计量。评测每道题 8 次采样完成后落盘，可从下一道题继续。保存状态为 budget_exhausted 的组是一个按规则提前结束的结果。

| 相对路径（位于 outputs/gsm8k_reproduction/配置名 下） | 内容 |
|---|---|
| identity.json，E*/recipe.json | 固定版本、配置和源文件指纹 |
| E*/sessions/*/groups.jsonl | 每次实际采样的题目、回答、奖励、长度、优势和是否接受 |
| E*/sessions/*/train_metrics.jsonl | 训练熵、KL、上下侧裁剪、比率诊断、步耗时 |
| E*/checkpoints，E*/adapter，E*/status.json | 恢复点、导出权重、真实更新步数和张量变化 |
| evaluation/*/predictions.jsonl | 每道题的 8 个回答与严格判分 |
| evaluation/*/metrics.json | 总体及分层 pass@1、pass@8、截断、token |
| training.png，pass_at_k.png，results.csv，results.json | 五组曲线、比较表、固定窗口统计和适用时的配对区间 |

pass@1 用每题 8 个样本的正确比例再对题目平均；pass@8 用每题是否至少有一个正确答案再平均。熵为 TRL 在温度缩放分布上用有效 token 计算的自然对数熵。固定窗口以 50 个真实更新为一段。不足 50 步的探针不做熵坍缩判断。另记录累计 25 个被接受的混合组所需更新步数，该指标衡量有效组采集效率。声称达到相同准确率可少用多少训练步，需要另外设计同阈值、多检查点评测。正式比较为单个训练种子，配对 bootstrap 区间衡量题目抽样不确定性。

来源见 [TRL 文档](https://huggingface.co/docs/trl/v0.23.1/en/grpo_trainer)、[Datawhale 源码](https://github.com/datawhalechina/agentic-rl-lab/tree/75fbe27f94593501bff5dbd4dd99998fc8e4d3b1/experiments/dapo)、[Qwen 检查点](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/tree/989aa7980e4cf806f80c7fef2b1adb7bc71aa306)、[GSM8K 原始划分](https://huggingface.co/datasets/openai/gsm8k/tree/740312add88f781978c0658806c59bc2815b9866/main)。
