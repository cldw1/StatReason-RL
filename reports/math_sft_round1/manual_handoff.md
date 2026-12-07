# 已完成：此交接为历史记录

Math SFT120步及前后136条评测已经完成，无需重跑。旧关卡仍失败。当前需要执行的是[参考boxed协议训练题探针](../reference_round1/manual_handoff.md)。

---

### 【需要我手动执行】

**当前阶段：**

Math-1.5B候选的SFT能力关卡。0.6B各20步先导已完成，下一步确认候选模型经SFT后是否具有足够的原统计解题和有效输出能力，再决定是否继续RL信号检查。

**已经完成：**

先导204条回答独立重判和真实曲线；Math本地缓存核对；1120条训练、64条内部监控与68条外部开发面板隔离；1184条标签审计；2步GPU SFT、224个LoRA张量更新及参数/logits重载一致，峰值allocated约3.84 GiB；另进程2题评测接口验证。入口、日志、检查点、恢复、后评测与冻结资格条件已实现，测试与哈希验收记录在本目录。

**遇到的问题：**

没有新的网络或账户阻塞。完整SFT和前后各68题生成属于较长训练/评测，按你指定的长任务规则交给你运行；当前尚未执行，不能计为模型收益或已完成结果。

**我需要执行的操作：**

在项目终端运行以下命令，保持供电并等待三个阶段完成。顺序是`base_eval → sft_train → sft_eval → 自动报告`。基础模型评测时无需训练进度，生成日志会输出题目状态。不要修改源码、数据或配置后继续同一批次。训练从Math基础模型独立启动，不继承2步冒烟权重。

**运行环境：**

Windows PowerShell，或PyCharm使用PowerShell的终端；使用现有`.venv`与本地GPU，无需WSL、云GPU或模型下载。

**需要执行的完整命令：**

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv\Scripts\python.exe scripts/38_run_math_sft.py
```

在另一个PowerShell终端查看阶段状态：

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv\Scripts\python.exe scripts/38_run_math_sft.py --status
```

中断后重新运行第一段完整命令即可。已完成阶段不会重跑；逐题评测与完整Trainer检查点支持恢复。若训练在首次20步检查点前中断，会明确报告无法严格续训；保留目录并反馈错误，不能删除签名或伪装恢复。单次训练和每段评测各有1800秒预算；评测时限到达时，重新执行相同入口可接续保存的题目。

**运行时应观察什么：**

入口首先核对源码、数据、模型及配置哈希；输出`Stage base_eval Log: ...`和实际run路径。训练阶段会输出`trainer_log`的step/loss；前后评测固定68题、greedy、1024 Token。SFT每20步保存检查点并以内部分离的64题eval_loss选权重。控制台可能长时间等待一个batch生成，阶段日志仍保存在对应batch目录。资格条件不通过也是有效负结果，不会自动启动RL。

**如何判断完成：**

控制台最后出现`Status: completed. Gate: ... Report: ...`，`reports/math_sft_round1/manual_sft_index.json`的status为completed且三个阶段为completed。报告给出实际优化步数、选中检查点步数、前后分来源严格正确率、数值诊断、格式率、截断率和资格结论。`do_not_start_RL`表示检查已完成且暂不宜继续RL，不是训练流程失败。未出现上述标志时不要假定成功。

**结果保存位置：**

- 总索引：`reports/math_sft_round1/manual_sft_index.json`（正式启动后创建）。
- 阶段日志和自动报告：`outputs/batches/math15b_sft_gate_*/`，含`base_eval.log`、`sft_train.log`、`sft_eval.log`、`identity.json`、`sft_report.md`、`results.json`和`capability_gate.json`。
- 模型与检查点：索引中`sft_train.run`对应`outputs/runs/math15b_sft_pilot120_*/adapter`与`checkpoints`。
- 前后逐题回答：索引中`base_eval.run`和`sft_eval.run`对应的`outputs/evaluations/*/evaluation_predictions.jsonl`。

**完成后如何继续：**

回复“**SFT运行完了，继续**”。本机文件无需另行上传；我会先读取索引和真实日志，再核对结果。若失败，提供当前阶段及对应日志最后30行，保留所有运行目录。

**后续待办：**

独立重判前后136条回答，核对SFT实际步数/选中权重、参数更新及重载证据；区分格式改善和数值解题改善。如果资格条件通过，再准备小规模在线RL信号与双模型显存测试；未通过则先分析失败原因。不会自动扩大五组训练，也不重新使用旧最终400题调参。
