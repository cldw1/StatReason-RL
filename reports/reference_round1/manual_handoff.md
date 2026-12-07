### 【需要我手动执行】

**当前阶段：**

直接复用Datawhale代码后的boxed协议训练题信号探针，不是再次SFT，也不是正式GRPO训练。

**已经完成：**

已核验Math SFT120步和136条评测；保留严格0/68及失败关卡。上游提示、boxed提取和超长惩罚源码已抽取并保留Apache许可证；额外唯一答案/容差/截断检查及TRL奖励接口已测试。新入口、数据隔离、源码快照、日志、身份保护和逐回答恢复已准备。短程GPU保存3条回答，但均被12秒小预算截断，不能据此认定奖励信号已就绪。

**遇到的问题：**

当前无环境或网络阻塞。完整8题×4回答需要较长生成，按你指定的长任务规则交给你运行；这32条回答尚未生成，不能提前写成成果。

**我需要执行的操作：**

保持供电并运行下面命令。模型使用已有Math-1.5B SFT120步adapter与本地缓存；不会下载新模型或修改已有检查点。

**运行环境：**

Windows PowerShell，或PyCharm的PowerShell终端；使用现有.venv和RTX 5060 Laptop。

**需要执行的完整命令：**

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py
```

另一个终端查看当前索引：

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv\Scripts\python.exe scripts/41_probe_reference_baseline.py --status
```

**运行时应观察什么：**

入口先检查冻结源码、数据、模型和配置；输出`Run records: ...`。每保存一条回答打印id、sample、reward、format、truncated和tokens，合计计划32条。每回答最多1024 Token/120秒，单次900秒预算在新回答开始前检查，当前回答可能使软预算略超出。若预算停止或中断，重新执行第一段同一命令，已保存回答不会重生成；恢复期间不要修改源码、依赖、数据或配置。

不要添加--smoke；该选项会创建另一条短运行，并非正式探针的恢复命令。若源码或输入变化导致签名拒绝，保留所有目录并反馈，不删除身份记录或绕过检查。

**如何判断完成：**

最后输出`"status": "completed"`、`"completed_answers": 32`。索引status为completed，summary.json中completed_groups和expected_groups均为8。奖励全0、全对或有效组不足也属于真实结果，不代表流程失败；不保证能继续训练。

**结果保存位置：**

总索引`reports/reference_round1/manual_probe_index.json`在正式启动时创建。它指向`outputs/runs/reference_boxed_signal_*/`，含completions.jsonl、summary.json、run_status.json、identity.json、selection.json、model_load.json、code_snapshot和sessions.jsonl。每回答同时保留新协议verification与旧协议legacy_verification。

**完成后如何继续：**

回复“**参考探针运行完了，继续**”。本机文件无需另行上传，我会读索引和全部32条回答；失败时提供当前报错和控制台最后30行，保留输出目录。

**后续待办：**

核对题组隔离、标准答案、有效组与截断原因及生成成本。若信号足够，再用现有TRL准备短程GRPO和显存/参数更新验证；仍不足则据真实输出定位问题。不会直接扩大五组长训练、修改旧评分或把协议兼容性当成模型准确率提升。
