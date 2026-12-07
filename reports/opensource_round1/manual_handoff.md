### 【需要我手动执行】

**当前阶段：**

第一轮开源审查和可靠GRPO闭环已完成；进入第三阶段的数据难度/奖励信号验收。下一项是16组×8回答的较长GPU探针，不进行参数训练，不读取旧最终400题。

**已经完成：**

- 四仓库实际源码与许可证核验，TRL官方0.23.1源码指纹匹配。
- 训练前版本/API保护；Completion边界、严格/数值/格式/截断、原始/整形有效组诊断；独立评测实际采样参数修复与核验。
- 242项CPU回归通过；4步真实GPU训练、224个LoRA张量更新、冻结/重载和独立损失核验；另进程两题评测通过。
- 既有430优化步与4800条评测重新核验，历史结果和11张图保留。
- reasoning-gym可选适配器、原始条目保存、标准答案独立复算、追加数据哈希/划分隔离检查通过边界测试；真实包尚未安装/生成。
- 真实1组×8回答探针和恢复路径已小规模验证；pass@8仅作接口验证，不写成正式成绩。

**遇到的问题：**

正式采样探针最多生成32768 Token，属于你要求手动执行的较长GPU任务。reasoning-gym首次包源查询未找到发行版；随后已创建独立`.venv-gym`并尝试固定GitHub源码安装，访问本地代理`127.0.0.1:7890`时被拒绝（WinError 10013）。没有继续重试；这只阻塞可选算术生成，主线探针可直接运行。没有算力或付费云GPU要求。

**我需要执行的操作：**

先执行下面的主线命令。入口会固定全部参数，记录完整控制台日志、输出目录，并在再次运行同一命令时自动恢复未完成的同一探针。不要更换模型、修改验证容差或删除已保存回答。

**运行环境：**

Windows PowerShell，或PyCharm的PowerShell终端；项目已有`.venv`。

**需要执行的完整命令：**

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
$env:PYTHONIOENCODING = "utf-8"
.\.venv\Scripts\python.exe scripts/31_run_signal_probe.py
```

中断/超时后仍执行上面同一条入口命令，无需拼接`--resume`。核心命令由`--plan-only`可读查看；本轮尚未运行该16组任务。

可选算术生成放在主线之后。独立数据环境已创建，在你能正常访问GitHub/PyPI的本机终端运行安装命令，避免改变已验证的训练依赖：

```powershell
Set-Location "D:\PythonProjects\StatReason-RL"
.\.venv-gym\Scripts\python.exe -m pip install --index-url https://pypi.org/simple --retries 0 --timeout 20 -r requirements.reasoning-gym-data.txt --log reports/opensource_round1/gym_install.log
```

仅在安装成功后继续：

```powershell
.\.venv-gym\Scripts\python.exe scripts/30_prepare_reasoning_gym.py
.\.venv\Scripts\python.exe scripts/07_train_grpo.py --config configs/integration_round1/gym_data_prepare.yaml --prepare-only
```

若安装出现网络/编译错误，或生成器标准答案校验失败，停止该可选任务并保留完整错误。无需自行改版本、修改标准答案或放宽校验。数据生成入口拒绝覆盖已存在的发布目录；已经成功就不用再运行。

原安装失败证据保存在`reports/opensource_round1/gym_install_attempt.log`。如果你使用该本地代理，请先确保代理在你自己的终端可用；本轮未修改系统代理设置。

**运行时应观察什么：**

主线显示`Run records:`路径，随后`group`从1增长到16，每组给出真实奖励数组和`zero_variance`。全错/全对也是有效诊断结果，不要改奖励使结果更好看。可能打印模型默认值回退警告；每条回答会核验并保存最终显式生效采样参数，协议不符会直接报错。

**如何判断完成：**

主线最终`Status: completed`；对应`probe_summary.json`中`completed_groups=planned_groups=16`、`generations_per_group=8`，共128个真实回答。`reward_diagnostics.pass_at_8_available=true`。这些是训练题探针，不能作为独立测试分数。

可选生成成功的标志是`data/processed/reasoning-gym-round1/manifest.json`存在，含64条RL/16条validation，`independent_gold_check=true`，随后`--prepare-only`运行状态为`data_prepared_no_training`。在看到这些文件前，不把真实reasoning-gym集成算作完成。

**结果保存位置：**

- 主线目录指针：`reports/opensource_round1/manual_probe_index.json`。
- 完整控制台：`reports/opensource_round1/probe_sessions/session_*/console.log`。
- 原始回答、身份、进度与汇总：`outputs/runs/rl_signal_probe_*/rollout_groups.jsonl`、`probe_identity.json`、`run_status.json`、`probe_summary.json`。确切目录看指针，不按通配符随意选其他历史运行。
- 本任务没有新模型检查点；它只生成回答。已有SFT/RL检查点保留。
- 可选原始题目/划分/答案校验证据：`data/processed/reasoning-gym-round1/`。

**完成后如何继续：**

回复“探针运行完了，继续”。我会先读development_progress.md和manual_probe_index.json，再读取实际汇总/回答；如失败，提供控制台最后30行。可选包若失败，可同时附gym_install.log末尾错误。不要只根据命令退出就假定完成。

**后续待办：**

1. 分任务分析有效组、格式/数值差距、截断和生成成本，判断是否需要新算术数据或更长预算。
2. 仅在真实探针/验证结果支持下冻结下一轮共同模型、数据和奖励；保留旧最终题不再调参。
3. 若需要新的正式E0–E4实验，先完成新版本配置、恢复/自动评测脚本与小规模验收，再交付手动长训练命令。
4. 更新机制报告、真实曲线和简历/学习材料；未运行的E5、多种子及正式pass@8继续标未完成。
