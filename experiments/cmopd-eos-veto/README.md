# C-MOPD 的域外否决是否误伤结束信号？

三教师复现中出现了 IFBench 分数下降、回答变长的现象。本实验检验保护指令遵循任务中被否决的结束信号能否改善表现。

**[查看 EOS Protect 第 300 步结果与训练曲线](results/eos_protect-seed42/README.md)**。种子 42 的 IFBench loose 为 29.67%，历史 C-MOPD 为 30.00%。两次训练的划分不同，本轮只用于初筛。下文保留完整五组实验设计。

本目录独立于 `reproductions/kl-free-opd/`。复用其锁定资产、环境、训练入口及数学/代码/IFBench 判题器，不修改既有复现源码、数据或结果。上游固定为 `98f57414ac6e1e9d8141f1a01cae8d4a0f23f21e`。

## 实验问题与对照

固定一个 Qwen3-4B 学生，数学、代码、IF 三位冻结教师。领域标签仍决定主教师。

| arm | 训练奖励 | 用途 |
|---|---|---|
| `routed_opd` | 本域教师 log-ratio | 原 MOPD 目标参考 |
| `routed_binary` | 本域教师 sign(log-ratio)，不否决 | 分离二值化与共识屏蔽 |
| `consensus` | 原 C-MOPD，ε=0.8 | 待解释的基线 |
| `random_mask` | 对本域 ±1 奖励做等量随机屏蔽 | 分离有效训练量与屏蔽对象 |
| `eos_protect` | 恢复 IF 中被否决的正向 EOS，同时移除等量普通正奖励 | 对结束监督做局部因果干预 |

所有 arm 都计算三位教师的 sampled-token 概率，以保持教师访问路径一致；`routed_opd` 的目标仍是本域 log-ratio，但计算成本不是原单教师路由实现的成本。不要据本实验宣称查询成本收益。

匹配单位是每个 reward worker 收到的 batch shard，分层键为 `(领域, 主教师奖励正负, 绝对回答位置//256)`。`random_mask` 在自己的当前学生轨迹上计算反事实 C-MOPD 保留数，再在同层随机保留同样数量；它不是强迫不同训练 arm 的轨迹或累计保留数完全相同。`eos_protect` 只恢复实际采样到、IF 主教师给正奖励而其他教师否决的结束 token；供体必须是同层、原本保留的非 EOS 正奖励。供体不足时不跨层补配，记录 `eos_unmatched`。

三个二值/屏蔽组的非零奖励均为 ±1，不改变 loss 分母，仍按包括零奖励在内的有效回答 token 求均值。不添加全位置 EOS loss、不修改 stop 条件、不缩短回答上限。等量 token 不等于等量梯度范数；沿用上游训练日志检查实际梯度。

## 运行条件

- 正式运行使用原复现的 Linux/CUDA Python 3.12 环境及锁定依赖。先按[复现 README](../../reproductions/kl-free-opd/README.md)完成环境、固定上游、模型/数据下载、IF tokenizer 兼容配置与判题器准备。
- 所需资产为复现目录的 `work/inputs/c-mopd/`，含三个教师和 Qwen3-4B、`data/train/table4.parquet`、五份评估 Parquet；代码判题继续使用 Bubblewrap，不降级成直接执行模型代码。
- 配置默认使用四个可见 GPU 做业务并行。脚本不申请资源、不提交 RJob；如在 Research 的 RJob 环境运行，资源申请遵守该环境至少16卡、最长48h的约定，申请卡数不应自动改变本实验 batch 或并行配置。
- `--dry-run`、纯逻辑单元测试不需要模型或 torch；完整 preflight、诊断、训练和评测需要上述环境。

以下命令从仓库根目录运行：

```bash
EXP="$PWD/experiments/cmopd-eos-veto"
REPRO="$PWD/reproductions/kl-free-opd"
PY="$REPRO/work/repro-env/bin/python"
ASSETS="$REPRO/work/inputs/c-mopd"

# 可先用系统 Python 检查纯逻辑与命令计划
python3 -m unittest discover -s "$EXP/tests" -v
python3 "$EXP/run.py" train --arm eos_protect --seed 42 --dry-run
```

需要改设备或路径时，将 `config.example.json` 复制为 `config.local.json` 并修改；所有相对路径相对于本实验目录解析，不随 shell 工作目录变化。以下运行命令可在子命令前加 `--config "$EXP/config.local.json"`。同一科学对照使用相同配置。

## 1. 隔离运行时与诊断数据

```bash
"$PY" "$EXP/prepare_runtime.py"
"$PY" "$EXP/prepare_data.py" \
  --input "$ASSETS/data/train/table4.parquet" \
  --student "$ASSETS/models/Qwen3-4B" --output "$EXP/work/data" \
  --seed 42 --per-domain 150
```

`prepare_runtime.py` 从固定 Git commit 导出独立上游副本，只在实验目录的 `work/upstream/` 接入奖励函数、评测配置及原始生成长度/结束原因记录。已存在的目录不覆盖；源码变化后请使用新的 runtime 和 runs 路径，避免旧 checkpoint 混入。

数据先按完整模板过滤超过1024 token的题，再按 prompt 内容哈希分组，抽取每域150个独立诊断 prompt；相同 prompt 的全部重复记录从训练集移除。输出训练/诊断/训练冒烟三份 Parquet、显式 split 列和 SHA-256 清单。诊断集不使用 IFBench。

**这是新的、留出诊断题的训练划分。五个 arm 必须全部在这个划分上重跑，不能把仓库已发布的原 MOPD 分数直接作为本实验的配对基线。**

## 2. 冻结诊断

先生成一次学生轨迹，然后让各冻结模型依次回放同一批 token。HF 模型逐个装入设备；不下载权重，不生成教师轨迹，也不把未采到的 EOS 当成训练观测。

```bash
"$PY" "$EXP/diagnose.py" generate \
  --student "$ASSETS/models/Qwen3-4B" \
  --dataset "$EXP/work/data/diagnostic.parquet" \
  --output "$EXP/work/diagnostics/initial-rollouts.jsonl" \
  --seed 42 --max-new-tokens 8192 --samples-per-prompt 1 --device cuda:0

"$PY" "$EXP/diagnose.py" score \
  --rollouts "$EXP/work/diagnostics/initial-rollouts.jsonl" \
  --student "$ASSETS/models/Qwen3-4B" \
  --math-teacher "$ASSETS/models/Qwen3-4B-Non-Thinking-RL-Math-Step500" \
  --code-teacher "$ASSETS/models/Qwen3-4B-Non-Thinking-RL-Code-Step300" \
  --if-teacher "$ASSETS/runtime/Qwen3-4B-IF-RL-Specialist" \
  --output "$EXP/work/diagnostics/initial-scores.jsonl" \
  --summary "$EXP/work/diagnostics/initial-summary.json" \
  --epsilon 0.8 --position-bin-size 256 --device cuda:0
```

检查分领域、位置、正负奖励的否决率；特别是 IF 正向 sampled-EOS 否决率与普通正奖励的匹配比较。记录域外教师各自的否决次数（可重叠），以及每个前缀的反事实 EOS 概率诊断。多个 EOS ID 的反事实诊断用其概率和，不能与某一个 sampled-EOS 的 token 奖励混为一谈。

生成与打分验证同一个学生 checkpoint、完整 token→ID 映射和特殊 token；报告正常 EOS 结束、长度上限结束及真实生成长度。输出只写新文件。后续对各 arm 最终或预先指定中间 checkpoint 重做同样诊断，使用它们自己的冻结轨迹。FSDP 分片先通过既有 eval 转换流程得到 HF 模型目录，路径记录在原生 `eval_plan.json` 中；不要把 actor 分片目录直接传给 HF 加载器。

## 3. 运行前检查与 GPU smoke

```bash
"$PY" "$EXP/run.py" preflight
"$PY" "$EXP/run.py" matrix --profile smoke --seeds 42
```

preflight 检查隔离运行时哈希、数据划分哈希、模型/tokenizer 兼容、EOS、CUDA设备和评测题数。它检查模型文件存在，但不会每次重新扫描几十GB权重；权重来源与校验沿用原复现资产流程。默认 EOS 来自学生 generation_config，也可在配置显式填写实际生成的 stop-token IDs；须与 frozen diagnosis 使用的定义一致。

smoke 每个 arm 更新1步，保存 checkpoint，再运行十个基准各1题、每题1次的短评测。它验证流程，不构成性能结果。短生成可能一个 EOS 都没出现；这种 smoke 不能验证干预在真实训练中有足够暴露量，奖励模块的合成测试覆盖该分支。

## 4. 完整训练与评测

```bash
# 默认5个arm × 3个种子，顺序运行，不并发争抢同一组GPU
"$PY" "$EXP/run.py" matrix --seeds 42 43 44

# 或单组执行
"$PY" "$EXP/run.py" train --arm eos_protect --seed 42
"$PY" "$EXP/run.py" eval  --arm eos_protect --seed 42

# 中断后显式恢复；配置、代码、数据发生变化会拒绝混用
"$PY" "$EXP/run.py" matrix --seeds 42 43 44 --resume
```

默认300步、batch256、学习率1e-6、训练最大回答8192、temperature1.0、一次PPO epoch；学生优化参数FP32，前向与rollout BF16，无KL附加项、无熵奖励、直接token奖励作为advantage。数据顺序、rollout随机种子和干预采样种子分别显式固定。匹配受worker分片影响，对比时保持GPU数、batch和并行配置一致。

每组输出独立的 `work/runs/{full|smoke}/{arm}-seed{seed}/`，保存配置、命令、过程日志、检查点、逐worker奖励统计、评测结果与状态。只有进程返回成功、训练步数/指标记录或评测覆盖验证完成后，才写完成回执。

评测使用相同2729题、Avg@8、temperature0.7、top-p0.95、回答上限16384。记录十项与数学/代码分域均分、IF strict/loose、分指令类型失败次数、字符长度、原始生成token长度、vLLM结束原因。数学/代码继续复用现有判题器，不执行新自写代码判题逻辑。

## 5. 汇总与判断

```bash
"$PY" "$EXP/summarize.py" metrics \
  "$EXP/work/runs/full/eos_protect-seed42" \
  --output "$EXP/work/eos-protect-seed42-metrics.json"

"$PY" "$EXP/summarize.py" compare "$EXP"/work/runs/full/*-seed* \
  --baseline consensus --min-seeds 3 \
  --output "$EXP/work/comparison.json"
```

比较脚本拒绝混入 smoke、不同协议、不同数据或重复arm/seed；不完整种子集合报错。IF置信区间按配对题目 bootstrap，每个训练种子分别报告；种子间标准差另列，不把2400个生成当作2400个独立训练重复。报告文件已存在时请选择新名称，避免覆盖旧统计。

解释顺序：

1. `routed_binary` 对 `consensus`：先看是否是域外否决带来的变化。
2. `random_mask` 对 `consensus`：区分减少监督数量与选择屏蔽对象。
3. `eos_protect` 对 `consensus`：检查结束信号恢复是否在等量约束下改善IF，同时查看数学/代码代价。
4. 必须报告 EOS 恢复数、未匹配数与干预实际覆盖率。如果恢复量接近零，不能把无效果解释为假设被否定。
5. 只缩短回答而不提高约束满足率，不算修复；改善IF却损伤其他领域，应报告能力取舍。

`attempts.jsonl` 记录各次完整观察到的进程耗时，累计GPU秒是可见设备数×墙钟时间，不是利用率实测；突然杀掉整个wrapper的区间可能缺失。所有arm均有诊断与全教师查询开销。固定步数对比之外，可用事先约定的中间步数、独立runs目录作固定预算复测；不要根据IFBench结果事后挑最佳checkpoint。

## 验证边界

五组均通过了一步 GPU 短测。仅 `eos_protect` 种子 42 完成了八卡 300 步训练、十项评测和训练前后冻结诊断。完整五组多种子对照仍未完成。实际运行参数及兼容补丁见[本轮记录](results/eos_protect-seed42/README.md)。
