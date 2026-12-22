# EOS Protect · seed 42 · 第 300 步

**本轮没有观察到 IFBench 提升。** 相比历史 C-MOPD，IFBench loose 从 30.00% 变为 29.67%，回答长度中位数从 1,151 降至 890.5 个字符。训练中恢复了 2,374 个被否决的正向 EOS，占候选的 99.79%，但只占全部有效 IF token 的 0.024%。

本轮只完成了 `eos_protect` 一组正式训练。对照来自 [Table 4 复现](../../../../reproductions/kl-free-opd/results/cmopd-table4.json) 和 [IFBench 诊断](../../../../reproductions/kl-free-opd/results/ifbench-diagnostic.json)。两次均从 Qwen3-4B 开始，使用相同三位教师、300 步和全局 batch 256。新训练从 60,443 条中留出 450 道诊断题，使用 59,993 条、八卡、rollout seed 42。旧训练使用 60,443 条、四卡和默认 rollout seed。训练条件不同，差值不能单独归因于 EOS 保护。

## IFBench

| 指标 | 历史 C-MOPD | EOS Protect | 变化 |
| --- | ---: | ---: | ---: |
| Loose | 30.00%（720/2,400） | 29.67%（712/2,400） | −0.33 个百分点 |
| Strict | 27.25%（654/2,400） | 26.71%（641/2,400） | −0.54 个百分点 |
| 回答长度中位数 | 1,151 字符 | 890.5 字符 | −22.63% |

300 道题中，按每题 8 次生成的 loose 通过率比较，36 题提高、36 题下降、228 题不变。按题目哈希排序后，用 Python `random.Random(42).choices` 对配对差值有放回抽样，每轮 300 题，共 2,000 轮。均值差的 95% 区间为 **[−1.71, +0.92] 个百分点**，仅反映这两个检查点在题目上的抽样差异，无法估计不同训练种子间的波动。

新模型 IFBench 回答的生成长度中位数为 203.5 token，8.00% 的回答达到 16,384 token 上限。长度与停止原因来自 vLLM，生成长度包含采样到的结束符。表中中位数直接按 2,400 条回答计算。

## 十项基准

两次使用的五份评测数据哈希和生成设置一致。共 2,729 道题，每题独立采样 8 次，共 21,832 次生成。温度 0.7，top-p 0.95，提示上限 1,792 token，回答上限 16,384 token。每题取 8 次得分的均值，再在基准内按题平均。分域及总平均均按基准等权计算，IFBench 使用 loose。差值在表格舍入前计算，历史分数取自保留四位小数的记录。

| 基准 | 题数 | 历史 C-MOPD（%） | EOS Protect（%） | 差值（百分点） |
| --- | ---: | ---: | ---: | ---: |
| AIME24 | 30 | 62.083 | 61.667 | -0.417 |
| AIME25 | 30 | 55.000 | 54.167 | -0.833 |
| AMC | 83 | 86.295 | 85.241 | -1.054 |
| MATH500 | 500 | 92.800 | 93.475 | +0.675 |
| Minerva | 272 | 37.638 | 36.397 | -1.241 |
| OlympiadBench | 675 | 60.093 | 60.074 | -0.019 |
| LCB v6 | 175 | 36.929 | 37.643 | +0.714 |
| HumanEval | 164 | 91.235 | 91.540 | +0.305 |
| MBPP | 500 | 55.150 | 54.400 | -0.750 |
| IFBench | 300 | 30.000 | 29.667 | -0.333 |
| **数学平均** | 6 项 | **65.652** | **65.170** | **-0.481** |
| **代码平均** | 3 项 | **61.104** | **61.194** | **+0.090** |
| **十项平均** | 10 项 | **60.722** | **60.427** | **-0.295** |

[逐题成绩 CSV](question-scores.csv) 中每行对应一道题，题目 ID 为 SHA-256。将 `passes_of_8` 除以 8 即为该题得分。前 300 行数据还包括 IFBench strict 通过次数和历史 loose 通过次数。[汇总 JSON](metrics.json) 包含分数、约束类型失败计数、数据哈希和抽样区间。

## EOS 保护实际改动了多少训练信号？

在 IF 训练样本中，如果学生采到 EOS、IF 教师给出正信号且数学或代码教师否决，就尝试将该 EOS 的权重从 0 恢复到 +1。同时在同一个 worker、同一领域和同一 256 token 位置区间中，随机将一个保留的普通正向 token 从 +1 改为 0。找不到匹配时保持原样。[奖励实现](../../reward_policy.py)

| IF 训练统计 | 数量 |
| --- | ---: |
| 有效回答 token | 9,758,855 |
| IF 教师给正奖励的 EOS | 4,965 |
| 其中被否决 | 2,379 |
| 成功恢复 / 缺少匹配 | 2,374 / 5 |
| 等量移除的普通正奖励 | 2,374 |
| 在同一批轨迹上，交换前 / 后的非零奖励数 | 7,892,877 / 7,892,877 |

[分领域、分位置统计](reward-summary.json) 覆盖 300 步 × 8 个 worker。八卡任务中断后重试，重复的 192 条记录按步号和 worker 去重，最终保留 2,400 条唯一记录。各分箱的非零奖励数均守恒。

## 冻结诊断

使用训练前后各自的学生，在同一批留出题上各生成一次，再由冻结教师对该批轨迹评分。450 道题中数学、代码、IF 各 150 道。下表只统计 150 道 IF 题，按原始共识规则计算交换前的否决率。该诊断与 IFBench 使用不同题目和生成设置。

| 学生 | 被否决的正向 EOS | 被否决的普通正向 token | 按位置匹配后的否决率差 | EOS 结束 / 达到上限 |
| --- | ---: | ---: | ---: | ---: |
| 初始 Qwen3-4B | 10/41（24.39%） | 91/9,913（0.92%） | +23.33 个百分点 | 146 / 4 |
| EOS Protect 第 300 步 | 34/50（68.00%） | 1,362/11,456（11.89%） | +52.83 个百分点 | 141 / 9 |

[诊断分箱明细](if-diagnostics.json) 按绝对回答位置每 256 token 分箱。仅使用两组均有正奖励的分箱，按正向 EOS 数对箱内否决率差加权。两次诊断都只有几十个正向 EOS，且学生生成的内容已变化。

## 训练记录与复现

![训练全程的策略梯度损失、策略熵、平均回答长度与触及长度上限的比例](training.png)

[逐步训练记录](training.csv) 覆盖全部三个领域。浅线为原值，深线为最近 10 步平均。训练学习率 1e-6，温度 1，回答上限 8,192 token，共识阈值 0.8。每 50 步保存一次，使用第 300 步的检查点评测。

基于 [实验代码 2089e8e](https://github.com/bw-wang19/MyOPD/tree/2089e8e58df2b1c7192a11fc74cf4b50d96f9108/experiments/cmopd-eos-veto)。[运行补丁](runtime.patch) 记录 Arrow 分批读写、rollout seed 兼容、虚拟环境路径、显存设置及汇总时的 GPU 数量检查。奖励函数和 worker 与该提交一致。

准备好[原复现资产](../../../../reproductions/kl-free-opd/README.md)后，在本分支的干净副本中从仓库根目录执行以下命令。[八卡配置](config.json) 覆盖默认的设备列表和全局 batch。新运行使用独立的空 `work` 目录。

```bash
EXP=experiments/cmopd-eos-veto
RESULT="$EXP/results/eos_protect-seed42"
REPRO=reproductions/kl-free-opd
PY="$REPRO/work/repro-env/bin/python"
ASSETS="$REPRO/work/inputs/c-mopd"
git apply --check "$RESULT/runtime.patch" && git apply "$RESULT/runtime.patch"
"$PY" "$EXP/prepare_runtime.py"
"$PY" "$EXP/prepare_data.py" --input "$ASSETS/data/train/table4.parquet" \
  --student "$ASSETS/models/Qwen3-4B" --output "$EXP/work/data" --seed 42 --per-domain 150
"$PY" "$EXP/run.py" --config "$RESULT/config.json" preflight
"$PY" "$EXP/run.py" --config "$RESULT/config.json" train --arm eos_protect --seed 42
"$PY" "$EXP/run.py" --config "$RESULT/config.json" eval --arm eos_protect --seed 42
```

[实验说明](../../README.md) 另列出冻结诊断和多组对照的操作方法。五组均完成了一步短测，完整训练与评测仅覆盖本页这一组。
