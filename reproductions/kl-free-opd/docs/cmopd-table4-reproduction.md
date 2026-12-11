# 修订稿表 4 的三教师复现

本地对照使用领域路由 MOPD，实验组使用 C-MOPD（ε = 0.8）。两组均用 Qwen3-4B 学生并关闭聊天模板的思考模式。数学和代码教师取公开的 Step500 和 Step300 权重。指令遵循教师取公开同名 Qwen3-4B-IF-RL-Specialist，作者修订稿只给出了名称。加载时适配 Transformers 4.57.x 的 tokenizer 配置，沿用原权重和 token ID。 [模型与数据版本](../provenance/cmopd-assets.json) · [OpenReview 投稿页](https://openreview.net/forum?id=kK5dgC2n6K)

两组共用作者公开的 50,552 道数学和代码题，另从 NVIDIA IF-RL 用种子 42 抽出 10,000 道指令题。作者没有公布抽样索引。采用完整 Qwen3 提示模板后，36 条代码题和 73 条指令题超过训练上限 1,024 token，由训练器过滤。 [抽样记录](../provenance/cmopd-training-data.json)

## 训练和评估

- 两组各训练 300 步，步数取自修订稿图 5 的训练曲线终点。训练使用四张 H100、学习率 1e-6、全局 batch 256、最大提示 1,024 token、最大回答 8,192 token 和采样温度 1.0。两组使用 BF16 采样和教师前向、FP32 学生优化权重和 AdamW 状态卸载。训练日志中的辅助正确率占位为 0，学生更新使用教师逐 token 奖励。
- 报告中的 MOPD 在共享节点上并行训练，启用 vLLM eager 模式、学生参数卸载和分块熵计算。MOPD 初始 vLLM 显存比例为 0.23，每卡最多并发 48 条。第 60 步保存后，从同一四卡检查点恢复，把显存比例和并发调整为 0.30 和 64。调度可用 `tune_mopd_rollout.sh`，主流水线也可在空闲四卡上顺序运行。
- 评估使用同一份 2,729 道题的十基准数据，每题采样 8 次，温度 0.7、top-p 0.95、回答上限 16,384 token。提示上限设为 1,792 token，完整保留 8 道超过 1,024 token 的 LiveCodeBench 题和 2 道 OlympiadBench 题。IFBench 采用 AllenAI 的 prompt-level loose。代码回答在 Bubblewrap 中运行判题器。
- 两组均通过一次参数更新、保存检查点及十基准各一题的端到端冒烟运行。

## 完整结果

| 基准 | 论文 MOPD | 本地 MOPD | 论文 C-MOPD | 本地 C-MOPD |
| --- | ---: | ---: | ---: | ---: |
| AIME24 | 57.4 | 59.58 | 59.1 | 62.08 |
| AIME25 | 50.5 | 54.17 | 52.4 | 55.00 |
| AMC | 84.9 | 85.84 | 87.1 | 86.30 |
| MATH500 | 92.5 | 93.53 | 93.3 | 92.80 |
| Minerva | 32.5 | 37.27 | 33.9 | 37.64 |
| OlympiadBench | 58.2 | 60.13 | 58.7 | 60.09 |
| LiveCodeBench v6 | 28.6 | 38.07 | 30.5 | 36.93 |
| HumanEval | 84.8 | 92.45 | 86.6 | 91.23 |
| MBPP | 52.9 | 55.40 | 54.8 | 55.15 |
| IFBench | 40.6 | 39.00 | 42.5 | 30.00 |
| 十基准等权平均 | 58.29 | 61.54 | 59.89 | 60.72 |

数值为 Avg@8 百分比。论文宏均值的 C-MOPD 减 MOPD 差值是 +1.60 个百分点，本地是 −0.82。其余九个基准的本地平均差值为 +0.0865 个百分点。 [机器可读结果](../results/cmopd-table4.json)

### IFBench 诊断

| 本地实验 | Prompt-level loose | Prompt-level strict | 回答字符数中位数 |
| --- | ---: | ---: | ---: |
| MOPD | 39.000% | 37.958% | 357.5 |
| C-MOPD | 30.000% | 27.250% | 1,151.0 |
| 公开同名 IF 教师 | 41.875% | 38.667% | 177.0 |

诊断覆盖每个模型的 300 道题和 2,400 个输出，宽松重判与保存的分数逐条一致。两组学生的 tokenizer 和聊天模板相同，所有 IFBench 题渲染后均在 290 token 以内。使用 9 月版本的六项变动前规则对保存输出重判，MOPD 和 C-MOPD 分别为 40.00% 和 30.54%。同一检查点对按题 bootstrap 的 95% 区间为 −13.46 至 −4.63 个百分点。这个区间只反映当前两份检查点在题目层面的波动。教师权重 revision、IF 训练抽样与具体训练过程对差异的影响还有待对照实验。 [IFBench 诊断结果](../results/ifbench-diagnostic.json) · [AllenAI 判题器变更](https://github.com/allenai/IFBench/compare/1c40f0c...36e538d)
