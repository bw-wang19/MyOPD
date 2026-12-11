# KL-Free-OPD 复现

这份独立复现覆盖《Do We Really Need KL Divergence for On-Policy Distillation of Large Language Models?》修订稿表 2 的 1.5B 数学对照，以及表 4 的三教师 MOPD 和 C-MOPD（ε = 0.8）对照。论文的公开预印本包含两教师实验。 [OpenReview 投稿页](https://openreview.net/forum?id=kK5dgC2n6K) · [arXiv 预印本](https://arxiv.org/abs/2609.33791)

## 结果

| 实验 | 方法 | 论文 Avg@8（%） | 本地 Avg@8（%） |
| --- | --- | ---: | ---: |
| 表 2，六个数学基准等权平均 | 初始学生 | 41.0 | 42.86 |
| 表 2，六个数学基准等权平均 | 教师 | 56.5 | 56.64 |
| 表 2，六个数学基准等权平均 | OPD | 54.7 | 44.12 |
| 表 2，六个数学基准等权平均 | BinaryOPD | 54.9 | 43.92 |
| 表 4，十个基准等权平均 | MOPD | 58.29 | 61.54 |
| 表 4，十个基准等权平均 | C-MOPD（ε = 0.8） | 59.89 | 60.72 |
| 表 4，IFBench | MOPD | 40.6 | 39.0 |
| 表 4，IFBench | C-MOPD（ε = 0.8） | 42.5 | 30.0 |

本地表 2 两种蒸馏方法得分接近，且都低于论文报告。表 4 的本地差值为 −0.82 个百分点，IFBench 一项贡献 −0.90 个百分点。对同一批输出来做严格判分时，MOPD 为 37.96%，C-MOPD 为 27.25%。同一评估协议下，公开同名 IF 教师为 41.875%（loose）和 38.67%（strict）。

- [表 2 逐项结果](results/iclr2027/table2.md) · [训练损失图](results/iclr2027/training-loss.png)
- [表 4 实验报告](docs/cmopd-table4-reproduction.md) · [表 4 逐项结果](results/cmopd-table4.json)
- [IFBench 诊断](results/ifbench-diagnostic.json) · [veRL 冒烟结果](results/verl_training_smoke.json) · [PyTorch 单步检查](results/native_smoke.json)

结果镜像见 [Hugging Face · Makise-Kurisu/MyOPD](https://huggingface.co/Makise-Kurisu/MyOPD)。

## 环境和上游

在本目录运行以下命令。测试环境为 Linux x86-64、NVIDIA H100、Python 3.12、PyTorch 2.8.0、vLLM 0.11.0 和 FlashAttention 2.8.1。环境脚本需要 `uv`、`git` 和 `curl`。启动器使用 Bash。三教师训练及评估还使用 `flock` 和 `rg`。代码评估使用 Bubblewrap。

```bash
bash setup_upstream.sh
bash setup_env.sh
```

上游初始化检出 `98f57414ac6e1e9d8141f1a01cae8d4a0f23f21e`，再应用本项目的[评估适配补丁](patches/upstream-eval.patch)。补丁增加采样参数、截断和自定义判题入口。上游文件及其许可证、声明随原上游检出。环境、下载文件、权重和重新运行生成的报告写入 `work/`。 [LeapLabTHU 官方源代码](https://github.com/LeapLabTHU/KL-Free-OPD/tree/98f57414ac6e1e9d8141f1a01cae8d4a0f23f21e)

## 数据复现路径

以下命令从 `reproductions/kl-free-opd/` 运行。表 2 用 `bash fetch_math_inputs.sh` 下载训练和评估 Parquet，`run_math.sh` 直接读取 `work/inputs/data/` 下的文件。运行 `bash fetch_math_inputs.sh --help` 可查看具体文件名和 SHA-256 校验方式。

表 4 先运行 `work/repro-env/bin/python scripts/acquire_cmopd_inputs.py`，再运行 `work/repro-env/bin/python prepare_cmopd_data.py`。后一步也由 `run_cmopd_pipeline.sh` 自动执行。训练和评估脚本读取 `work/inputs/c-mopd/data/`。运行 `work/repro-env/bin/python prepare_cmopd_data.py --help` 可查看来源、抽样规则和各 Parquet 的路径。

如果只需要核对实验使用的数据，可以运行 Hugging Face 上的 `data/reconstruct.py`。它将八份 Parquet 写入指定目录，并对照固定清单校验行数和 SHA-256。这里的表 4 指令样本对应本次复现的 10,000 行抽样。 [独立数据重建入口](https://huggingface.co/Makise-Kurisu/MyOPD/tree/main/reproductions/kl-free-opd/data)

## 表 2 · 1.5B 数学实验

学生为 DeepSeek-R1-Distill-Qwen-1.5B，教师为 JustRL-DeepSeek-1.5B，采用作者发布的 DAPO-Math-17k。下载脚本固定模型与数据版本并校验主要文件的 SHA-256。冒烟测试每组在单卡更新一步，评估 12 道题并每题采样一次。

```bash
bash fetch_math_inputs.sh
CUDA_VISIBLE_DEVICES=0 bash run_math.sh train smoke opd
CUDA_VISIBLE_DEVICES=0 bash run_math.sh train smoke binaryopd
CUDA_VISIBLE_DEVICES=0 bash run_math.sh eval smoke opd
CUDA_VISIBLE_DEVICES=0 bash run_math.sh eval smoke binaryopd
```

以下命令复跑已发布的两卡、165 步流程并重新生成独立报告。GPU 编号须对应当前机器的可用设备。

```bash
bash scripts/run_table2.sh train 0,1
bash scripts/run_table2.sh baselines 0,1
work/repro-env/bin/python scripts/write_table2_report.py
```

全量评估每题采样八次、温度 0.7、top-p 0.95，回答上限 16,384 token。评估提示上限为 1,280 token，保留两道超过论文 1,024 token 上限的题目。表 2 的六个基准共 1,590 道题，统计时排除数据文件额外附带的 136 道 IMO-Bench。新报告写在 `work/iclr2027-repro/metrics/table2.md`。

## 表 4 · 三教师实验

下载脚本会校验数据和权重。公开的数学、代码训练数据共 50,552 条，本次复现以种子 42 从 NVIDIA IF-RL 抽取 10,000 条指令题。修订稿未给出抽样索引和 IF 教师 checkpoint revision。复现使用公开同名教师，锁定的确切版本及校验值见[资产清单](provenance/cmopd-assets.json)，抽样与长度统计见[训练数据说明](provenance/cmopd-training-data.json)。

```bash
work/repro-env/bin/python scripts/acquire_cmopd_inputs.py
bash setup_cmopd_judges.sh
CUDA_VISIBLE_DEVICES=0,1,2,3 bash run_cmopd_pipeline.sh
```

流水线准备第三位教师的兼容 tokenizer 配置、生成训练和评估 Parquet，先完成两组冒烟测试，再各进行 300 步训练并评估。正式评估共 2,729 道题，每题采样八次。提示上限 1,792 token 以保留十道较长题目的题面，回答上限为 16,384。IFBench 使用 AllenAI 的 prompt-level loose 指标。重新运行的汇总写在 `work/cmopd-repro/table4-comparison.json`。

可用 `run_cmopd.sh {train|eval} {smoke|table4} {mopd|cmopd}` 单独启动一组，用 `run_if_teacher_eval.sh` 独立评估 IF 教师。评估日志给出每次的运行目录。使用 `summarize_ifbench.py --help` 查看对已有输出重判 strict 和 loose 的参数。

## 来源与产物

[资产清单](provenance/cmopd-assets.json)和下载脚本为各数据集和模型记录实际使用的公开版本。发布的报告只包含汇总结果和自制图表。论文、训练和评估数据、模型各自使用原发布地址及其许可说明。
