# MyOPD

本仓库记录大语言模型在策略蒸馏（OPD）的复现实验。每篇论文一份独立目录，后续自研实验使用独立目录。

- [KL-Free-OPD 复现](reproductions/kl-free-opd/README.md)包含可运行脚本、依赖与资产版本、表 2 和表 4 的完整评估汇总，以及 IFBench 诊断。
- [C-MOPD EOS 否决实验](experiments/cmopd-eos-veto/README.md)已完成 [EOS Protect 单种子实验](experiments/cmopd-eos-veto/results/eos_protect-seed42/README.md)。IFBench loose 为 29.67%，历史 C-MOPD 为 30.00%。报告含十项基准、训练曲线和逐题得分。

KL-Free-OPD 复现报告和结果汇总也可在 [Hugging Face · Makise-Kurisu/MyOPD](https://huggingface.co/Makise-Kurisu/MyOPD) 获取。
