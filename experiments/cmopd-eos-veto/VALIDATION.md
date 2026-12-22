# 交付验证记录

验证对象：本分支 `experiments/cmopd-eos-veto/`，上游固定提交 `98f57414ac6e1e9d8141f1a01cae8d4a0f23f21e`。

## 后续 GPU 验证

五组均完成了一步训练和短评测。八卡 `eos_protect` 种子 42 完成第 300 步、2,729 道题的 Avg@8 评测和两轮各 450 题的冻结诊断。[结果报告](results/eos_protect-seed42/README.md)列出了训练时使用的配置、运行补丁与对照限制。

## 初次交付时已执行

- 50 项单元/集成检查全部通过，无跳过。覆盖奖励阈值、padding、EOS配对与分层计数守恒、随机确定性、数据隔离与去重、冻结模型身份、token对齐、多个EOS、CPU概率归一化、随机初始化微型因果模型的整序列/逐前缀一致性、模拟veRL worker输入输出、结果配对、断点恢复和代码指纹。
- 五组训练命令通过实际锁定上游 launcher 的 `--dry-run`，并使用 Hydra 1.3.2 与该上游配置成功 compose；确认 `token_reward_direct`、FP32优化权重、显式seed及实验参数均已进入配置。
- 从真实固定 Git commit 生成完整隔离运行时（1161文件），配置适配锚点校验及 Python 语法检查通过。新接口没有修改 `reproductions/` 下任何文件。
- 一次只读接口审查发现的中断恢复与运行配置指纹问题已修复并加入回归测试。
- `git diff --check` 通过；交付文件未包含本机绝对路径、密钥或模型/数据产物。

## 本地验证环境

macOS arm64，Python 3.9.6、PyTorch 2.6.0 CPU、Transformers 4.57.3、NumPy 1.26.4、PyArrow 19.0.1、Hydra 1.3.2。测试依赖安装在会话临时环境，没有改动目标复现环境。目标运行仍应使用仓库锁定的 Linux/CUDA Python 3.12 环境。

```bash
# 从仓库根运行；没有torch/transformers时相关测试会明确skip
python3 -m unittest discover -s experiments/cmopd-eos-veto/tests -v
```

`EOS_VETO_UPSTREAM_SOURCE` 测试变量可指向存放 `run_eval.py`、`ray_trainer.py`、`vllm_rollout_spmd.py` 三个固定上游源文件的本地目录，用于适配锚点检查；未设置时该检查明确skip。交付时已用真实上游文件运行通过。

## 初次交付时尚未执行

- 未运行真实 Qwen3/三教师推理、CUDA/FSDP/NCCL训练、vLLM评测或长训练。
- 未获得任何支持/否定EOS否决假设的实验结果。
- 接手人应先运行 README 中的 preflight 和五组 GPU smoke，检查奖励统计与真实结束原因，再执行多种子训练。
