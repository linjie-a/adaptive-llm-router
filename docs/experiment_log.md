# 实验日志

## 2026-07-15：工程阶段 A

- 从交接包恢复任务背景和项目边界。
- 检测到本机 NVIDIA GeForce RTX 2080 8GB；默认 Python 3.7.6 过旧；WSL2 尚未配置完成。
- 建立统一 prediction-cache schema、四项核心指标和顺序路由成本口径。
- 实现 always-small、always-large、confidence/entropy threshold、policy-gradient contextual bandit。
- 实现 Gymnasium 兼容缓存环境、伪造缓存生成器、命令行实验脚本和 pytest。
- 使用官方 `defaults` 通道建立 `adaptive-router`（Python 3.11.15）Conda 环境；核心、可视化、Gymnasium 与开发依赖安装成功。
- 默认 Python 3.7.6 和新建 Python 3.11.15 环境均通过 10/10 单元测试；Python 3.11 环境完整跑通 baseline 与三组 bandit 训练。
- Gymnasium 官方 `check_env` 检查通过；Python 3.11 重新生成主图成功。

> 当前伪造数据结果只用于验证工程逻辑，不能写入简历。简历仅可使用后续真实数据与真实模型实验数字。

## 2026-07-15：真实 ARC/Qwen 实验

- 安装并验证 PyTorch 2.13.0+cu126、Transformers 4.57.6、Datasets 3.6.0、Accelerate 1.14.0。
- RTX 2080 CUDA 张量计算通过；依赖检查无冲突。
- 下载 ARC-Challenge 并固定 300/100/100 的 train/dev/test 子集。
- 顺序运行 Qwen2.5-0.5B-Instruct 与 Qwen2.5-1.5B-Instruct，共完成 500×2 条候选答案概率推理。
- 测试集 always-small / always-large 准确率为 51% / 77%，平均推理时间约 49.1ms / 78.7ms。
- 原 policy-gradient bandit 在真实数据上塌缩为全升级或全不升级；保留结果并增加 fitted-Q contextual bandit。
- fitted-Q 三组 `lambda_large` 的升级率为 95%、67%、24%，准确率为 78%、72%、58%。
- 开发集选出的阈值策略整体仍优于 fitted-Q；未隐藏 RL 未超过规则基线的结果。
- 新增 Accuracy–Escalation 与 Accuracy–Normalized-Cost 图。

## 2026-07-15：1000 条扩展、PPO 与稳健性评估

- 将 ARC-Challenge 扩展至 1000 条，train/dev/test = 500/200/300，并重新完成 2000 次模型推理缓存。
- Always-small / Always-large 测试准确率稳定为 48.67% / 75.67%。
- 完成 Stable-Baselines3 PPO：3 个随机种子 × 3 组 `lambda_large` × 30,000 steps。
- PPO 在 `lambda_large=0.15` 下准确率 71.44%±0.51%，升级率 68.11%±2.01%，未超过 fitted-Q 或阈值。
- 对 5 个最终策略执行 2,000 次 bootstrap，输出 Accuracy、升级率、延迟和归一化成本的 95% 区间。
- 生成 threshold、fitted-Q、PPO 同图的最终 Accuracy–Cost 图。
- 生成 `requirements-lock.txt`，安装 Conda 环境内 Git 2.51 并初始化 `main` 分支仓库。

## 2026-07-16：vLLM 部署与严格后端对照

- 启用 WSL2 Ubuntu 22.04，确认 RTX 2080 GPU 透传与 CUDA 12.6 驱动接口正常。
- 在独立 Linux 虚拟环境安装 vLLM 0.7.3、PyTorch 2.5.1+cu124，并固定 Transformers 4.48.3 解决 5.x tokenizer 不兼容。
- 部署 Qwen2.5-0.5B-Instruct OpenAI 兼容 API，复用 `E:` 盘 Hugging Face 模型缓存。
- 构造相同模型 snapshot、相同 64 条 ARC prompt、FP16、固定 16 token、3 次重复的严格生成基准。
- 并发 16 时，vLLM 为 36.22 requests/s，Transformers 静态 batch=16 为 21.99 requests/s，同并行度提升 1.65 倍。
- 相对 Transformers batch=1 顺序基线，vLLM 并发 16 的服务吞吐提升 23.28 倍；该数字不解释为单次前向加速。
