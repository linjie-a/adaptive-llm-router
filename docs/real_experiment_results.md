# ARC-Challenge + Qwen2.5 最终真实实验结果

## 设置

- ARC-Challenge：1000 条，train/dev/test = 500/200/300。
- 小模型：Qwen2.5-0.5B-Instruct。
- 大模型：Qwen2.5-1.5B-Instruct。
- 硬件：NVIDIA GeForce RTX 2080 8GB。
- 精度与 batch：FP16，batch size 1。
- 候选答案使用条件对数概率评分，置信度是候选 softmax 最大值，熵是候选分布熵。
- PPO 使用 3 个随机种子，每组训练 30,000 steps；bootstrap 使用 2,000 次重采样。

## 基线曲线

| 策略 | Accuracy | Escalation | Latency/ms | Normalized cost |
|---|---:|---:|---:|---:|
| Always-small | 0.4867 | 0.0000 | 48.9 | 0.333 |
| Always-large | 0.7567 | 1.0000 | 80.5 | 1.000 |
| Threshold 0.4 | 0.5367 | 0.0867 | 56.4 | 0.420 |
| Threshold 0.5 | 0.5867 | 0.2067 | 65.9 | 0.540 |
| Threshold 0.6 | 0.6233 | 0.3200 | 76.2 | 0.653 |
| Threshold 0.7 | 0.6633 | 0.4667 | 87.5 | 0.800 |
| Threshold 0.8 | 0.6900 | 0.5933 | 97.7 | 0.927 |
| Threshold 0.9 | 0.7233 | 0.7133 | 106.8 | 1.047 |
| Threshold 0.95 | 0.7400 | 0.7733 | 111.5 | 1.107 |

## Fitted-Q contextual bandit

| lambda_large | Accuracy | Escalation | Latency/ms | Normalized cost |
|---:|---:|---:|---:|---:|
| 0.05 | 0.7567 | 0.9267 | 122.8 | 1.260 |
| 0.15 | 0.7233 | 0.7033 | 105.9 | 1.037 |
| 0.30 | 0.6467 | 0.4100 | 81.9 | 0.743 |

## PPO，多随机种子

| lambda_large | Accuracy mean±std | Escalation mean±std | Latency/ms | Normalized cost |
|---:|---:|---:|---:|---:|
| 0.05 | 0.7567 ± 0.0000 | 1.0000 ± 0.0000 | 129.4 | 1.333 |
| 0.15 | 0.7144 ± 0.0051 | 0.6811 ± 0.0201 | 104.4 | 1.014 |
| 0.30 | 0.6333 ± 0.0115 | 0.3544 ± 0.0360 | 78.6 | 0.688 |

## Bootstrap 95% 区间

| 策略 | Accuracy | 95% CI | Escalation | 95% CI |
|---|---:|---:|---:|---:|
| Always-small | 0.4867 | [0.4300, 0.5433] | 0.0000 | [0.0000, 0.0000] |
| Always-large | 0.7567 | [0.7067, 0.8033] | 1.0000 | [1.0000, 1.0000] |
| Threshold 0.9 | 0.7233 | [0.6733, 0.7701] | 0.7133 | [0.6633, 0.7633] |
| Fitted-Q 0.15 | 0.7233 | [0.6733, 0.7733] | 0.7033 | [0.6500, 0.7534] |
| PPO 0.15 seed 44 | 0.7133 | [0.6633, 0.7700] | 0.6833 | [0.6299, 0.7367] |

## 结论与限制

- Fitted-Q 在与 Threshold 0.9 相同准确率下少约 1 个百分点升级率，但 bootstrap 区间高度重叠，不能宣称统计显著。
- PPO 在 3 个随机种子下较稳定，但没有超过 fitted-Q 或阈值曲线。
- Threshold 0.7 可将大模型调用率降低 53.33%、参数量代理成本降低 20%，代价是准确率下降 9.34 个百分点。
- 顺序路由必须先运行小模型；当升级率较高时，端到端延迟和总计算成本可能超过直接运行大模型。
- 归一化成本按 0.5B/1.5B 参数规模估算，不等同于真实云端价格、能耗或 FLOPs 测量。

主结论不是“RL 一定优于阈值”，而是建立了可复现、能揭示失败模式的路由评估框架。

## vLLM 部署验证

项目已在 WSL2 Ubuntu 22.04 上使用 vLLM 0.7.3 部署 Qwen2.5-0.5B-Instruct。硬件为 RTX 2080 8GB，模型采用 FP16、最大长度 512，Windows 通过 OpenAI 兼容 API 调用。

随后使用同一模型 snapshot、同一批 ARC 提示、固定 16 个输出 token，对 Transformers 静态批处理与 vLLM 连续批处理进行了严格对照。每档使用 64 个请求并重复 3 次。

| Batch / concurrency | Transformers req/s | vLLM req/s | 同并行度加速 | vLLM 相对 TF batch=1 |
|---:|---:|---:|---:|---:|
| 1 | 1.56 | 2.88 | 1.85× | 1.85× |
| 4 | 5.74 | 10.52 | 1.83× | 6.76× |
| 8 | 11.62 | 19.47 | 1.68× | 12.51× |
| 16 | 21.99 | 36.22 | 1.65× | 23.28× |

并发 16 时，vLLM 相比 Transformers 静态 batch=16 的吞吐提高 1.65 倍，P95 延迟从 773.4 ms 降至 454.2 ms；相对 Transformers batch=1 顺序基线，服务吞吐提高 23.28 倍。后一个数字表示并发服务扩展，不表示单次前向计算加速 23.28 倍。

完整口径见 `docs/inference_backend_benchmark.md`，汇总数据保存在 `outputs/tables/qwen05b_transformers_vllm_comparison.json`。
