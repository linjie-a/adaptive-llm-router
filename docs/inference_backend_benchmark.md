# Transformers 与 vLLM 严格生成基准

## 目的

早期 vLLM 验证使用 40 个短请求、并发 4、最多生成 4 个 token，只能证明 API 链路已经跑通。该 workload 与 ARC 路由实验中的 Transformers 条件概率评分不同，因此不能计算加速倍数。

本基准重新构造完全匹配的生成任务，用于回答两个问题：

1. 在相同并行度下，vLLM 连续批处理相对 Transformers 静态批处理是否仍有优势？
2. 作为在线服务，vLLM 并发吞吐相对 Transformers batch=1 顺序推理提高多少？

## 公平性控制

- 物理硬件：同一张 NVIDIA GeForce RTX 2080 8GB。
- 模型：同一个 Qwen2.5-0.5B-Instruct snapshot `7ae557604adf67be50417f59c2c2f167def9a775`。
- 精度：FP16。
- 输入：ARC-Challenge test split 前 64 条合格提示。
- 输入长度：56～158 token，平均 88.78 token。
- 输出：每条强制生成 16 token，关闭随机采样并忽略提前 EOS。
- 上下文上限：512 token。
- 预热：每档 8 个请求。
- 重复：batch/concurrency 1、4、8、16 各重复 3 次。
- workload SHA256：`ec383b1393d71ec9d628adb7ea5dfca33c76b50b63436f2e090191037c894a91`。

Transformers 测量包含 prompt tokenization、CPU 到 GPU 搬运和 `generate()`；vLLM 测量包含 Windows 到 WSL 的 HTTP API 开销。两端使用相同的已渲染 prompt 文本。

由于 vLLM 0.7.3 的兼容约束，两端软件栈不同：Transformers 基线使用 PyTorch 2.13.0+cu126 / Transformers 4.57.6，vLLM 使用 PyTorch 2.5.1+cu124 / Transformers 4.48.3。硬件、模型权重、提示、精度和生成长度保持一致。

## 结果

| Batch / concurrency | Transformers req/s | vLLM req/s | 同并行度加速 | vLLM 相对 TF batch=1 | TF P95/ms | vLLM P95/ms |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.56 | 2.88 | 1.85× | 1.85× | 671.1 | 367.3 |
| 4 | 5.74 | 10.52 | 1.83× | 6.76× | 822.9 | 407.4 |
| 8 | 11.62 | 19.47 | 1.68× | 12.51× | 710.8 | 442.9 |
| 16 | 21.99 | 36.22 | 1.65× | 23.28× | 773.4 | 454.2 |

![Transformers 与 vLLM 严格吞吐对照](../outputs/figures/qwen05b_transformers_vllm_benchmark.png)

## 可以使用的结论

- 单请求下，vLLM 吞吐为 Transformers 的 1.85 倍，P95 延迟降低 45.3%；该结果已经包含 vLLM HTTP 开销。
- 并发 16 时，vLLM 达到 36.22 requests/s，相比 Transformers 静态 batch=16 提高 1.65 倍，P95 延迟降低 41.3%。
- 若以 Transformers batch=1 顺序推理作为在线服务基线，vLLM 并发 16 的服务吞吐提高 23.28 倍。

“23.28 倍”是并发服务相对顺序基线的吞吐扩展，不等同于单次模型前向计算快了 23.28 倍。进行同并行度框架比较时，应使用 1.65～1.85 倍的结果。

## 复现

首次运行时，Transformers会从Hugging Face下载模型；设置`HF_HOME`可以指定缓存目录。离线复现时增加`--local-files-only`。

先停止 vLLM，运行 Transformers：

```powershell
wsl -d Ubuntu-22.04 -- bash "/mnt/c/path/to/adaptive-llm-router/scripts/stop_vllm_wsl.sh"
python scripts/benchmark_generation_backend.py `
  --backend transformers `
  --model-path Qwen/Qwen2.5-0.5B-Instruct `
  --requests 64 --warmup-requests 8 --repeats 3 `
  --parallelism 1,4,8,16 --output-tokens 16 `
  --output outputs/tables/qwen05b_transformers_matched_benchmark.json
```

重新启动 vLLM 后运行相同 workload：

```powershell
wsl -d Ubuntu-22.04 -- bash "/mnt/c/path/to/adaptive-llm-router/scripts/start_vllm_wsl.sh"
python scripts/benchmark_generation_backend.py `
  --backend vllm `
  --model-path Qwen/Qwen2.5-0.5B-Instruct `
  --requests 64 --warmup-requests 8 --repeats 3 `
  --parallelism 1,4,8,16 --output-tokens 16 `
  --output outputs/tables/qwen05b_vllm_matched_benchmark.json
```

最后运行 `scripts/compare_generation_benchmarks.py` 生成汇总 JSON、CSV 和图表。
