# Adaptive LLM Router

[![CI](https://github.com/linjie-a/adaptive-llm-router/actions/workflows/ci.yml/badge.svg)](https://github.com/linjie-a/adaptive-llm-router/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

面向大模型在线服务中“全量调用大模型成本高、统一使用小模型质量不足”的问题，本项目实现一个按请求不确定性动态分配算力的级联路由系统：先运行小模型，仅将低置信度请求升级到较强模型，并系统评估准确率、升级率、延迟和计算成本之间的权衡。

## 核心结果

真实实验使用 ARC-Challenge 1000 条样本、Qwen2.5-0.5B/1.5B、RTX 2080 8GB 和 FP16 推理。

| 策略 | Accuracy | 大模型调用率 | 平均延迟 | 归一化成本 |
|---|---:|---:|---:|---:|
| Always-small | 48.67% | 0% | 48.9 ms | 0.333 |
| Always-large | 75.67% | 100% | 80.5 ms | 1.000 |
| Confidence threshold 0.7 | 66.33% | 46.67% | 87.5 ms | 0.800 |
| Fitted-Q, λ=0.15 | 72.33% | 70.33% | 105.9 ms | 1.037 |
| PPO, λ=0.15, 3 seeds | 71.44% ± 0.51% | 68.11% ± 2.01% | 104.4 ms | 1.014 |

阈值 0.7 相对 Always-large 减少 53.33% 的大模型调用，并将按参数量估算的归一化成本降低 20%，但准确率下降 9.34 个百分点。PPO 和 Fitted-Q 没有显著超过阈值基线；项目保留并分析这一负结果。

## vLLM 严格对照

使用同一 Qwen2.5-0.5B 模型快照、同一批 64 条 ARC 提示、FP16、固定 16 个输出 token，对 batch/concurrency 1、4、8、16 各重复 3 次：

| Batch / concurrency | Transformers req/s | vLLM req/s | 同并行度提升 |
|---:|---:|---:|---:|
| 1 | 1.56 | 2.88 | 1.85× |
| 4 | 5.74 | 10.52 | 1.83× |
| 8 | 11.62 | 19.47 | 1.68× |
| 16 | 21.99 | 36.22 | 1.65× |

并发 16 时，vLLM 相比 Transformers 静态 batch=16 的 P95 延迟降低 41.3%。相对 Transformers batch=1 顺序服务的 23.28× 吞吐提升包含并发扩展收益，不能解释为单次模型前向加速。

![Matched Transformers and vLLM benchmark](outputs/figures/qwen05b_transformers_vllm_benchmark.png)

## 系统流程

```text
ARC question
    │
    ▼
Qwen2.5-0.5B ──► confidence / entropy / length features
    │                              │
    │                              ▼
    │                 Threshold / Fitted-Q / PPO
    │                              │
    ├──────── accept small model ◄─┤
    │                              │
    └──────── escalate to 1.5B  ◄──┘
                                   │
                                   ▼
                Accuracy / Escalation / Latency / Cost
```

基础模型不进行微调。两个模型的推理结果先保存为 JSONL 缓存，路由训练阶段只学习“接受小模型”或“升级大模型”的决策。

## 功能

- Qwen 因果语言模型的选择题条件概率评分；
- 置信度、预测熵和长度特征；
- Always-small、Always-large 和阈值基线；
- Policy-gradient、Fitted-Q contextual bandit；
- Gymnasium 环境与 Stable-Baselines3 PPO；
- 多随机种子和 2000 次 bootstrap 置信区间；
- vLLM OpenAI 兼容服务与匹配后端基准；
- pytest 自动化测试与 GitHub Actions CI。

## 仓库结构

```text
adaptive-llm-router/
├─ configs/                 实验配置
├─ data/                    本地数据目录，生成内容不提交
├─ docs/                    实验、部署和基准说明
├─ outputs/                 精简结果表与最终图表
├─ scripts/                 数据、训练、评估和部署入口
├─ src/adaptive_router/     核心Python包
└─ tests/                   单元测试
```

## 安装

建议使用 Python 3.11：

```bash
git clone https://github.com/linjie-a/adaptive-llm-router.git
cd adaptive-llm-router
python -m venv .venv
```

Windows PowerShell：

```powershell
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[experiment,ppo,dev]"
```

Linux/macOS：

```bash
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[experiment,ppo,dev]"
```

真实模型推理需要额外安装：

```bash
python -m pip install -e ".[llm]"
```

本机完整锁定环境见 `requirements-lock.txt`；vLLM WSL 环境见 `requirements-vllm-wsl.txt`。

## 快速演示

快速演示使用确定性合成缓存，不下载模型：

```bash
python scripts/prepare_data.py
python scripts/run_baselines.py
python scripts/train_rl_router.py
python scripts/make_figures.py
python -m pytest
```

## 真实 ARC/Qwen 实验

原始数据、模型权重和预测缓存不提交到仓库。运行以下命令可重新生成：

```bash
python scripts/prepare_real_data.py \
  --output data/processed/arc_challenge_1000.jsonl \
  --train-count 500 --dev-count 200 --test-count 300

python scripts/run_inference.py \
  --input data/processed/arc_challenge_1000.jsonl \
  --output data/predictions/arc_qwen_1000_predictions.jsonl \
  --cache-dir data/predictions/model_caches_1000 \
  --device cuda --batch-size 1

python scripts/run_baselines.py \
  --config configs/arc_qwen_1000.yaml \
  --output outputs/tables/arc_qwen_1000_baseline_metrics.csv

python scripts/train_rl_router.py \
  --config configs/arc_qwen_1000.yaml \
  --output outputs/tables/arc_qwen_1000_fitted_q_metrics.csv \
  --checkpoint-dir outputs/checkpoints/arc_qwen_1000_fitted_q

python scripts/train_ppo_router.py \
  --config configs/arc_qwen_1000.yaml \
  --output outputs/tables/arc_qwen_1000_ppo_seed_metrics.csv \
  --summary-output outputs/tables/arc_qwen_1000_ppo_summary_metrics.csv \
  --checkpoint-dir outputs/checkpoints/arc_qwen_1000_ppo
```

Windows PowerShell 中将续行符 `\` 替换为反引号 `` ` ``。

## vLLM 部署

vLLM 建议在 Linux 或 WSL2 中运行：

```bash
python3 -m venv ~/venvs/adaptive-router-vllm
source ~/venvs/adaptive-router-vllm/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-vllm-wsl.txt
bash scripts/start_vllm_wsl.sh
```

健康检查：

```bash
curl http://127.0.0.1:8000/v1/models
```

详细说明见 [docs/vllm_setup.md](docs/vllm_setup.md)。

## 结果与复现说明

- [真实路由实验结果](docs/real_experiment_results.md)
- [Transformers/vLLM匹配基准](docs/inference_backend_benchmark.md)
- [实验日志](docs/experiment_log.md)
- [研究与限制说明](docs/research_report.md)

公开仓库只保留精简指标、原始基准统计和最终图表。ARC 数据和 Qwen 模型请从上游来源获取。

## 局限

- 0.5B/1.5B 是受 8GB 显存限制的实验组合，不代表生产模型规模；
- 路由状态特征有限，PPO/Fitted-Q 未显著超过简单阈值；
- 顺序路由必须先运行小模型，高升级率时延迟可能高于 Always-large；
- 归一化成本按参数量估算，不等于真实云端价格、能耗或 FLOPs；
- vLLM 和 Transformers 因兼容要求使用不同 PyTorch/Transformers 版本，硬件、模型权重、提示、精度和输出长度保持一致。

## 致谢

- [AI2 ARC](https://allenai.org/data/arc)
- [Qwen2.5](https://huggingface.co/Qwen)
- [Hugging Face Transformers](https://github.com/huggingface/transformers)
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- [vLLM](https://github.com/vllm-project/vllm)

## License

本项目代码以 [MIT License](LICENSE) 发布。数据集、模型权重和第三方依赖遵循各自的上游许可证。
