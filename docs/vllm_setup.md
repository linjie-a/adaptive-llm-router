# WSL2 / vLLM 部署说明

## 已验证环境

- Windows 10 22H2、WSL2、Ubuntu 22.04；
- NVIDIA GeForce RTX 2080 8GB；
- Windows驱动560.94，WSL CUDA接口12.6；
- Linux Python 3.10、PyTorch 2.5.1+cu124、vLLM 0.7.3；
- Qwen2.5-0.5B-Instruct FP16 OpenAI兼容API。

WSL直接使用Windows NVIDIA驱动，不要在Ubuntu中重复安装完整显卡驱动。

## 兼容版本

本项目为RTX 2080和560系列驱动固定以下组合：

```text
vllm==0.7.3
torch==2.5.1+cu124
transformers==4.48.3
tokenizers==0.21.0
huggingface-hub==0.28.1
numpy==1.26.4
```

vLLM 0.7.3不能直接搭配Transformers 5.x，后者删除了该版本vLLM仍使用的tokenizer属性。

## 安装

在Ubuntu中进入仓库目录后执行：

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip build-essential libnuma1 git curl
python3 -m venv ~/venvs/adaptive-router-vllm
source ~/venvs/adaptive-router-vllm/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements-vllm-wsl.txt
python -m pip check
```

默认模型缓存位置是`~/.cache/huggingface`。需要使用其他磁盘时，在启动前设置：

```bash
export HF_HOME=/path/to/huggingface-cache
```

## 启动与停止

Ubuntu中启动：

```bash
bash scripts/start_vllm_wsl.sh
```

Windows PowerShell中启动时，将示例路径替换为仓库的WSL路径：

```powershell
wsl -d Ubuntu-22.04 -- bash "/mnt/c/path/to/adaptive-llm-router/scripts/start_vllm_wsl.sh"
```

日志默认保存在：

```text
~/vllm_qwen05b.log
```

停止服务：

```bash
bash scripts/stop_vllm_wsl.sh
```

健康检查：

```bash
curl http://127.0.0.1:8000/v1/models
```

默认启动参数针对8GB RTX 2080设置为FP16、最大长度512、显存利用率0.85、最大并发序列数16，并强制使用XFormers attention后端。

可通过环境变量覆盖模型和环境：

```bash
export VLLM_MODEL_PATH=Qwen/Qwen2.5-0.5B-Instruct
export VLLM_SERVED_MODEL=Qwen/Qwen2.5-0.5B-Instruct
export VLLM_VENV=$HOME/venvs/adaptive-router-vllm
```

## 快速API基准

在Windows或Linux的项目Python环境中执行：

```bash
python scripts/benchmark_vllm_api.py \
  --base-url http://127.0.0.1:8000/v1 \
  --model Qwen/Qwen2.5-0.5B-Instruct \
  --requests 40 \
  --concurrency 4 \
  --timeout 120 \
  --output outputs/tables/vllm_qwen_0.5b_benchmark.json
```

该4-token测试主要用于验证服务可用性。严格Transformers/vLLM匹配对照见[推理后端基准](inference_backend_benchmark.md)。
