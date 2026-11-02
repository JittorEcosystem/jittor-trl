# 安装与使用

[English](quickstart.en.md)

使用 Python 3.11，在本仓目录执行。路径默认放用户状态目录，可通过变量覆盖。安装固定 Jittor/compat、TRL 0.29.1 和 Transformers 4.56.2；不注册空 adapter，不自动修改 TRL。

```bash
export STATE="${STATE:-${XDG_STATE_HOME:-$HOME/.local/state}/jittor-trl}"
VENV_DIR="${VENV_DIR:-$STATE/venv}"
mkdir -p "$STATE/tmp" "$STATE/jittor"
python3.11 -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install .
export PATH="$VENV_DIR/bin:$PATH"
export JITTOR_HOME="$STATE/jittor" TMPDIR="$STATE/tmp"
python -m jittor.compat.shim.deploy --target "$STATE/shim"
export PYTHONPATH="$STATE/shim${PYTHONPATH:+:$PYTHONPATH}"
export JITTOR_TORCH_SHIM=1 JITTOR_TORCH_KEEP_HOME=1 JT_BACKEND=cpu
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
```

模型目录必须已有权重、配置和 tokenizer；本地 JSONL 每行含 `text`。示例运行真实官方 SFTTrainer，当前 Jittor 执行仍待验收；遇到缺失能力应报错，不替换训练循环。

```bash
python examples/sft.py --model "${MODEL_DIR:-$STATE/models/model}" \
  --dataset "${DATASET_PATH:-$STATE/data/train.jsonl}" --output "$STATE/sft-run" --backend jittor
```

CPU 为默认设备；CUDA 另需完整 SDK、`JT_BACKEND=cuda` 与 `--device cuda`。ROCm/Ascend 执行器暂未接入。不得将 CPU fallback 当作 GPU 通过。

TRL 本版本可选 vLLM 要求 `>=0.10.2,<0.13.0`，与当前 jittor-vllm 的 0.29.0 不兼容；本仓不安装 vLLM，也不承诺 GRPO rollout。参见[官方教程](upstream-guide.md)、[支持范围](support.md)。
