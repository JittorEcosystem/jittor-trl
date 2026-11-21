# 安装与使用

[English](quickstart.en.md)

使用 Python 3.11，在本仓目录执行。路径默认放用户状态目录，可通过变量覆盖。安装固定 Jittor/compat、TRL 0.29.1 和 Transformers 4.56.2。

当前 Jittor/compat 依赖固定到公开修复分支的完整提交，尚待上游合并；安装器不会自动跟随主分支。使用 uv 时，可将下面的创建环境和安装命令替换为 `uv venv --python 3.11 "$VENV_DIR"` 与 `uv pip install --python "$VENV_DIR/bin/python" .`，其余启用前端的步骤相同。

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

模型目录必须已有权重、配置和 tokenizer；本地 JSONL 每行含 `text`。示例调用官方 SFTTrainer。

```bash
python examples/sft.py --model "${MODEL_DIR:-$STATE/models/model}" \
  --dataset "${DATASET_PATH:-$STATE/data/train.jsonl}" --output "$STATE/sft-run" --backend jittor
```

默认设备为 CPU。CUDA 另需完整 SDK、`JT_BACKEND=cuda` 和 `--device cuda`。Ascend 验证使用 CANN 9.1.0 及匹配设备的算子包，Jittor 版本见 `compatibility.json` 的 `framework_sources.ascend`。加载 CANN 环境并安装该版本的 Jittor 和 compat 后，使用 `JT_BACKEND=acl` 和 `--device ascend` 运行。已验证范围见[支持矩阵](support.md)。

TRL 本版本可选 vLLM 要求 `>=0.10.2,<0.13.0`，与当前 jittor-vllm 的 0.29.0 版本声明不一致；此 vLLM 集成的 GRPO rollout 尚未完成联调。参见[官方教程](upstream-guide.md)、[支持范围](support.md)。

本包对固定 TRL 0.29.1 的实验性 GFPO 提供有源码校验的生成返回值适配，范围限定为不使用工具调用或环境掩码的路径。通过部署的 Torch 前端启动时自动注册；若程序先导入 Jittor，导入 Torch 前端后、导入 GFPO 前调用 `import jittor_trl; jittor_trl.arm()`。
