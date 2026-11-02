# Installation and usage

[中文](quickstart.md)

Use Python 3.11 from this checkout. Defaults live under the user state directory and can be overridden. Installation pins Jittor/compat, TRL 0.29.1 and Transformers 4.56.2. No empty adapter is registered and TRL is not patched.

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

The local model must contain weights, configuration and tokenizer; local JSONL rows need a `text` field. The example invokes the original SFTTrainer; Jittor execution remains pending. Missing capabilities fail without replacing the training loop.

```bash
python examples/sft.py --model "${MODEL_DIR:-$STATE/models/model}" \
  --dataset "${DATASET_PATH:-$STATE/data/train.jsonl}" --output "$STATE/sft-run" --backend jittor
```

CPU is the default. CUDA also requires the full SDK, `JT_BACKEND=cuda` and `--device cuda`. ROCm/Ascend runners are not implemented. CPU fallback cannot establish GPU support.

This TRL release requires optional vLLM `>=0.10.2,<0.13.0`, incompatible with the current jittor-vllm 0.29.0 pin. This repository does not install vLLM or claim GRPO rollout support. See [official tutorials](upstream-guide.en.md) and [support](support.en.md).
