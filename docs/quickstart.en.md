# Installation and usage

[中文](quickstart.md)

Use Python 3.11 from this checkout. Defaults live under the user state directory and can be overridden. Installation pins Jittor/compat, TRL 0.29.1 and Transformers 4.56.2.

Jittor/compat currently resolve to a full commit on the public fix branch, pending upstream integration; installation does not follow a moving main branch. With uv, replace the environment creation and installation commands below with `uv venv --python 3.11 "$VENV_DIR"` and `uv pip install --python "$VENV_DIR/bin/python" .`. The frontend activation steps remain the same.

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

The local model must contain weights, configuration and tokenizer; local JSONL rows need a `text` field. The example invokes the official SFTTrainer.

```bash
python examples/sft.py --model "${MODEL_DIR:-$STATE/models/model}" \
  --dataset "${DATASET_PATH:-$STATE/data/train.jsonl}" --output "$STATE/sft-run" --backend jittor
```

CPU is the default. CUDA also requires the full SDK, `JT_BACKEND=cuda` and `--device cuda`. Ascend validation uses CANN 9.1.0 with the matching device operator package and the Jittor revision in `compatibility.json` under `framework_sources.ascend`. Load CANN and install that Jittor/compat revision before running with `JT_BACKEND=acl` and `--device ascend`. See the [support matrix](support.en.md) for the verified scope.

This TRL release requires optional vLLM `>=0.10.2,<0.13.0`, which differs from the current jittor-vllm 0.29.0 pin. GRPO rollout with this vLLM integration has not been tested end to end. See [official tutorials](upstream-guide.en.md) and [support](support.en.md).

This package provides a source-verified generation return adapter for experimental GFPO in the pinned TRL 0.29.1, limited to paths without tool calls or environment masks. It registers automatically when starting through the deployed Torch frontend. If the program imports Jittor first, call `import jittor_trl; jittor_trl.arm()` after importing the Torch frontend and before importing GFPO.
