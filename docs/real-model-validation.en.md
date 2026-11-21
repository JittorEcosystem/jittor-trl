# Experimental real-model validation for TRL 0.29.1

[中文](real-model-validation.md)

For the Ascend 910B3 and CANN 9.1.0 runs, see [Ascend L2 validation](ascend-real-model-validation.en.md).

This profile uses Transformers **5.9.0**, native PyTorch **2.8.0+cu128** and the Jittor Torch compatibility frontend on RTX 4090. The default package profile in [compatibility.json](../compatibility.json) pins Transformers 4.56.2. Shared CUDA and Torch operator fixes belong to [the companion Jittor PR](https://github.com/Jittor/jittor/pull/18125) or a separate operator change. Several experimental runs also require local Jittor or Transformers adapter candidates.

## Observed coverage

On 2026-11-16 all **66/66** representative cells passed. This includes 57 real-model single-step training configurations and nine workflow cells. P marks a passing training configuration, including isolated candidates. W marks a passing workflow. Unit-test evidence is shared across models.

| Task | Qwen3.5-2B | Gemma 4 E2B Instruct | SmolVLM2-2.2B Instruct |
|---|---|---|---|
| Unit tests | W | W | W |
| Supervised fine-tuning (SFT) | P | P | P |
| DPO | P | P | P |
| GRPO | P | P | P |
| Reward modeling | P | P | P |
| PPO | P | P | P |
| GKD | P | P | P |
| Dataset preparation | W | W | W |
| KTO | P | P | P |
| RLOO | P | P | P |
| Online DPO | P | P | P |
| GSPO | P | P | P |
| PRM | P | P | P |
| BCO | P | P | P |
| CPO | P | P | P |
| ORPO | P | P | P |
| MPO | P | P | P |
| Nash-MD | P | P | P |
| XPO | P | P | P |
| Model output evaluation | W | W | W |
| OpenEnv | P | P | P |
| NeMo Gym | P | P | P |

Paired training uses identical initial tensor values and inputs on the same physical GPU, FP32 with TF32 disabled, and `atol=1e-5`, `rtol=1e-4`. The JSON below covers the six closing configurations. The generated [support matrix](support.en.md) tracks results accepted by the repository evidence importer.

| Fixture | Slurm job | GPUs per node | Comparison |
|---|---:|---:|---|
| Gemma image SFT | 186973 | 1 | [gemma-sft.json](evidence/trl-l2-20261116/gemma-sft.json) |
| Qwen OpenEnv | 186986 | 1 | [qwen-openenv.json](evidence/trl-l2-20261116/qwen-openenv.json) |
| Qwen image DPO | 186989 | 1 | [qwen-dpo.json](evidence/trl-l2-20261116/qwen-dpo.json) |
| Qwen image MPO | 186989 | 1 | [qwen-mpo.json](evidence/trl-l2-20261116/qwen-mpo.json) |
| Gemma NeMo Gym | 187001 | 2 | [gemma-nemo.json](evidence/trl-l2-20261116/gemma-nemo.json) |
| Qwen NeMo Gym | 187004 | 2 | [qwen-nemo.json](evidence/trl-l2-20261116/qwen-nemo.json) |

All jobs used one node. NeMo jobs used one GPU for frozen tool-policy inference and one GPU for paired training. The [Jittor core commit used as the source snapshot](https://github.com/osiaex/jittor/commit/da5686d27c19dd609a233b9a5153ceda5ba928b9) contains the tracked core compatibility changes from the experimental worktree. Isolated Qwen projection and recurrent accumulation candidates and Gemma memory workarounds still require a documented integration path. The default runtime pin is unchanged.

## Reproduce the included cases

Use separate native and Jittor environments with the experimental versions above, the TRL 0.29.1 payload locked by this repository, and local checkpoint directories. In the candidate environment, enable the Torch shim and install the Jittor Transformers adapter for the experimental runtime. Make this checkout importable as `jittor_trl` in the candidate environment. For the CUDA comparison, give the two runs the same physical card and run them sequentially.

The CPU command checks the official UltraFeedback transformation and the three tokenizers on 20 synthetic rows. The CUDA commands reproduce SmolVLM2's text reward-modeling and process-reward fixtures. Only the classification head is trainable. The comparator checks initial tensors, inputs, logits, loss and gradients. The remaining reported GPU cases use separate experimental harnesses or runtime candidates.

```bash
# From the repository root. Activate the two prepared environments by choosing their interpreters.
TORCH_PY=/path/to/native/bin/python
JITTOR_PY=/path/to/candidate/bin/python
QWEN=/path/to/Qwen3.5-2B
GEMMA=/path/to/gemma-4-E2B-it
SMOL=/path/to/SmolVLM2-2.2B-Instruct
OUT=$(mktemp -d)

"$TORCH_PY" -B tools/real_model_data.py native "$QWEN" "$GEMMA" "$SMOL" "$OUT/data-native.json"
"$JITTOR_PY" -B tools/real_model_data.py jittor "$QWEN" "$GEMMA" "$SMOL" "$OUT/data-jittor.json"
"$TORCH_PY" -B tools/real_model_data.py compare "$OUT/data-native.json" "$OUT/data-jittor.json"

for task in reward prm; do
    mkdir -p "$OUT/$task/native" "$OUT/$task/jittor"
    CUDA_VISIBLE_DEVICES=0 "$TORCH_PY" -B tools/real_model_classification.py native "$task" "$SMOL" "$OUT/$task/native/step.npz"
    CUDA_VISIBLE_DEVICES=0 "$JITTOR_PY" -B tools/real_model_classification.py jittor "$task" "$SMOL" "$OUT/$task/jittor/step.npz"
    "$TORCH_PY" -B tools/real_model_classification.py compare "$task" "$OUT/$task/native/step.npz" "$OUT/$task/jittor/step.npz"
done
```
