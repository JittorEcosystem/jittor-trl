# Experimental real-model validation for TRL 0.29.1

[中文](real-model-validation.md)

For the Ascend 910B3 and CANN 9.1.0 runs, see [Ascend L2 validation](ascend-real-model-validation.en.md) and [Ascend L3 training validation](ascend-real-model-l3.en.md).

This profile uses Transformers **5.9.0**, native PyTorch **2.8.0+cu128** and the Jittor Torch compatibility frontend on RTX 4090. The default package profile in [compatibility.json](../compatibility.json) pins Transformers 4.56.2. Shared CUDA and Torch operator fixes belong to [the companion Jittor PR](https://github.com/Jittor/jittor/pull/18125) or a separate operator change. Several experimental runs also require local Jittor or Transformers adapter candidates.

## Observed coverage

- **B** — the selected training configuration met the FP32 single-step numerical threshold on the experimental baseline.
- **C** — the selected configuration met the threshold with an isolated runtime candidate.
- **W** — the selected workflow passed. Unit-test evidence is shared across models.
- **—** — the selected configuration still has outstanding checks.

| Task | Qwen3.5-2B | Gemma 4 E2B Instruct | SmolVLM2-2.2B Instruct |
|---|---|---|---|
| Unit tests | W | W | W |
| Supervised fine-tuning (SFT) | — | — | — |
| DPO | — | — | — |
| GRPO | — | B | C |
| Reward modeling | C | — | B |
| PPO | — | C | C |
| GKD | — | — | C |
| Dataset preparation | W | W | W |
| KTO | — | — | C |
| RLOO | B | C | C |
| Online DPO | B | B | C |
| GSPO | — | C | C |
| PRM | B | B | B |
| BCO | — | — | C |
| CPO | — | — | C |
| ORPO | — | — | C |
| MPO | — | — | — |
| Nash-MD | B | — | C |
| XPO | B | — | C |
| Model output evaluation | W | W | W |
| OpenEnv | — | — | C |
| NeMo Gym | — | — | C |

The matrix contains 37 passing cells and 29 outstanding cells. The 28 passing training cells comprise 10 baseline and 18 isolated-candidate runs. This matrix is experimental evidence and is separate from the generated [support matrix](support.en.md). Multi-step trajectories, performance, and other devices remain separate validation work.

Training comparisons use the same fixed fixture and physical GPU, FP32 with TF32 disabled, and `atol=1e-5`, `rtol=1e-4`. Examples include short arithmetic preference pairs, generated color-square images, fixed rewards or constrained rollouts, the live Catch environment, and a live weather-tool workflow. For SmolVLM2 PPO the corrected K layouts gave bitwise equality of generation, policy, and reference logits. SmolVLM2 OpenEnv and NeMo Gym passed both trajectory and training comparisons. Image SFT, DPO and MPO remain open for SmolVLM2.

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
