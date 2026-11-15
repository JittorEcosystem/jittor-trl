# Ascend real-checkpoint L2 validation

[中文](ascend-real-model-validation.md)

The selected configurations passed on **Huawei Ascend 910B3 with CANN 9.1.0**. The reference is native PyTorch with torch_npu on the same physical card, using the same checkpoint and batch as the Jittor Torch compatibility frontend. The comparisons use TRL 0.29.1, FP32, `atol=1e-5` and `rtol=1e-4`. Training cases compare outputs, loss and relevant gradients, including zero, missing and non-finite values.

| Checkpoint | Selected L2 results |
|---|---:|
| Qwen3.5-2B | 22/22 |
| Gemma 4 E2B Instruct | 22/22 |
| SmolVLM2 2.2B Instruct | 22/22 |

The [per-case record](../support/ascend-real-model-l2.json) preserves checkpoint revisions, the tested runtime provenance, and the reported tensor counts. The 66 cells include shared TestPad and data-preparation checks per model, pairwise judge inference, and single-batch trainer comparisons. TestPad ran nine upstream nodes on Ascend. The UltraFeedback case used a shared 20-row CPU fixture.

The trainer comparisons use text batches. NeMo Gym exercises live tool and no-tool trajectories from a frozen Qwen3.5-2B service. Gemma and SmolVLM2 tokenize the same rollout text with their own tokenizers. For Gemma NeMo Gym, 2,969 tensor entries passed with zero backend fallbacks and an identical trajectory digest. Gemma Nash-MD uses last-token scores for generation. Gemma PPO compares gradients of the same loss using disjoint parameter groups to fit a single card.

The evidence was collected across candidate revisions. After the final attention-layout change, NeMo Gym passed again for all three models and Gemma GRPO and GSPO were rerun successfully. The [Ascend core source](https://github.com/osiaex/jittor/tree/05586a44dcb2666dec3594672327bf077bb781dd) packages the tested tree against the recorded `2.0-refactor` base. The default package continues to use its existing dependency profile. Full multi-step trajectories, image and video training, and performance have separate acceptance criteria.
