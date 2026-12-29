# CUDA L4 validation and transfer study for TRL 0.29.1

[中文](cuda-l4-transfer.md) · [57 training configurations](cuda-l4-training.csv)

**The three historical checkpoints passed 66/66 internal checks under selected configurations.** On a fourth checkpoint, LFM2.5-VL-450M, none of 19 training tasks passed the fixed L4 screen. Subsequent task-specific options cleared observed numerical violations. Full L3 trajectories and L4 speedups remain unverified on that checkpoint. This report describes experimental branches and leaves official support records unchanged.

## Measurement

A denotes native PyTorch, B baseline Jittor and C Jittor with the specified options. Speedup divides baseline time by C time. Peak memory divides C by A. Training used FP32 with a frozen backbone and task-specific trainable parameters. Arms ran in separate processes on one GPU with five warmups and ten measured steps. Training acceptance required faster median and total time than A, peak ratio at most 1.05, no backend fallback and independent trajectory checks. The tolerance was `1e-5 + 1e-4 × abs(A)`. Results apply to the measured workloads and timing boundaries.

## Historical matrix

Q denotes Qwen3.5-2B, G Gemma 4 E2B Instruct and S SmolVLM2-2.2B Instruct. Training entries show the minimum recorded A/C median speedup across orders. Evaluation combines generation and judging per batch. Text preparation runs on CPU. Padding reports left and right separately.

| Task | Q | G | S |
|---|---:|---:|---:|
| sft | 1.995 | 1.193 | 1.077 |
| dpo | 5.740 | 2.859 | 1.094 |
| mpo | 4.535 | 2.038 | 1.058 |
| cpo | 4.069 | 1.233 | 1.077 |
| orpo | 4.146 | 1.187 | 1.069 |
| bco | 4.795 | 2.325 | 1.060 |
| kto | 6.293 | 2.563 | 4.927 |
| reward | 1.290 | 1.072 | 1.051 |
| prm | 10.752 | 1.140 | 1.202 |
| grpo | 4.042 | 2.252 | 1.107 |
| gspo | 3.828 | 1.172 | 1.179 |
| rloo | 2.626 | 1.096 | 1.140 |
| online_dpo | 2.644 | 1.118 | 1.111 |
| nash_md | 1.999 | 1.153 | 1.326 |
| xpo | 2.336 | 1.106 | 1.294 |
| ppo | 1.962 | 1.453 | 1.247 |
| gkd | 4.578 | 1.268 | 2.785 |
| openenv | 4.280 | 2.627 | 2.296 |
| nemo_gym | 1.203 | 1.086 | 1.100 |
| evaluation | 1.158 | 1.082 | 1.074 |
| text_preparation | 1.180 | 1.182 | 1.223 |
| cuda_pad | 2.079 / 2.080 | 2.067 / 2.076 | 2.140 / 2.120 |

The CSV separates repeated measurements with spaces. Match the three ratio columns by position. Prefix each option from the first accepted record with `--public-`. Training screens used e92fe65eef for 56 cells and 339b3ec177 for Gemma PPO. These experimental snapshots may be absent from main. In 51 cells B had numerical violations in its full trajectory. The 57 cells used 52 distinct option sets. 56 specified normalization, 51 enabled a fixed parameter roster and 37 selected readout. None used only the two projection flags. Some runs used caching, fixed responses, precomputed reference scores or constrained generation. A speedup cannot be attributed to one operator from this table alone.

## Fourth checkpoint with fixed options

RTX 4090, Transformers 5.9.0, TRL adapter 339b3ec177, Transformers adapter 754dd7b, Jittor ccb54d6. LFM2.5-VL-450M revision fc6221ca597f3315e4f82fc2df606783267b34ba. Text path only, no LoRA. Isolated drivers adapted model recognition, final normalization naming and classification heads. Training used `--public-expansions --public-nonexpanding`, with policy caching disabled for PPO. The A/B/C order was fixed. Small timing differences need rotated repeats.

| Task | A ms | B ms | C ms | A/C | B/C | Peak C/A | Numerics |
|---|---:|---:|---:|---:|---:|---:|---|
|---|---:|---:|---:|---:|---:|---:|---|
| BCO | 23.77 | 51.09 | 51.31 | 0.463 | 0.996 | 1.359 | Outside |
| CPO | 39.95 | 40.39 | 36.33 | 1.099 | 1.112 | 1.485 | Outside |
| DPO | 47.87 | 51.87 | 59.70 | 0.802 | 0.869 | 1.356 | Outside |
| GKD | 41.99 | 33.97 | 42.12 | 0.997 | 0.807 | 1.154 | Outside |
| GRPO | 20.23 | 30.97 | 35.56 | 0.569 | 0.871 | 1.003 | Within screen |
| GSPO | 20.64 | 34.67 | 36.28 | 0.569 | 0.956 | 1.003 | Within screen |
| KTO | 37.78 | 46.14 | 57.89 | 0.653 | 0.797 | 1.359 | Outside |
| MPO | 50.02 | 53.74 | 60.20 | 0.831 | 0.893 | 1.280 | Outside |
| Nash-MD | 114.67 | 131.32 | 171.03 | 0.670 | 0.768 | 1.076 | Outside |
| NeMo-Gym | 430.20 | 454.07 | 456.11 | 0.943 | 0.996 | 1.344 | Outside |
| Online-DPO | 68.84 | 81.50 | 101.16 | 0.681 | 0.806 | 1.352 | Outside |
| OpenEnv | 350.69 | 273.99 | 278.63 | 1.259 | 0.983 | 1.043 | Outside |
| ORPO | 39.97 | 39.95 | 37.29 | 1.072 | 1.071 | 1.485 | Outside |
| PPO | 268.43 | 193.65 | 220.33 | 1.218 | 0.879 | 1.282 | Outside |
| PRM | 17.85 | 21.88 | 26.41 | 0.676 | 0.828 | 0.985 | Within screen |
| RLOO | 70.72 | 93.23 | 110.65 | 0.639 | 0.843 | 1.442 | Outside |
| SFT | 22.57 | 27.02 | 29.94 | 0.754 | 0.902 | 1.328 | Outside |
| XPO | 119.25 | 113.96 | 169.98 | 0.702 | 0.670 | 1.365 | Outside |

- Reward pair 17 had 258 tokens for the preferred answer. A failed the original 256-token bound. All three arms retained all 30 pairs with padding to 264 for a supplementary run. The four screens without observed violations failed speed and lacked complete logits.
- CPU text preparation reached 1.175× with matching tokens and masks on 60 texts. CUDA left/right padding reached 2.101× / 2.034× at 16×200 with equal peak memory. Ten additional matrix padding cases were faster.
- Generation used `--public-readout` alone. All 30 outputs and both judging orders agreed. Generation reached 1.106×. Summing separately measured generation and judging per batch gave 1.028×. Repeatability of that small gain is unknown.
- Four training tasks beat A. Only CPO and ORPO also beat B. Both had numerical violations and peak ratio 1.485. B already outperformed C on PPO and OpenEnv.

## Numerical isolation

1. The first SFT discrepancy appeared at layer 0 RMSNorm (2.38e-7). First-batch logits differed by up to 2.33e-4. On identical inputs all 45 normalization layers differed, while 92 linear maps and 10 short convolution kernels matched bitwise. Substituting only normalization outputs cleared 93,996 first-batch violations. Calling the model formula directly around Jtorch fused dispatch also restored the first-batch reference hash.
2. Adding only `--public-scaled` cleared 233,087 SFT violations across three batches. Recorded logits passed on all 15 affected tasks. Eleven passed every measured numerical check. PPO additionally used `--public-stable-entropy` to sum negative probability-weighted log probabilities and avoid subtracting close values. The entropy discrepancy cleared.
3. Changing the scale-gradient reduction alone left failures in Nash MD, OpenEnv and NeMo Gym. Adding `--public-readout` to the scaled configuration cleared all three. On Nash MD step zero, head inputs, outputs and incoming gradients matched bitwise. The head input gradient differed by up to 4.75e-7. Normalized values near 29 on channel 1009 amplified differences to about 1.55e-5 in the accumulated parameter gradient. Both environments also had forward differences. The vendor algorithm ID is unknown. Reference injection was diagnostic only. Independent runs without injection supplied the passing measurements.

## Performance and memory

Synchronized SFT stage medians in ms are diagnostic. Do not add them to estimate end-to-end latency.

| Path | Backbone | Loss and metrics | Backward |
|---|---:|---:|---:|
| PyTorch | 12.49 | 1.54 | 2.09 |
| Base Jittor | 14.65 | 2.41 | 1.95 |
| TRL extension only | 13.26 | 0.52 | 1.88 |
| Extension + expanding | 17.46 | 0.56 | 1.95 |
| Extension + nonexpanding | 16.18 | 0.54 | 1.89 |
| Extension + both | 18.74 | 0.54 | 1.92 |

- Forward replays in both orders produced identical hashes across variants. The original took about 15.9 ms, binding the original forward per instance 18.0–18.2 ms, reshaping and calling batched multiplication directly 19.6–20.0 ms and the complete checked and cached path 21.5–21.7 ms. Eligibility alone did not predict speedup.
- With a fixed topology and trainable roster, gradient norm and clearing fell from about 5.48 to 0.13 ms combined. A separate whole-step SFT run took 32.93 ms with the blind settings, 22.50 ms with normalization and roster options and 21.34 ms for A.
- On the same card A peaked at 2114 MiB and B at 2841 MiB. Normalization, roster and scale-gradient options reduced this to 2555 MiB. Disabling gradient recording inside frozen blocks reached 1969 MiB but reintroduced numerical violations. The first difference arose at the input projection before layer 0 convolution. Restoring gradient recording only for linear maps with weights still frozen restored the first-batch reference hash. The original blind run did not enable frozen blocks.

## Recommendations and acceptance criteria

1. **Jittor Core / Jtorch**. Reproduce fused versus explicit RMSNorm, Linear under both gradient modes and readout backward under different layouts. Trace dispatch and accumulation order while preserving tolerances. There is insufficient evidence to blame a particular CUDA library.
2. **jittor-transformers**. Follow eligibility checks in `_linear.py`, `_blocks.py` and `_readout.py` with measured comparisons of outputs, gradients, peak memory and total time. Cache choices by device, precision, layout and shape. Invalidate on change and retain the original path on unstable gains.
3. **jittor-trl**. Record selection and fallback reasons in `training.py` and `ppo_rows.py`. Reuse rosters only under stable topology and trainability. Measure individual options and interactions, especially freezing with projections.
4. **Validation**. Repeat full trajectories at a pinned revision through one public entry point with rotated A/B/C orders. Include unseen models, irregular lengths, varied batches, precisions and devices. Report defaults separately from individually selected results. This report contains aggregates and diagnostics only. Raw trajectories and automatic selection code are outside its scope.
