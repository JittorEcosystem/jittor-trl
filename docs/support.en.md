# Feature and hardware support

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Host: 53 passed, 0 skipped. Controlled fixtures, package/import boundaries and tool negative tests only; no numerical or device acceptance.

Official candidate records: 0; recorded node executions: 0. Counts retain each record’s original scope, not L2/L3 acceptance.

Native reference only: 9 official nodes passed; this does not grant candidate support.

Run `python tools/run_host_tests.py`; use [testing and reproduction commands](testing.en.md) for official executions and their limits.

## Acceptance criteria and status meanings

**Unverified** means matching evidence is absent or does not reach the required depth; it does not mean unsupported. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim). These definitions do not add achieved levels or new stored statuses.

| Depth | Required evidence |
|---|---|
| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |
| L1: execution | The actual official API completes without errors on the claimed device. Import/collection alone is insufficient; successful execution does not establish numerical agreement. |
| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare TRL forward outputs, logits, log-probabilities, rewards and loss as applicable. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |
| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |
| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |

**Device placement and zero fallback are mandatory at every applicable level**, not a final badge. Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. A parent-process device probe cannot prove every node or subprocess placement. Host-only checks cannot claim any device level.

`bounded_pass` means only the recorded nodes passed their official assertions. It is not automatically L2/L3, full model-family coverage or support for every configuration. Existing evidence keeps its original scope; the criteria above do not upgrade past results.

## Support matrix

Unit tests are one aggregate item; follow the link for nodes and execution scope. Selected passing nodes mean partial coverage, not a full-suite pass. Examples are grouped by task directory. Flat trainer scripts are grouped by training task, with model/environment variants retained in the source records.

Example tasks are accepted against representative configurations selected before execution, not every script in the directory. Record the script, model, precision and chip. Unselected or hardware-unavailable configurations remain unverified and do not block acceptance of the selected configuration. Partial describes coverage, not failure of the representative configuration; results do not extend to other models or chips.

| Item | CPU | CUDA | ROCm | Ascend |
|---|---|---|---|---|
| [Unit tests](testing.en.md) | Unverified | Unverified | Unverified | Unverified |
| [bco](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/bco.py) | Unverified | Unverified | Unverified | Unverified |
| [cpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/cpo.py) | Unverified | Unverified | Unverified | Unverified |
| [dpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/dpo.py) | Unverified | Unverified | Unverified | Unverified |
| [env](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/env.py) | Unverified | Unverified | Unverified | Unverified |
| [examples/datasets](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/datasets) | Unverified | Unverified | Unverified | Unverified |
| [examples/scripts/evals](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/evals) | Unverified | Unverified | Unverified | Unverified |
| [examples/scripts/nemo_gym](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nemo_gym) | Unverified | Unverified | Unverified | Unverified |
| [examples/scripts/openenv](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/openenv) | Unverified | Unverified | Unverified | Unverified |
| [examples/scripts/ppo](https://github.com/huggingface/trl/tree/617406a4e69551c115c145114497999618d24f3c/examples/scripts/ppo) | Unverified | Unverified | Unverified | Unverified |
| [gkd](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gkd.py) | Unverified | Unverified | Unverified | Unverified |
| [grpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/grpo.py) | Unverified | Unverified | Unverified | Unverified |
| [gspo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/gspo.py) | Unverified | Unverified | Unverified | Unverified |
| [kto](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/kto.py) | Unverified | Unverified | Unverified | Unverified |
| [mpo_vlm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/mpo_vlm.py) | Unverified | Unverified | Unverified | Unverified |
| [nash_md](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/nash_md.py) | Unverified | Unverified | Unverified | Unverified |
| [online_dpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/online_dpo.py) | Unverified | Unverified | Unverified | Unverified |
| [orpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/orpo.py) | Unverified | Unverified | Unverified | Unverified |
| [prm](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/prm.py) | Unverified | Unverified | Unverified | Unverified |
| [reward](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/reward.py) | Unverified | Unverified | Unverified | Unverified |
| [rloo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/rloo.py) | Unverified | Unverified | Unverified | Unverified |
| [sft](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/sft.py) | Unverified | Unverified | Unverified | Unverified |
| [vllm_serve](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/trl/scripts/vllm_serve.py) | Unverified | Unverified | Unverified | Unverified |
| [xpo](https://github.com/huggingface/trl/blob/617406a4e69551c115c145114497999618d24f3c/examples/scripts/xpo.py) | Unverified | Unverified | Unverified | Unverified |

Run the original targets using [testing instructions](testing.en.md). These are execution targets, not a whole-library support percentage.
