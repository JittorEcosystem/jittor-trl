"""Compare three FP32 Gemma 4 image-preference steps on one CUDA device."""
import argparse
from contextlib import nullcontext
from copy import copy
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from real_model_classification import model_fingerprints, verify_transformers
from upstream_inventory import ROOT
from _runtime import outside_output


ATOL = 1e-5
RTOL = 1e-4
STEPS = 3
PROJECTION = "model.embed_vision.embedding_projection.weight"
DPO_SOURCE = "trl/trainer/dpo_trainer.py"
POSITION_COMMIT = "0ceb18eaef59c98740ffe74601eb80e99fad64c3"


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def verify_sources(args):
    verify_transformers()
    versions = {name: metadata.version(name) for name in
                ("trl", "transformers", "accelerate", "datasets", "numpy")}
    if versions["trl"] != "0.29.1" or versions["transformers"] != "5.9.0":
        raise RuntimeError(f"unexpected companion versions: {versions}")
    source_root = args.trl_source.resolve()
    origin = Path(util.find_spec("trl").origin).resolve()
    if origin != source_root / "trl/__init__.py":
        raise RuntimeError(f"TRL import is outside the source profile: {origin}")
    lock = json.loads((ROOT / "upstream/lock.json").read_text())
    commit = subprocess.check_output(
        ("git", "-C", str(source_root), "rev-parse", "HEAD"), text=True
    ).strip()
    if commit != args.trl_commit:
        raise RuntimeError("TRL checkout does not match the requested commit")
    if subprocess.check_output(
        ("git", "-C", str(source_root), "status", "--porcelain"), text=True
    ):
        raise RuntimeError("TRL checkout has uncommitted files")
    def source(revision):
        return subprocess.check_output(
            ("git", "-C", str(source_root), "show", f"{revision}:{DPO_SOURCE}")
        )

    base = source(lock["commit"])
    anchor = b'            "pixel_values",\n            "pixel_attention_mask",'
    with_positions = b'            "pixel_values",\n            "image_position_ids",\n            "pixel_attention_mask",'
    position_source = source(POSITION_COMMIT)
    if (hashlib.sha256(base).hexdigest() != lock["files"][DPO_SOURCE]
            or base.count(anchor) != 2
            or position_source != base.replace(anchor, with_positions)
            or subprocess.call(
                ("git", "-C", str(source_root), "merge-base", "--is-ancestor", POSITION_COMMIT, commit)
            ) != 0):
        raise RuntimeError("expected the TRL 0.29.1 two-path image-position backport")
    patched_digest = hashlib.sha256(source(commit)).hexdigest()
    expected = {name: digest for name, digest in lock["files"].items() if name.startswith("trl/")}
    expected[DPO_SOURCE] = patched_digest
    for name, digest in expected.items():
        if sha256(source_root / name) != digest:
            raise RuntimeError(f"TRL source differs from the declared profile: {name}")
    return {"versions": versions, "trl_source_commit": commit, "dpo_source_sha256": patched_digest}


class Capture:
    def __init__(self, torch, jt):
        self.torch = torch
        self.jt = jt
        self.arrays = {}
        self.inputs = {}
        self.roles = []
        self.pixels = []
        self.physical = 0

    def host_array(self, key, tensor):
        if tensor.device.type != "cuda":
            raise RuntimeError(f"non-CUDA tensor: {key} ({tensor.device})")
        if self.jt is not None:
            native = getattr(tensor, "_var", tensor)
            native.sync()
            if native.location() != "device" or self.jt.core.dispatch_context([native])[0] != "cuda":
                raise RuntimeError(f"non-CUDA physical placement: {key}")
        self.physical += 1
        return tensor.detach().cpu().numpy()

    def snapshot(self, key, tensor):
        if key in self.arrays:
            raise RuntimeError(f"duplicate trajectory observation: {key}")
        array = self.host_array(key, tensor)
        if array.dtype != np.float32 or not np.isfinite(array).all():
            raise RuntimeError(f"expected a finite FP32 tensor: {key}")
        self.arrays[key] = array.copy()

    def input(self, key, tensor):
        array = self.host_array(key, tensor)
        self.inputs[key] = {
            "shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest(),
        }

    def policy_key(self):
        return f"policy.{self.roles.count('policy') - 1}"

    def before_forward(self, module, args, kwargs):
        role = "policy" if self.torch.is_grad_enabled() else "reference"
        self.roles.append(role)
        prefix = self.policy_key() if role == "policy" else role
        for key in ("input_ids", "attention_mask", "pixel_values", "image_position_ids", "mm_token_type_ids"):
            self.input(prefix + "." + key, kwargs[key])
        if role == "policy":
            leaf = kwargs["pixel_values"].detach().requires_grad_(True)
            leaf.retain_grad()
            self.pixels.append(leaf)
            return args, {**kwargs, "pixel_values": leaf}

    def observe(self, target):
        # Native PyTorch can share hook lists across a shallow copy. Jittor's
        # frontend can keep separate lists. In both cases only the hook owned
        # by the actual model invocation may record it.
        def before(module, args, kwargs):
            if module is target:
                return self.before_forward(module, args, kwargs)
            return None

        def after(module, args, outputs):
            if module is target:
                self.after_forward(module, args, outputs)

        return [target.register_forward_pre_hook(before, with_kwargs=True),
                target.register_forward_hook(after)]

    def after_forward(self, module, args, output):
        prefix = self.policy_key() if self.roles[-1] == "policy" else "reference"
        self.snapshot(prefix + ".logits", output.logits)


def recipe(torch, jt, processor, make_collator):
    from PIL import Image

    processor.image_processor.max_soft_tokens = 70
    processor.image_processor.do_resize = False
    image = np.zeros((96, 96, 3), dtype=np.uint8)
    image[24:72, 24:72, 0] = 255
    example = {
        "images": [Image.fromarray(image)],
        "prompt": [{"role": "user", "content": "What color is the square?"}],
        "chosen": [{"role": "assistant", "content": "The square is red."}],
        "rejected": [{"role": "assistant", "content": "The square is green."}],
    }
    collate = make_collator(processor=processor)

    def compact_collator(examples):
        with jt.flag_scope(use_cuda=0) if jt is not None else nullcontext():
            result = collate(examples)
            xy = result["image_position_ids"].cpu().numpy()
            if xy.shape != (2, 630, 2) or (xy[:, :36] < 0).any() or (xy[:, 36:] != -1).any():
                raise RuntimeError("the Gemma image fixture no longer has the expected padding")
            for key in ("pixel_values", "image_position_ids"):
                compact = result[key][:, :36].contiguous()
                if not isinstance(compact, torch.Tensor):
                    compact = torch.tensor(compact.cpu().numpy().copy())
                result[key] = compact
            for key in ("ref_chosen_logps", "ref_rejected_logps"):
                if key in examples[0]:
                    result[key] = torch.tensor([example[key] for example in examples], dtype=torch.float32)
        return result

    return example, compact_collator


def write_json(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=2) + "\n")


def record_progress(out, stage):
    print(stage, flush=True)
    (out / "stage.txt").write_text(stage + "\n")


def initialize_positions_on_cuda(torch, model):
    """Rebuild generated positions independently on the comparison device."""
    audio = model.model.audio_tower.rel_pos_enc
    text = model.model.language_model.rotary_emb
    for module in (audio, text):
        if next(module.parameters(), None) is not None or not module._non_persistent_buffers_set:
            raise RuntimeError("expected a Gemma module with only generated position buffers")
    with torch.no_grad(), torch.device("cuda"):
        model._init_weights(audio)
        model._init_weights(text)


def train(args, torch, jt, identity):
    from datasets import Dataset
    from transformers import AutoModelForImageTextToText, AutoProcessor, TrainerCallback
    from trl import DPOConfig, DPOTrainer
    from trl.trainer.dpo_trainer import DataCollatorForVisionPreference

    torch.set_num_threads(2)
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = args.output
    record_progress(output, "source-verified")
    processor = AutoProcessor.from_pretrained(args.checkpoint, local_files_only=True, trust_remote_code=False)
    example, collator = recipe(torch, jt, processor, DataCollatorForVisionPreference)
    record_progress(output, "processor-ready")
    model, loading = AutoModelForImageTextToText.from_pretrained(
        args.checkpoint, dtype=torch.float32, local_files_only=True, trust_remote_code=False,
        attn_implementation="eager", output_loading_info=True,
    )
    if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"checkpoint load differs: {loading}")
    model.to("cuda").requires_grad_(False)
    model.config.use_cache = False
    selected = dict(model.named_parameters())[PROJECTION]
    selected.requires_grad_(True)
    record_progress(output, "model-loaded")
    initialize_positions_on_cuda(torch, model)
    identity["generated_positions_device"] = "cuda"
    initial = model_fingerprints(model)
    write_json(output / "initial.json", initial)
    record_progress(output, "initial-recorded")

    # The reference uses the initial weights only and computes its scores before
    # step zero, so the two model objects can share the checkpoint allocation.
    reference = copy(model).eval()
    assert reference is not model
    assert all(x is y for x, y in zip(model.parameters(), reference.parameters(), strict=True))
    capture = Capture(torch, jt)
    handles = capture.observe(model) + capture.observe(reference)

    class ObservedTrainer(DPOTrainer):
        def compute_ref_log_probs(self, inputs):
            capture.input("reference.completion_mask", inputs["completion_mask"])
            return super().compute_ref_log_probs(inputs)

        def _compute_loss(self, model, inputs, return_outputs):
            next_step = f"policy.{capture.roles.count('policy')}"
            capture.input(next_step + ".completion_mask", inputs["completion_mask"])
            loss = super()._compute_loss(model, inputs, return_outputs)
            if return_outputs or capture.policy_key() != next_step:
                raise RuntimeError("unexpected policy loss invocation")
            capture.snapshot(next_step + ".loss", loss)
            return loss

    class ObservedStep(TrainerCallback):
        def on_pre_optimizer_step(self, config, progress, control, **kwargs):
            key = capture.policy_key()
            if len(capture.pixels) != progress.global_step + 1:
                raise RuntimeError("missing pixel leaf for optimizer step")
            if any(param is not selected and (param.requires_grad or param.grad is not None)
                   for param in model.parameters()):
                raise RuntimeError("a frozen parameter received a gradient")
            for label, value in (("projection_grad", selected.grad), ("pixel_grad", capture.pixels[-1].grad)):
                if value is None:
                    raise RuntimeError(f"missing {label}")
                capture.snapshot(key + "." + label, value)
                if not np.any(capture.arrays[key + "." + label]):
                    raise RuntimeError(f"zero {label}")

        def on_step_begin(self, config, progress, control, **kwargs):
            prefix = f"policy.{progress.global_step}"
            capture.snapshot(prefix + ".before", selected)
            capture.arrays[prefix + ".lr"] = np.asarray(kwargs["optimizer"].param_groups[0]["lr"], dtype=np.float32)

        def on_optimizer_step(self, config, progress, control, **kwargs):
            optimizer = getattr(kwargs["optimizer"], "optimizer", kwargs["optimizer"])
            key = capture.policy_key()
            capture.snapshot(key + ".updated", selected)
            capture.snapshot(key + ".momentum", optimizer.state[selected]["momentum_buffer"])
            if np.array_equal(capture.arrays[key + ".updated"], capture.arrays[key + ".before"]):
                raise RuntimeError("optimization did not update the vision projection")
            record_progress(output, f"step-{progress.global_step + 1}-updated")

    mpo = args.task == "mpo"
    config = DPOConfig(
        output_dir=str(output / "trainer"), max_steps=STEPS, per_device_train_batch_size=1,
        gradient_accumulation_steps=1, bf16=False, fp16=False, gradient_checkpointing=False,
        precompute_ref_log_probs=True, disable_dropout=True, dataloader_num_workers=0,
        remove_unused_columns=False, max_length=256, max_grad_norm=0.0, save_strategy="no",
        report_to="none", disable_tqdm=True, logging_steps=1, learning_rate=0.001,
        lr_scheduler_type="constant", seed=17,
        loss_type=["sigmoid", "bco_pair", "sft"] if mpo else ["sigmoid"],
        loss_weights=[0.8, 0.2, 1.0] if mpo else None,
    )
    try:
        trainer = ObservedTrainer(
            model=model, ref_model=reference, args=config, train_dataset=Dataset.from_list([example]),
            processing_class=processor, data_collator=collator, callbacks=[ObservedStep()],
            optimizers=(torch.optim.SGD([selected], lr=0.001, momentum=0.9), None),
        )
        if capture.roles != ["reference"]:
            raise RuntimeError(f"reference was not precomputed once: {capture.roles}")
        for key in ("ref_chosen_logps", "ref_rejected_logps"):
            capture.arrays[key] = np.asarray(trainer.train_dataset[0][key], dtype=np.float32)
        record_progress(output, "reference-ready")
        from paired_dpo import paired_dpo
        from gemma_position import frozen_image_positions
        with (
            paired_dpo() if jt is not None else nullcontext() as digest,
            frozen_image_positions(torch, model) if jt is not None else nullcontext() as position_digest,
        ):
            if position_digest:
                identity["position_lookup_sha256"] = position_digest
            if digest:
                identity["paired_dpo_sha256"] = digest
            outcome = trainer.train()
    finally:
        for handle in handles:
            handle.remove()

    if trainer.state.global_step != STEPS or capture.roles != ["reference"] + ["policy"] * STEPS:
        raise RuntimeError("incomplete vision training trajectory")
    terminal = model_fingerprints(model)
    changed = sorted(key for key in initial if initial[key] != terminal[key])
    if changed != ["parameter." + PROJECTION]:
        raise RuntimeError(f"unexpected state changes after training: {changed}")
    capture.arrays["train_loss"] = np.float32(outcome.training_loss)
    if jt is not None:
        identity["fallback_after"] = jt.core.backend_fallback_count()
        if identity["fallback_after"] != identity["fallback_before"]:
            raise RuntimeError("backend fallback during the candidate trajectory")
    np.savez(output / "trajectory.npz", **capture.arrays)
    write_json(output / "result.json", {
        **identity, "task": args.task, "steps": STEPS, "inputs": capture.inputs,
        "physical_checks": capture.physical, "trainer_class": DPOTrainer.__module__ + "." + DPOTrainer.__qualname__,
        "checkpoint_config_sha256": sha256(args.checkpoint / "config.json"),
        "trajectory_sha256": sha256(output / "trajectory.npz"),
    })
    record_progress(output, "complete")


def capture(args):
    args.output = outside_output(args.output)
    args.output.mkdir(exist_ok=False)
    record_progress(args.output, "verify-profile")
    identity = verify_sources(args)
    jt = None
    if args.backend == "jittor":
        import jittor as jt
        from jittor.compat.module_patcher import install_module_patches
        from jittor.compat.torch.publication import namespace_owner
        import jittor_trl

    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("this profile requires exactly one GPU")
    identity.update(backend=args.backend, torch_version=str(torch.__version__),
                    hardware=torch.cuda.get_device_name(0), allocation=os.environ.get("SLURM_JOB_ID"))
    if jt is None:
        if not hasattr(torch, "_C") or "jittor" in sys.modules:
            raise RuntimeError("the oracle must import independent PyTorch")
        torch.cuda.set_per_process_memory_fraction(0.94)
        train(args, torch, jt, identity)
        return

    if namespace_owner(torch) is not jt:
        raise RuntimeError("candidate must use the Jittor Torch frontend")
    if not args.core_source or not args.core_commit or not Path(jt.__file__).is_relative_to(args.core_source / "python"):
        raise RuntimeError("candidate import does not match its framework source profile")
    command = ("git", "-C", str(args.core_source))
    if subprocess.check_output((*command, "rev-parse", "HEAD"), text=True).strip() != args.core_commit:
        raise RuntimeError("unexpected Jittor source commit")
    if subprocess.check_output((*command, "status", "--porcelain")):
        raise RuntimeError("candidate framework worktree has uncommitted files")
    if not args.transformers_adapter_source or not args.transformers_adapter_commit:
        raise RuntimeError("candidate requires a jittor-transformers source profile")
    adapter_source = args.transformers_adapter_source.resolve()
    adapter_command = ("git", "-C", str(adapter_source))
    if subprocess.check_output(
            (*adapter_command, "rev-parse", "HEAD"), text=True).strip() != args.transformers_adapter_commit:
        raise RuntimeError("unexpected jittor-transformers source commit")
    if subprocess.check_output((*adapter_command, "status", "--porcelain")):
        raise RuntimeError("jittor-transformers source worktree has uncommitted files")
    direct = json.loads(
        metadata.distribution("jittor-transformers").read_text("direct_url.json") or "{}"
    )
    if direct.get("url") != adapter_source.as_uri():
        raise RuntimeError("installed jittor-transformers does not match its source profile")
    if not Path(jittor_trl.__file__).is_relative_to(ROOT / "jittor_trl"):
        raise RuntimeError("candidate imports the wrong jittor-trl adapter")
    identity["framework_source_commit"] = args.core_commit
    identity["transformers_adapter_source_commit"] = args.transformers_adapter_commit
    jittor_trl.arm()
    if not install_module_patches(expected_entry_points=("jittor_trl", "jittor_transformers")).ok:
        raise RuntimeError("real-model adapters could not be activated")
    import jittor_transformers
    installed_adapter = Path(jittor_transformers.__file__).resolve().parent
    for relative in ("__init__.py", "adapter.py", "transformers_gemma4.py"):
        installed = installed_adapter / relative
        source_file = adapter_source / "jittor_transformers" / relative
        if (not installed.is_file() or not source_file.is_file()
                or sha256(installed) != sha256(source_file)):
            raise RuntimeError(f"installed jittor-transformers differs: {relative}")
    with jt.runtime.scope(use_cuda=1, backend_fallback="error"), jt.flag_scope(use_parallel_op_compiler=3):
        identity["fallback_before"] = jt.core.backend_fallback_count()
        train(args, torch, jt, identity)


def different_keys(left, right):
    return [key for key in sorted(left.keys() | right.keys()) if left.get(key) != right.get(key)]


def required_observations():
    metrics = {"reference.logits", "ref_chosen_logps", "ref_rejected_logps", "train_loss"}
    inputs = set()
    prefixes = ["reference"] + [f"policy.{step}" for step in range(STEPS)]
    for prefix in prefixes:
        inputs.update(f"{prefix}.{field}" for field in (
            "input_ids", "attention_mask", "pixel_values", "image_position_ids", "mm_token_type_ids", "completion_mask"
        ))
    for prefix in prefixes[1:]:
        metrics.update(f"{prefix}.{field}" for field in (
            "logits", "loss", "pixel_grad", "projection_grad", "before", "updated", "momentum", "lr"
        ))
    return metrics, inputs


def compare(args):
    paths = (args.reference, args.candidate)
    left, right = (json.loads((path / "result.json").read_text()) for path in paths)
    if (left["backend"], right["backend"]) != ("native", "jittor"):
        raise RuntimeError("expected independent PyTorch and Jittor captures")
    for name in ("versions", "hardware", "task", "trl_source_commit", "steps", "checkpoint_config_sha256",
                 "dpo_source_sha256", "trainer_class", "generated_positions_device"):
        if left[name] != right[name]:
            raise RuntimeError(f"trajectory profile differs: {name}")
    allocations = (left.get("allocation"), right.get("allocation"))
    if left["steps"] != STEPS or not all(allocations) or left["generated_positions_device"] != "cuda":
        raise RuntimeError("expected three CUDA steps from Slurm allocations")
    same_allocation = allocations[0] == allocations[1]
    if not same_allocation and not args.allow_distinct_allocations:
        raise RuntimeError("trajectory profile differs: allocation")
    if (right["physical_checks"] <= 0 or right.get("fallback_before") is None
            or right.get("fallback_after") != right["fallback_before"]):
        raise RuntimeError("candidate lacks physical CUDA and zero-fallback evidence")
    if not right.get("transformers_adapter_source_commit"):
        raise RuntimeError("candidate lacks a jittor-transformers source identity")
    required_metrics, required_inputs = required_observations()
    for path, record in zip(paths, (left, right), strict=True):
        if required_inputs != record["inputs"].keys():
            raise RuntimeError("required training input observations are missing")
        if sha256(path / "trajectory.npz") != record["trajectory_sha256"]:
            raise RuntimeError("trajectory data digest differs")
    a_state, b_state = (json.loads((path / "initial.json").read_text()) for path in paths)
    if not a_state or not b_state:
        raise RuntimeError("missing initial-state observations")
    states = different_keys(a_state, b_state)
    inputs = different_keys(left["inputs"], right["inputs"])
    metrics = {}
    with np.load(paths[0] / "trajectory.npz", allow_pickle=False) as a, np.load(paths[1] / "trajectory.npz", allow_pickle=False) as b:
        if set(a.files) != required_metrics or set(b.files) != required_metrics:
            raise RuntimeError("trajectory inventory is incomplete or unexpected")
        for key in a.files:
            x, y = a[key], b[key]
            if (not x.size or x.shape != y.shape or x.dtype != np.float32 or y.dtype != np.float32
                    or not np.isfinite(x).all() or not np.isfinite(y).all()):
                raise RuntimeError(f"invalid tensor comparison: {key}")
            delta = np.abs(x - y)
            metrics[key] = {
                "n": x.size, "max_abs": float(delta.max(initial=0)),
                "different": int(np.count_nonzero(delta)),
                "outside": int(np.count_nonzero(delta > ATOL + RTOL * np.abs(x))),
            }
    passed = not (states or inputs or any(metric["outside"] for metric in metrics.values()))
    write_json(outside_output(args.output), {
        "status": "passed" if passed else "failed", "task": left["task"], "steps": left["steps"],
        "atol": ATOL, "rtol": RTOL, "reference": left, "candidate": right,
        "same_allocation": same_allocation,
        "initial_tensors": len(a_state), "state_mismatches": states, "input_mismatches": inputs, "metrics": metrics,
    })
    return 0 if passed else 1


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    run = sub.add_parser("capture")
    run.add_argument("--backend", required=True, choices=("native", "jittor"))
    run.add_argument("--task", default="dpo", choices=("dpo", "mpo"))
    run.add_argument("--checkpoint", required=True, type=Path)
    run.add_argument("--trl-source", required=True, type=Path)
    run.add_argument("--trl-commit", required=True)
    run.add_argument("--core-source", type=Path)
    run.add_argument("--core-commit")
    run.add_argument("--transformers-adapter-source", type=Path)
    run.add_argument("--transformers-adapter-commit")
    run.add_argument("--output", required=True, type=Path)
    match = sub.add_parser("compare")
    match.add_argument("--reference", required=True, type=Path)
    match.add_argument("--candidate", required=True, type=Path)
    match.add_argument("--output", required=True, type=Path)
    match.add_argument("--allow-distinct-allocations", action="store_true")
    args = cli.parse_args()
    if args.command == "capture":
        capture(args)
        return 0
    return compare(args)


if __name__ == "__main__":
    sys.exit(main())
