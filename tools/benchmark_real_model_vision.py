"""Benchmark steady-state Gemma 4 vision-preference training on one CUDA GPU."""

import argparse
from collections.abc import Mapping
from contextlib import nullcontext
from copy import copy
import hashlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback


MAX_LATENCY_RATIO = 1.10
MAX_PEAK_ALLOCATED_RATIO = 1.05


def percentile(values, fraction):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]


def summarize(times):
    if not times or any(value <= 0 for value in times):
        raise ValueError("positive measured step times are required")
    total = sum(times)
    return {
        "step_seconds": times,
        "median_step_seconds": statistics.median(times),
        "p95_step_seconds": percentile(times, 0.95),
        "total_measured_seconds": total,
        "steps_per_second": len(times) / total,
        "preference_sequences_per_second": 2 * len(times) / total,
    }


def memory(torch):
    return {
        "allocated_bytes": int(torch.cuda.memory_allocated()),
        "reserved_bytes": int(torch.cuda.memory_reserved()),
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
    }


def sync(torch, jt):
    if jt is not None:
        jt.sync_all()
    torch.cuda.synchronize()


def add_execution_mode(record, name):
    current = record.get("execution_mode", "eager")
    record["execution_mode"] = name if current == "eager" else current + "+" + name


def plain_training_inputs(inputs):
    """Expose Trainer's mapping contract without an identity-keyed subclass."""
    if type(inputs) is dict:
        return inputs
    if not isinstance(inputs, Mapping):
        raise TypeError("Trainer inputs must be a mapping")
    return dict(inputs)


def install_gemma_fp32_rms_norm_fastpath(torch, gemma4_modeling):
    """Fuse Gemma 4's compositional FP32 RMSNorm without changing other dtypes."""
    cls = gemma4_modeling.Gemma4RMSNorm
    original = cls.forward

    def forward(module, hidden_states):
        weight = module.weight if module.with_scale else None
        if (hidden_states.dtype == torch.float32
                and (weight is None or weight.dtype == torch.float32)):
            return torch.nn.functional.rms_norm(
                hidden_states, (hidden_states.shape[-1],), weight, module.eps,
            )
        return original(module, hidden_states)

    cls.forward = forward
    return {
        "name": "gemma4-fp32-rms-norm",
        "target": "transformers.models.gemma4.modeling_gemma4.Gemma4RMSNorm.forward",
        "condition": "FP32 input and FP32-or-absent weight",
        "fallback": "original Gemma4RMSNorm.forward",
    }


def disable_unbounded_gemma_linear_clips(model, gemma4_modeling):
    """Remove only clamps whose four checkpoint bounds are exactly infinite."""
    disabled = 0
    for module in model.modules():
        if not isinstance(module, gemma4_modeling.Gemma4ClippableLinear):
            continue
        if not module.use_clipped_linears:
            continue
        bounds = tuple(float(getattr(module, name).item()) for name in (
            "input_min", "input_max", "output_min", "output_max",
        ))
        if bounds != (float("-inf"), float("inf"), float("-inf"), float("inf")):
            continue
        module.use_clipped_linears = False
        disabled += 1
    if not disabled:
        raise RuntimeError("no exactly-unbounded Gemma4ClippableLinear modules found")
    return {
        "name": "gemma4-unbounded-linear-clips",
        "target": "transformers.models.gemma4.modeling_gemma4.Gemma4ClippableLinear",
        "condition": "all four scalar bounds are exactly (-inf, +inf, -inf, +inf)",
        "disabled_modules": disabled,
    }


def profile_payload(result, limit=30):
    """Return the stable, machine-readable part of a Jittor profile."""
    rows = sorted(
        result.op_stats(),
        key=lambda row: (row.device_ns, row.host_ns),
        reverse=True,
    )[:limit]
    return {
        "wall_ns": int(result.wall_ns),
        "host": {key: int(value) for key, value in result.host.items()},
        "device": (
            None if result.device is None
            else {key: int(value) if isinstance(value, int) else value
                  for key, value in result.device.items()}
        ),
        "device_note": result.device_note,
        "bound": {"kind": result.bound[0], "reason": result.bound[1]},
        "truncated": bool(result.truncated),
        "dropped_device_records": int(result.dropped_device_records),
        "top_operators": [
            {
                "name": row.name,
                "calls": int(row.calls),
                "host_ns": int(row.host_ns),
                "wait_ns": int(row.wait_ns),
                "device_ns": int(row.device_ns),
                "kernels": int(row.kernels),
                "out_bytes": int(row.out_bytes),
                "top_site": row.top_site,
            }
            for row in rows
        ],
        "top_kernels": [
            {"name": name, "calls": int(calls), "device_ns": int(device_ns), "operators": operators}
            for name, calls, device_ns, operators in result.kernel_stats()[:limit]
        ],
    }


class StepTimer:
    """Transformers callback recording synchronized whole optimizer steps."""

    def __init__(self, torch, jt, warmup, iterations, profile_step=None, profile_output=None):
        self.torch = torch
        self.jt = jt
        self.warmup = warmup
        self.iterations = iterations
        self.started_step = None
        self.started_at = None
        self.times = []
        self.warmup_memory = None
        self.measurement_started_epoch = None
        self.measurement_ended_epoch = None
        self.profile_step = profile_step
        self.profile_output = profile_output
        self.profiler = None
        self.profile_artifacts = None

    def on_train_begin(self, args, state, control, **kwargs):
        sync(self.torch, self.jt)
        self.torch.cuda.reset_peak_memory_stats()

    def on_step_begin(self, args, state, control, **kwargs):
        sync(self.torch, self.jt)
        self.started_step = state.global_step
        if self.started_step == self.warmup:
            self.warmup_memory = memory(self.torch)
            self.torch.cuda.reset_peak_memory_stats()
            self.measurement_started_epoch = time.time()
        if self.profile_step == self.started_step:
            if self.jt is None or self.profile_output is None:
                raise RuntimeError("step profiling requires Jittor and an output directory")
            self.profiler = self.jt.profile(
                device="auto", memory=True, python=True, shapes=True, sync=False,
            )
            self.profiler.__enter__()
        self.started_at = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        sync(self.torch, self.jt)
        elapsed = time.perf_counter() - self.started_at
        if self.profiler is not None:
            profiler = self.profiler
            self.profiler = None
            profiler.__exit__(None, None, None)
            result = profiler.result
            summary = self.profile_output / "jittor-step-profile.txt"
            structured = self.profile_output / "jittor-step-profile.json"
            trace = self.profile_output / "jittor-step-trace.json"
            summary.write_text(result.summary(row_limit=30) + "\n")
            structured.write_text(json.dumps(profile_payload(result), indent=2, sort_keys=True) + "\n")
            result.export_chrome_trace(trace)
            self.profile_artifacts = {
                "profiled_global_step": int(self.started_step),
                "summary": summary.name,
                "structured": structured.name,
                "chrome_trace": trace.name,
            }
        if self.started_step >= self.warmup:
            self.times.append(elapsed)
            if len(self.times) == self.iterations:
                self.measurement_ended_epoch = time.time()

    def result(self):
        if len(self.times) != self.iterations:
            raise RuntimeError(f"expected {self.iterations} measured steps, got {len(self.times)}")
        return {
            **summarize(self.times),
            "warmup_steps": self.warmup,
            "measured_steps": self.iterations,
            "measurement_started_epoch": self.measurement_started_epoch,
            "measurement_ended_epoch": self.measurement_ended_epoch,
            "warmup_memory": self.warmup_memory,
            "measured_memory": memory(self.torch),
            "profile_artifacts": self.profile_artifacts,
        }


def verify_candidate(args, jt, jittor_trl, root):
    from jittor.compat.module_patcher import install_module_patches
    from jittor.compat.torch.publication import namespace_owner
    import torch

    if namespace_owner(torch) is not jt:
        raise RuntimeError("candidate must use the Jittor Torch frontend")
    source = args.core_source.resolve()
    adapter_source = args.transformers_adapter_source.resolve()
    expected_sources = {
        "jittor": (source.as_uri(), source, args.core_commit),
        "jittor-compat": ((source / "compat").as_uri(), source, args.core_commit),
        "jittor-transformers": (
            adapter_source.as_uri(), adapter_source, args.transformers_adapter_commit,
        ),
    }
    for package, (expected, _, _) in expected_sources.items():
        direct = json.loads(metadata.distribution(package).read_text("direct_url.json") or "{}")
        if direct.get("url") != expected:
            raise RuntimeError(f"{package} wheel does not match its framework source profile")
    checked = set()
    for _, checkout, commit in expected_sources.values():
        if checkout in checked:
            continue
        checked.add(checkout)
        command = ("git", "-C", str(checkout))
        if subprocess.check_output((*command, "rev-parse", "HEAD"), text=True).strip() != commit:
            raise RuntimeError(f"unexpected source commit: {checkout}")
        if subprocess.check_output((*command, "status", "--porcelain")):
            raise RuntimeError(f"candidate source worktree has uncommitted files: {checkout}")
    if not Path(jittor_trl.__file__).resolve().is_relative_to(root / "jittor_trl"):
        raise RuntimeError("candidate imports the wrong jittor-trl adapter")
    jittor_trl.arm()
    result = install_module_patches(expected_entry_points=("jittor_trl", "jittor_transformers"))
    if not result.ok:
        raise RuntimeError("real-model adapters could not be activated")
    import jittor_transformers
    installed_adapter = Path(jittor_transformers.__file__).resolve().parent
    for relative in ("__init__.py", "adapter.py", "transformers_gemma4.py"):
        installed = installed_adapter / relative
        source_file = adapter_source / "jittor_transformers" / relative
        if (not installed.is_file() or not source_file.is_file()
                or hashlib.sha256(installed.read_bytes()).digest()
                != hashlib.sha256(source_file.read_bytes()).digest()):
            raise RuntimeError(f"installed jittor-transformers differs: {relative}")


def run(args):
    from real_model_vision_trajectory import (
        PROJECTION, initialize_positions_on_cuda, recipe, verify_sources,
    )
    from _runtime import outside_output

    output = outside_output(args.output)
    output.mkdir(exist_ok=False)
    record = {
        "status": "running",
        "backend": args.backend,
        "task": args.task,
        "warmup_steps": args.warmup,
        "measured_steps": args.iterations,
        "precision": "FP32; TF32 disabled",
        "scope": "Gemma 4 E2B image DPO/MPO; batch 1; only vision projection trainable; no LoRA",
        "execution_mode": "+".join(
            name for enabled, name in (
                (args.step_replay, "jittor-step-replay"),
                (args.gemma_fp32_rms_norm, "gemma-fp32-rms-norm"),
                (args.gemma_unbounded_linear_clips, "gemma-unbounded-linear-clips"),
            ) if enabled
        ) or "eager",
        "harness_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    started = time.perf_counter()
    try:
        identity = verify_sources(args)
        jt = None
        root = Path(__file__).resolve().parents[1]
        if args.backend == "jittor":
            import jittor as jt
            import jittor_trl
        import torch

        if torch.cuda.device_count() != 1:
            raise RuntimeError("this benchmark requires exactly one GPU")
        if jt is None:
            if not hasattr(torch, "_C") or "jittor" in sys.modules:
                raise RuntimeError("the oracle must import independent PyTorch")
        else:
            verify_candidate(args, jt, jittor_trl, root)

        from datasets import Dataset
        from transformers import AutoModelForImageTextToText, AutoProcessor, TrainerCallback
        if args.gemma_fp32_rms_norm or args.gemma_unbounded_linear_clips:
            if jt is None:
                raise RuntimeError("Gemma fast paths are available only for the Jittor candidate")
            from transformers.models.gemma4 import modeling_gemma4
        elif jt is not None:
            from transformers.models.gemma4 import modeling_gemma4
        if (jt is not None and getattr(
                modeling_gemma4.Gemma4RMSNorm.forward,
                "_jittor_transformers_gemma4_rms_norm", False)):
            record.setdefault("optimizations", []).append({
                "name": "gemma4-fp32-rms-norm",
                "source": "jittor-transformers",
                "target": "transformers.models.gemma4.modeling_gemma4.Gemma4RMSNorm.forward",
            })
            add_execution_mode(record, "adapter-gemma-fp32-rms-norm")
        if args.gemma_fp32_rms_norm:
            record.setdefault("optimizations", []).append(
                install_gemma_fp32_rms_norm_fastpath(torch, modeling_gemma4)
            )
        from trl import DPOConfig, DPOTrainer
        from trl.trainer.dpo_trainer import DataCollatorForVisionPreference

        torch.set_num_threads(2)
        torch.manual_seed(17)
        torch.cuda.manual_seed_all(17)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        identity.update(
            hardware=torch.cuda.get_device_name(0),
            allocation=os.environ.get("SLURM_JOB_ID"),
            framework_source_commit=args.core_commit if jt is not None else None,
            transformers_adapter_source_commit=(
                args.transformers_adapter_commit if jt is not None else None
            ),
        )
        context = (
            jt.runtime.scope(use_cuda=1, backend_fallback="error") if jt is not None else nullcontext()
        )
        flags = jt.flag_scope(use_parallel_op_compiler=3) if jt is not None else nullcontext()
        with context, flags:
            fallback_before = jt.core.backend_fallback_count() if jt is not None else None
            phase = time.perf_counter()
            processor = AutoProcessor.from_pretrained(
                args.checkpoint, local_files_only=True, trust_remote_code=False,
            )
            example, collator = recipe(torch, jt, processor, DataCollatorForVisionPreference)
            record["processor_seconds"] = time.perf_counter() - phase

            phase = time.perf_counter()
            model, loading = AutoModelForImageTextToText.from_pretrained(
                args.checkpoint, dtype=torch.float32, local_files_only=True,
                trust_remote_code=False, attn_implementation="eager", output_loading_info=True,
            )
            if any(loading.get(key) for key in
                   ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise RuntimeError(f"checkpoint load differs: {loading}")
            if args.gemma_unbounded_linear_clips:
                record.setdefault("optimizations", []).append(
                    disable_unbounded_gemma_linear_clips(model, modeling_gemma4)
                )
            model.to("cuda").requires_grad_(False)
            model.config.use_cache = False
            initialize_positions_on_cuda(torch, model)
            selected = dict(model.named_parameters())[PROJECTION]
            selected.requires_grad_(True)
            sync(torch, jt)
            record["model_load_seconds"] = time.perf_counter() - phase
            record["model_memory"] = memory(torch)

            reference = copy(model).eval()

            class TimingCallback(StepTimer, TrainerCallback):
                """Add Transformers' default no-op events to the timer."""

            timer = TimingCallback(
                torch, jt, args.warmup, args.iterations,
                profile_step=args.profile_step, profile_output=output,
            )
            total_steps = args.warmup + args.iterations
            mpo = args.task == "mpo"
            config = DPOConfig(
                output_dir=str(output / "trainer"), max_steps=total_steps,
                per_device_train_batch_size=1, gradient_accumulation_steps=1,
                bf16=False, fp16=False, gradient_checkpointing=False,
                precompute_ref_log_probs=True, disable_dropout=True, dataloader_num_workers=0,
                remove_unused_columns=False, max_length=256, max_grad_norm=0.0,
                save_strategy="no", report_to="none", disable_tqdm=True,
                logging_strategy="no", learning_rate=0.001, lr_scheduler_type="constant",
                seed=17, loss_type=["sigmoid", "bco_pair", "sft"] if mpo else ["sigmoid"],
                loss_weights=[0.8, 0.2, 1.0] if mpo else None,
            )
            phase = time.perf_counter()
            trainer = DPOTrainer(
                model=model, ref_model=reference, args=config,
                train_dataset=Dataset.from_list([example]), processing_class=processor,
                data_collator=collator, callbacks=[timer],
                optimizers=(torch.optim.SGD([selected], lr=0.001, momentum=0.9), None),
            )
            compiled_step = None
            replay_signatures = []
            dynamic_index_traces = []
            if args.step_replay:
                from jittor._runtime import step_capture as step_capture_runtime

                original_observe_indices = step_capture_runtime._observe_dynamic_indices

                def trace_dynamic_indices(values):
                    if (step_capture_runtime.active()
                            and any(value.is_finished for value in values)):
                        dynamic_index_traces.append("".join(traceback.format_stack(limit=30)))
                    return original_observe_indices(values)

                step_capture_runtime._observe_dynamic_indices = trace_dynamic_indices
                compiled_step = torch.compile(trainer.training_step, mode="reduce-overhead")
                original_signature = compiled_step._call_signature

                def trace_signature(values, keywords):
                    signature = original_signature(values, keywords)
                    rendered = repr(signature)
                    replay_signatures.append({
                        "sha256": hashlib.sha256(rendered.encode()).hexdigest(),
                        "repr": rendered[:8000],
                    })
                    return signature

                compiled_step._call_signature = trace_signature

                def replay_training_step(model, inputs, num_items_in_batch=None):
                    # Vision collators return transformers.BatchFeature, a dict
                    # subclass allocated anew for every batch.  StepCapture
                    # deliberately keys arbitrary objects by identity; expose
                    # the documented Trainer mapping contract as a plain dict.
                    normalized = plain_training_inputs(inputs)
                    return compiled_step(model, normalized, num_items_in_batch)

                trainer.training_step = replay_training_step
            sync(torch, jt)
            record["reference_setup_seconds"] = time.perf_counter() - phase
            record["reference_setup_memory"] = memory(torch)
            from paired_dpo import paired_dpo
            from gemma_position import frozen_image_positions
            from fixed_training import fixed_training
            fixed = jt is not None and not args.step_replay
            with (
                fixed_training(trainer, model, trainer.optimizer, selected) if fixed else nullcontext(),
                paired_dpo() if jt is not None else nullcontext() as digest,
                frozen_image_positions(torch, model) if jt is not None else nullcontext() as position_digest,
            ):
                if position_digest:
                    record["position_lookup_sha256"] = position_digest
                    add_execution_mode(record, "image-position-lookup")
                if digest:
                    record["paired_dpo_sha256"] = digest
                    add_execution_mode(record, "paired-dpo")
                if fixed:
                    record["fixed_training_sha256"] = hashlib.sha256(
                        Path(__file__).with_name("fixed_training.py").read_bytes()
                    ).hexdigest()
                    add_execution_mode(record, "fixed-parameter-training")
                outcome = trainer.train()
            sync(torch, jt)
            record["measurement"] = timer.result()
            record["training_loss"] = float(outcome.training_loss)
            if compiled_step is not None:
                record["step_replay"] = {
                    "type": type(compiled_step).__name__,
                    "stats": {key: int(value) for key, value in compiled_step.stats.items()},
                    "refused": compiled_step.refused,
                    "graph_refused": compiled_step.graph_refused,
                    "last_invalidated": compiled_step.last_invalidated,
                    "input_normalization": "mapping-to-plain-dict",
                    "signatures": replay_signatures,
                    "dynamic_index_traces": dynamic_index_traces,
                }
            record["total_seconds"] = time.perf_counter() - started
            if jt is not None:
                fallback_after = jt.core.backend_fallback_count()
                if fallback_after != fallback_before:
                    raise RuntimeError("backend fallback during candidate benchmark")
                record["fallback_before"] = fallback_before
                record["fallback_after"] = fallback_after
            record["identity"] = identity
            record["status"] = "completed"
    except BaseException as error:
        record.update(status="failed", error=type(error).__name__ + ": " + str(error))
        raise
    finally:
        (output / "result.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def compare(args):
    left = json.loads((args.reference / "result.json").read_text())
    right = json.loads((args.candidate / "result.json").read_text())
    for record in (left, right):
        if record.get("status") != "completed":
            raise RuntimeError("both benchmark records must be completed")
    for key in ("task", "warmup_steps", "measured_steps", "precision", "scope"):
        if left[key] != right[key]:
            raise RuntimeError(f"benchmark configuration differs: {key}")
    if left.get("backend") != "native" or right.get("backend") != "jittor":
        raise RuntimeError("performance acceptance requires native and Jittor backends")
    reference_hardware = left.get("identity", {}).get("hardware")
    candidate_hardware = right.get("identity", {}).get("hardware")
    if not reference_hardware or reference_hardware != candidate_hardware:
        raise RuntimeError("performance acceptance requires the same recorded GPU")
    reference = left["measurement"]["median_step_seconds"]
    candidate = right["measurement"]["median_step_seconds"]
    reference_memory = left["measurement"]["measured_memory"]["peak_allocated_bytes"]
    candidate_memory = right["measurement"]["measured_memory"]["peak_allocated_bytes"]
    latency_ratio = candidate / reference
    memory_ratio = candidate_memory / reference_memory
    zero_fallback = (
        right.get("fallback_before") is not None
        and right.get("fallback_after") == right.get("fallback_before")
    )
    report = {
        "status": "completed",
        "task": left["task"],
        "reference_execution_mode": left.get("execution_mode", "eager"),
        "candidate_execution_mode": right.get("execution_mode", "eager"),
        "reference_median_step_seconds": reference,
        "candidate_median_step_seconds": candidate,
        "candidate_speedup": reference / candidate,
        "candidate_latency_change_percent": (latency_ratio - 1) * 100,
        "reference_peak_allocated_bytes": reference_memory,
        "candidate_peak_allocated_bytes": candidate_memory,
        "candidate_peak_allocated_ratio": memory_ratio,
        "acceptance": {
            "max_latency_ratio": MAX_LATENCY_RATIO,
            "max_peak_allocated_ratio": MAX_PEAK_ALLOCATED_RATIO,
            "same_hardware": reference_hardware,
            "zero_fallback": zero_fallback,
            "latency_passed": latency_ratio <= MAX_LATENCY_RATIO,
            "memory_passed": memory_ratio <= MAX_PEAK_ALLOCATED_RATIO,
            "passed": (
                latency_ratio <= MAX_LATENCY_RATIO
                and memory_ratio <= MAX_PEAK_ALLOCATED_RATIO
                and zero_fallback
            ),
        },
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    capture = commands.add_parser("capture")
    capture.add_argument("--backend", required=True, choices=("native", "jittor"))
    capture.add_argument("--task", default="dpo", choices=("dpo", "mpo"))
    capture.add_argument("--checkpoint", required=True, type=Path)
    capture.add_argument("--trl-source", required=True, type=Path)
    capture.add_argument("--trl-commit", required=True)
    capture.add_argument("--core-source", type=Path)
    capture.add_argument("--core-commit")
    capture.add_argument("--transformers-adapter-source", type=Path)
    capture.add_argument("--transformers-adapter-commit")
    capture.add_argument("--warmup", type=int, default=1)
    capture.add_argument("--iterations", type=int, default=3)
    capture.add_argument(
        "--profile-step", type=int,
        help="zero-based global step to capture with jt.profile; diagnostic Jittor runs only",
    )
    capture.add_argument(
        "--step-replay", action="store_true",
        help="capture and replay the complete Jittor Trainer.training_step via torch.compile",
    )
    capture.add_argument(
        "--gemma-fp32-rms-norm", action="store_true",
        help="use Jittor's fused RMSNorm for Gemma 4 FP32 inputs only",
    )
    capture.add_argument(
        "--gemma-unbounded-linear-clips", action="store_true",
        help="remove Gemma 4 linear clamps only when all checkpoint bounds are infinite",
    )
    capture.add_argument("--output", required=True, type=Path)
    capture.set_defaults(function=run)
    match = commands.add_parser("compare")
    match.add_argument("--reference", required=True, type=Path)
    match.add_argument("--candidate", required=True, type=Path)
    match.add_argument("--output", required=True, type=Path)
    match.set_defaults(function=compare)
    args = parser.parse_args()
    if getattr(args, "warmup", 0) < 0 or getattr(args, "iterations", 1) < 1:
        parser.error("warmup >= 0 and iterations >= 1 are required")
    if getattr(args, "backend", None) == "jittor" and (
            not args.core_source or not args.core_commit
            or not args.transformers_adapter_source or not args.transformers_adapter_commit):
        parser.error("the Jittor candidate requires core and Transformers adapter source profiles")
    if getattr(args, "profile_step", None) is not None:
        if args.backend != "jittor":
            parser.error("--profile-step is available only for the Jittor candidate")
        if args.profile_step < 0 or args.profile_step >= args.warmup + args.iterations:
            parser.error("--profile-step must select one of the configured training steps")
    if getattr(args, "step_replay", False) and args.backend != "jittor":
        parser.error("--step-replay is available only for the Jittor candidate")
    if getattr(args, "gemma_fp32_rms_norm", False) and args.backend != "jittor":
        parser.error("--gemma-fp32-rms-norm is available only for the Jittor candidate")
    if getattr(args, "gemma_unbounded_linear_clips", False) and args.backend != "jittor":
        parser.error("--gemma-unbounded-linear-clips is available only for the Jittor candidate")
    args.function(args)


if __name__ == "__main__":
    main()
