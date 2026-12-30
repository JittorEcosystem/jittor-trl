"""Single-device, first-order sigmoid DPO with precomputed references."""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from pathlib import Path

from . import _count
from .suffix import _View
from .training import _override


def _eligible(owner, model, inputs, torch):
    if (model is not owner.model or not model.training or not owner.precompute_ref_logps
            or owner.use_liger_kernel or owner.use_weighting or owner.ld_alpha is not None
            or owner.accelerator.num_processes != 1 or owner.f_divergence_type != "reverse_kl"
            or tuple(owner.loss_types) != ("sigmoid",) or len(owner.loss_weights) != 1):
        return False
    keys = ("input_ids", "attention_mask", "completion_mask", "ref_chosen_logps", "ref_rejected_logps")
    if not all(k in inputs for k in keys):
        return False
    x = inputs["input_ids"]
    if (x.ndim != 2 or x.shape[0] == 0 or x.shape[0] % 2 or x.shape[1] < 2
            or x.device.type != "cuda" or x.numel() > 2**24):
        return False
    for key in keys[:3]:
        v = inputs[key]
        if v.device != x.device or v.dtype != torch.int64 or tuple(v.shape) != tuple(x.shape):
            return False
    for key in keys[3:]:
        v = inputs[key]
        if (v.device != x.device or v.dtype != torch.float32 or v.requires_grad
                or tuple(v.shape) != (x.shape[0]//2,)):
            return False
    return True


def _rows(jt, x, ids):
    # One block per predictor. The final position in each sequence is unused.
    # Both statistics and scores share the max and exponential reduction.
    return jt.code([ids.shape, ids.shape, ids.shape, [ids.numel(), 4]],
                   ["float32", "float32", "int32", "float32"],
                   [x.detach(), ids], backend="cuda", cuda_src=r"""
__global__ void paired_rows(const float* x, const long long* labels,
                            float* scores, float* norm, int* invalid, float* out,
                            int predictors, int width) {
    int r=blockIdx.x, t=threadIdx.x;
    long long target=labels[r];
    if(target<0 || target>=width){
        if(!t){
            invalid[r]=(target!=-100);
            scores[r]=norm[r]=0.f;
            for(int j=0;j<4;j++) out[4*r+j]=0.f;
        }
        return;
    }
    const float *row=x+(r+r/predictors)*width;
    __shared__ float maxval[256], z[256], h[256], sum[256];
    __shared__ int idx[256];
    float best=-INFINITY;
    int id=0;
    double total=0.;
    for(int i=t;i<width;i+=256){
        float v=row[i];
        total+=v;
        if(v>best){best=v;id=i;}
    }
    maxval[t]=best; idx[t]=id; sum[t]=total;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(t<d){
            if(maxval[t+d]>maxval[t] || (maxval[t+d]==maxval[t] && idx[t+d]<idx[t])){
                maxval[t]=maxval[t+d];idx[t]=idx[t+d];
            }
            sum[t]+=sum[t+d];
        }
        __syncthreads();
    }
    double mass=0., weighted=0.;
    for(int i=t;i<width;i+=256){
        float delta=maxval[0]-row[i], p=expf(-delta);
        mass+=p; weighted+=delta*p;
    }
    z[t]=mass; h[t]=weighted;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(t<d){z[t]+=z[t+d];h[t]+=h[t+d];}
        __syncthreads();
    }
    if(!t){
        invalid[r]=0;
        float l=logf(z[0]);
        norm[r]=maxval[0]+l;
        scores[r]=row[target]-norm[r];
        out[4*r]=l+h[0]/z[0];
        out[4*r+1]=sum[0]/width;
        out[4*r+2]=(target==idx[0]);
        out[4*r+3]=1.f;
    }
}
paired_rows<<<in1->num,256>>>(in0_p,in1_p,out0_p,out1_p,out2_p,out3_p,in1->shape[1],in0->shape[2]);
CHECK(cudaGetLastError()==0);
""")


def _paired_score(torch, jt, *, ordered=False):
    from ._cuda_ops import _selected_backward, selected_rows, sequence_sum

    class SequenceScore(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, ids, norm, scores):
            ctx.save_for_backward(x, ids, norm)
            return sequence_sum(scores, torch, jt) if ordered else scores.sum(-1)

        @staticmethod
        def backward(ctx, grad):
            x, ids, norm = ctx.saved_tensors
            dx = _selected_backward(torch, jt, x, ids, norm, norm, grad, True, False)
            return dx, None, None, None

    def score(x, labels):
        ids = labels[:, 1:].contiguous()
        scores, norm, invalid, rows = _rows(jt, x, ids)
        if ordered and x.shape[-1] >= 8192 and x.shape[-1] % 4 == 0:
            # Keep the fused statistics. Recompute just the grouped scores
            # and save their matching normalizers for the backward pass.
            scores, norm, invalid = selected_rows(jt, x.detach(), ids)
        if invalid.max().item():
            raise IndexError("Target token outside vocabulary")
        _count("paired_rows")
        return SequenceScore.apply(x, ids, norm.detach(), scores.detach()), rows.detach()
    return score


def _averages(rows):
    chosen, rejected = rows.reshape(2,-1,4).sum(1,dtype="float64")
    total = chosen[3] + rejected[3]
    return {
        "entropy": float((chosen[0]+rejected[0])/total) if total else float("nan"),
        "logits/chosen": float(chosen[1]/chosen[3]) if chosen[3] else 0.,
        "logits/rejected": float(rejected[1]/rejected[3]) if rejected[3] else 0.,
        "mean_token_accuracy": float(chosen[2]/chosen[3]) if chosen[3] else 0.,
    }


def _make(owner, original, stats, torch, jt, *, ordered=False):
    score = _paired_score(torch, jt, ordered=ordered)

    @wraps(original)
    def run(model, inputs, return_outputs=False):
        if not _eligible(owner, model, inputs, torch):
            stats["fallback"] += 1
            return original(model, inputs, return_outputs)
        parts = owner._truncate_inputs(inputs["input_ids"],inputs["attention_mask"],inputs["completion_mask"])
        ids, attention, mask = parts
        if ids.shape[1] < 2:
            stats["fallback"] += 1
            return original(model, inputs, return_outputs)
        kwargs = dict(input_ids=ids,attention_mask=attention,use_cache=False)
        for key in ("pixel_values","pixel_attention_mask","image_grid_thw","image_sizes",
                    "token_type_ids","mm_token_type_ids"):
            if key in inputs:
                kwargs[key]=inputs[key]
        outputs = model(**kwargs)
        x = outputs.logits
        if (x.dtype != torch.float32 or x.device != ids.device or x.ndim != 3
                or tuple(x.shape[:2]) != tuple(ids.shape) or not x.is_contiguous()
                or x.shape[-1] <= 0 or x.numel() > 2**31-512):
            # Reuse this forward even for a fallback, preserving RNG and hooks.
            stats["fallback"] += 1
            return original.__func__(_View(owner,parts),lambda **kw:outputs,inputs,return_outputs)
        labels = ids.masked_fill(mask == 0,-100)
        sequences, rows = score(x, labels)
        chosen,rejected = sequences.chunk(2,dim=0)
        a = chosen - inputs["ref_chosen_logps"]
        b = rejected - inputs["ref_rejected_logps"]
        loss = -torch.nn.functional.logsigmoid(owner.beta * (a-b)).mean() * owner.loss_weights[0]
        with torch.no_grad():
            ca,cb = owner.beta*a.detach(),owner.beta*b.detach()
            values = {"rewards/chosen":ca.mean(), "rewards/rejected":cb.mean(),
                      "rewards/accuracies":(ca>cb).float().mean(), "rewards/margins":(ca-cb).mean(),
                      "logps/chosen":chosen.detach().mean(), "logps/rejected":rejected.detach().mean()}
            totals = torch.stack([v.reshape(()) for v in values.values()]).cpu().numpy().reshape(-1)
            numbers = _averages(rows.cpu().numpy())
            numbers.update(zip(values,map(float,totals),strict=True))
            metrics = owner._metrics["train"]
            for k,v in numbers.items():
                metrics[k].append(v)
            owner._total_train_tokens += inputs["attention_mask"].sum().item()
            metrics["num_tokens"] = [owner._total_train_tokens]
        stats["calls"] += 1
        _count("paired_statistics")
        return (loss,outputs) if return_outputs else loss
    return run


@contextmanager
def paired_statistics(trainer, *, ordered=False):
    """Opt in for finite FP32 scores, binary masks and valid vocabulary ids."""
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer import dpo_trainer
    from ._cuda import TARGETS
    original = trainer._compute_loss
    src = Path(dpo_trainer.__file__).resolve()
    if (namespace_owner(torch) is not jt or type(trainer) is not dpo_trainer.DPOTrainer
            or trainer.accelerator.device.type != "cuda"
            or sha256(src.read_bytes()).hexdigest() != TARGETS[dpo_trainer.__name__]
            or "_truncate_inputs" in vars(trainer)
            or Path(original.__code__.co_filename).resolve() != src
            or Path(trainer._truncate_inputs.__code__.co_filename).resolve() != src):
        raise ValueError("Expected an unmodified CUDA DPO trainer")
    stats = dict(calls=0,fallback=0)
    with _override(trainer,"_compute_loss",_make(trainer,original,stats,torch,jt,ordered=ordered)):
        yield stats


class _ReferenceView:
    """Read the live trainer, exposing only detached reference logits to TRL."""
    def __init__(self, owner, reference, torch, stats):
        self.owner = owner
        self.reference = reference
        self.torch = torch
        self.stats = stats

    def __getattr__(self, key):
        return getattr(self.owner, key)

    def ref_model(self, **kwargs):
        from types import SimpleNamespace
        if self.reference is not self.owner.ref_model or self.reference.training:
            raise RuntimeError("Reference model changed during precomputation")
        from .prefix import _reference_forward
        # Only publish this backbone's frozen features after detach succeeds.
        with self.torch.enable_grad(), _reference_forward(self.reference):
            logits = self.reference(**kwargs).logits.detach()
        self.stats["calls"] += 1
        _count("reference_mode")
        return SimpleNamespace(logits=logits)


def _simple_reference(owner, inputs, torch):
    if owner.ld_alpha is not None or "_truncate_inputs" in vars(owner):
        return False
    ids = inputs.get("input_ids")
    if (ids is None or ids.ndim != 2 or ids.shape[0] % 2 or ids.shape[1] < 2
            or ids.device.type != "cuda" or not 0 < ids.numel() <= 2**24):
        return False
    for name in ("input_ids", "attention_mask", "completion_mask"):
        x = inputs.get(name)
        if x is None or x.dtype != torch.int64 or x.device != ids.device or x.shape != ids.shape:
            return False
    return True


def _ordered_reference(view, inputs, torch, jt):
    from trl.trainer.dpo_trainer import disable_gradient_checkpointing, selective_log_softmax
    from ._cuda_ops import operation
    ids, attention, mask = view._truncate_inputs(
        inputs["input_ids"], inputs["attention_mask"], inputs["completion_mask"])
    kwargs = dict(input_ids=ids, attention_mask=attention, use_cache=False)
    for key in ("pixel_values", "pixel_attention_mask", "image_grid_thw", "image_sizes",
                "token_type_ids", "mm_token_type_ids"):
        if key in inputs:
            kwargs[key] = inputs[key]
    with torch.no_grad(), disable_gradient_checkpointing(view.model, view.args.gradient_checkpointing_kwargs):
        x = view.ref_model(**kwargs).logits
    if (x.ndim == 3 and tuple(x.shape[:2]) == tuple(ids.shape) and x.shape[1] >= 2
            and x.dtype == torch.float32 and x.device == ids.device
            and 0 < x.numel() <= 2**31 - 512):
        labels = ids.masked_fill(mask == 0, -100)
        total = operation(torch, jt, causal=True, ordered=True)(x, labels)
        _count("ordered_reference")
    else:
        scores = selective_log_softmax(x[:, :-1].contiguous(), ids[:, 1:].contiguous())
        scores[mask[:, 1:] == 0] = 0.
        total = scores.sum(dim=1)
        _count("ordered_reference_fallback")
    return total.chunk(2, dim=0)


def _reference_call(owner, original, torch, stats, *, ordered=False, jt=None):
    @wraps(original)
    def compute(inputs):
        ref = owner.ref_model
        if (ref is None or ref is owner.model or ref.training or owner.accelerator.num_processes != 1
                or owner.use_liger_kernel or not torch.is_grad_enabled()
                or any(getattr(m, "_forward_pre_hooks", None) or getattr(m, "_forward_hooks", None)
                       or getattr(m, "_backward_hooks", None) for m in ref.modules())):
            stats["fallback"] += 1
            return original(inputs)
        view = _ReferenceView(owner, ref, torch, stats)
        if ordered and _simple_reference(owner, inputs, torch):
            return _ordered_reference(view, inputs, torch, jt)
        return original.__func__(view, inputs)
    return compute


@contextmanager
def reference_mode(trainer, *, grad_independent=False, ordered=False):
    """Opt in for fixed eval references with identical math in both grad modes.

    Scope only over explicit compute_ref_log_probs calls before training. The
    forward may transiently retain activations. No parameters or modes change.
    """
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer import dpo_trainer
    from ._cuda import TARGETS
    if grad_independent is not True:
        raise ValueError("Requires a grad-independent reference forward")
    src = Path(dpo_trainer.__file__).resolve()
    original = trainer.compute_ref_log_probs
    if (namespace_owner(torch) is not jt or type(trainer) is not dpo_trainer.DPOTrainer
            or trainer.accelerator.device.type != "cuda"
            or sha256(src.read_bytes()).hexdigest() != TARGETS[dpo_trainer.__name__]
            or "compute_ref_log_probs" in vars(trainer)
            or getattr(original, "__self__", None) is not trainer
            or Path(original.__code__.co_filename).resolve() != src):
        raise ValueError("Expected an unmodified CUDA DPO trainer")
    stats = dict(calls=0, fallback=0)
    with _override(trainer, "compute_ref_log_probs", _reference_call(trainer, original, torch, stats, ordered=ordered, jt=jt)):
        yield stats


class _UnpairedView:
    """Keep the trainer's scoring and adapter context, changing only its model call."""
    counter = "unpaired_reference_mode"
    def __init__(self, owner, torch, stats):
        self.owner = owner
        self.network = owner.model
        self.torch = torch
        self.stats = stats

    def __getattr__(self, key):
        return getattr(self.owner, key)

    def model(self, *args, **kwargs):
        from types import SimpleNamespace
        if self.network is not self.owner.model or self.owner.ref_model is not None:
            raise RuntimeError("Reference model changed during precomputation")
        from .prefix import _reference_forward
        with self.torch.enable_grad(), _reference_forward(self.network):
            logits = self.network(*args, **kwargs).logits.detach()
        self.stats["calls"] += 1
        _count(self.counter)
        return SimpleNamespace(logits=logits)


def _unsafe_hooks(model, observers):
    from ._state import unsafe_hooks
    return unsafe_hooks(model.modules(), observers)


def _unsafe_unpaired(owner, model, torch, observers):
    return (owner.model is not model or owner.ref_model is not None
        or owner.is_peft_model or owner.ref_adapter_name
        or getattr(owner, "is_encoder_decoder", False)
        or not owner.precompute_ref_log_probs or owner.accelerator.num_processes != 1
        or getattr(owner, "is_deepspeed_enabled", False)
        or getattr(owner, "is_fsdp_enabled", False)
        or not torch.is_grad_enabled()
        or _unsafe_hooks(model, observers))


def _unpaired_call(owner, original, torch, stats, observers):
    model = owner.model

    @wraps(original)
    def compute(padded_batch):
        if _unsafe_unpaired(owner, model, torch, observers):
            stats["fallback"] += 1
            return original(padded_batch)
        return original.__func__(_UnpairedView(owner, torch, stats), padded_batch)
    return compute


@contextmanager
def unpaired_reference_mode(trainer, *, grad_independent=False, observers=()):
    """Scope only the initial shared-model BCO/KTO reference precomputation.

    The caller must verify grad-independent math including any explicitly
    supplied, read-only observers. No optimizer or adapter changes in scope.
    """
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from ._cuda import TARGETS
    observers = tuple(observers)
    if grad_independent is not True or not all(callable(f) for f in observers):
        raise ValueError("Requires a grad-independent model and observers")
    cls = type(trainer)
    expected = {"trl.experimental.bco.bco_trainer": "BCOTrainer",
                "trl.experimental.kto.kto_trainer": "KTOTrainer"}
    if cls.__module__ not in expected:
        raise ValueError("Expected a BCO or KTO trainer")
    from importlib import import_module
    module = import_module(cls.__module__)
    source = Path(module.__file__).resolve()
    method = "compute_reference_log_probs"
    original = getattr(trainer, method)
    if (namespace_owner(torch) is not jt or trainer.accelerator.device.type != "cuda"
            or cls is not getattr(module, expected[cls.__module__])
            or sha256(source.read_bytes()).hexdigest() != TARGETS[module.__name__]
            or method in vars(trainer) or getattr(original, "__self__", None) is not trainer
            or Path(original.__code__.co_filename).resolve() != source):
        raise ValueError("Expected an unmodified CUDA reference method")
    stats = dict(calls=0, fallback=0)
    with _override(trainer, method, _unpaired_call(trainer, original, torch, stats, tuple(observers))):
        yield stats


def _kl_call(owner, original, torch, stats, observers):
    network = owner.model

    @wraps(original)
    def compute(model, batch):
        if (model is not network or not owner.calculate_KL or not network.training
                or _unsafe_unpaired(owner, network, torch, observers)):
            stats["fallback"] += 1
            return original(model, batch)
        view = _UnpairedView(owner, torch, stats)
        result = original(view.model, batch)
        _count("kto_kl_mode")
        return result
    return compute


@contextmanager
def kto_kl_mode(trainer, *, grad_independent=False, observers=()):
    """Opt in separately for detached KL forwards in shared-model KTO."""
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.experimental.kto import kto_trainer
    from ._cuda import TARGETS
    observers = tuple(observers)
    if grad_independent is not True or not all(callable(f) for f in observers):
        raise ValueError("Requires a grad-independent model and observers")
    source = Path(kto_trainer.__file__).resolve()
    method = "_compute_kl_logps"
    original = getattr(trainer, method, None)
    if (namespace_owner(torch) is not jt or type(trainer) is not kto_trainer.KTOTrainer
            or trainer.accelerator.device.type != "cuda" or method in vars(trainer)
            or sha256(source.read_bytes()).hexdigest() != TARGETS[kto_trainer.__name__]
            or getattr(original, "__self__", None) is not trainer
            or Path(original.__code__.co_filename).resolve() != source):
        raise ValueError("Expected an unmodified CUDA KTO KL method")
    stats = dict(calls=0, fallback=0)
    with _override(trainer, method, _kl_call(trainer, original, torch, stats, observers)):
        yield stats


class _ScoreWindow:
    """One pending old/current pair, owned by a single trainer."""
    def __init__(self, factory):
        from contextlib import ExitStack
        self.stack = ExitStack()
        self.factory = factory

    def close(self):
        self.stack.close()

    def begin(self):
        self.close()
        self.stack.enter_context(self.factory())


def _rollout_calls(owner, rollout, score, torch, observers, stats, window=None):
    from jittor_trl_cuda._scope import CallScope
    active = CallScope("rloo_scoring", default=False)
    network = owner.model

    @wraps(rollout)
    def generate(*args, **kw):
        if window is not None:
            window.close()
        token = active.set(torch.is_grad_enabled() and network.training)
        try:
            return rollout(*args, **kw)
        except BaseException:
            if window is not None:
                window.close()
            raise
        finally:
            active.reset(token)

    @wraps(score)
    def compute(model, *args, **kw):
        if not active.get() or torch.is_grad_enabled():
            try:
                return score(model, *args, **kw)
            finally:
                if window is not None:
                    window.close()
        if (model is not network or owner.model is not network or not network.training
                or owner.beta != 0.0 or owner.ref_model is not None or owner.use_vllm
                or owner.args.gradient_checkpointing or owner.accelerator.num_processes != 1
                or getattr(owner, "is_deepspeed_enabled", False) or getattr(owner, "is_fsdp_enabled", False)
                or getattr(network, "peft_config", None) or _unsafe_hooks(network, observers)):
            stats["fallback"] += 1
            return score(model, *args, **kw)
        view = _UnpairedView(owner, torch, stats)
        view.counter = "rloo_old_policy"
        if window is not None:
            window.begin()
        return score(view.model, *args, **kw)

    return generate, compute


@contextmanager
def rollout_score_mode(trainer, *, grad_independent=False, observers=(), prefix=None):
    """RLOO only. Keep old-policy logits detached, without changing rollout generation."""
    from contextlib import ExitStack
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer import rloo_trainer
    from trl.extras import profiling
    from ._cuda import TARGETS
    observers = tuple(observers)
    source = Path(rloo_trainer.__file__).resolve()
    names = ("_generate_and_score_completions", "_get_per_token_logps_and_entropies")
    if (grad_independent is not True or not all(callable(f) for f in observers)
            or namespace_owner(torch) is not jt or type(trainer) is not rloo_trainer.RLOOTrainer
            or trainer.accelerator.device.type != "cuda"
            or sha256(source.read_bytes()).hexdigest() != TARGETS[rloo_trainer.__name__]):
        raise ValueError("Expected a CUDA RLOO trainer with grad-independent math")
    methods = [getattr(trainer, key) for key in names]
    profile_src = Path(profiling.__file__).resolve()
    if sha256(profile_src.read_bytes()).hexdigest() != "91d9a38217ed68dd689e59d4afe408cc93d3ef56b40539ee7d09b847f27766d4":
        raise ValueError("Unexpected RLOO profiling wrapper")
    for key, fn, path in zip(names, methods, (source, profile_src)):
        if (key in vars(trainer) or getattr(fn, "__self__", None) is not trainer
                or Path(fn.__code__.co_filename).resolve() != path):
            raise ValueError("Expected unmodified RLOO scoring methods")
    inner = getattr(methods[1], "__wrapped__", None)
    if inner is None or Path(inner.__code__.co_filename).resolve() != source or inner.__name__ != names[1]:
        raise ValueError("Unexpected RLOO scoring implementation")
    stats = dict(calls=0, fallback=0)
    window = _ScoreWindow(prefix) if prefix is not None else None
    wrappers = _rollout_calls(trainer, *methods, torch, observers, stats, window)
    with ExitStack() as stack:
        if window is not None:
            stack.callback(window.close)
        for key, fn in zip(names, wrappers):
            stack.enter_context(_override(trainer, key, fn))
        yield stats


class _PairOps:
    """Local torch binding for the pinned Online DPO step only."""
    def __init__(self, torch, counts):
        self._torch = torch
        self._counts = counts

    def __getattr__(self, name):
        return getattr(self._torch, name)

    def split(self, x, size, dim=0):
        if (type(size) is int and size > 0 and dim == 0 and x.ndim == 1
                and x.shape[0] == 2 * size and x.device.type == "cuda"
                and x.dtype in (self._torch.float32, self._torch.float16, self._torch.bfloat16)):
            self._counts["slices"] += 1
            return x[:size], x[size:]
        self._counts["fallback"] += 1
        return self._torch.split(x, size, dim)


def _pair_step(original, torch, counts):
    from types import FunctionType
    fn = original.__func__

    @wraps(original)
    def call(*args, **kwargs):
        # Preserve live global bindings and the upstream method body. Never
        # replace torch.split or change the trainer module's shared namespace.
        scope = dict(fn.__globals__, torch=_PairOps(torch, counts))
        step = FunctionType(fn.__code__, scope, fn.__name__, fn.__defaults__, fn.__closure__)
        step.__kwdefaults__ = fn.__kwdefaults__
        return step(original.__self__, *args, **kwargs)
    return call


@contextmanager
def online_pair_slices(trainer):
    """Avoid split backward for two equal CUDA FP32, FP16 or BF16 Online DPO score groups."""
    import torch
    import jittor as jt
    from jittor.compat.torch.publication import namespace_owner
    from trl.experimental.online_dpo import online_dpo_trainer as module
    from ._cuda import TARGETS

    source = Path(module.__file__).resolve()
    original = trainer.training_step
    if (namespace_owner(torch) is not jt or type(trainer) is not module.OnlineDPOTrainer
            or trainer.accelerator.device.type != "cuda" or module.torch is not torch
            or "training_step" in vars(trainer) or original.__self__ is not trainer
            or original.__func__ is not module.OnlineDPOTrainer.training_step
            or original.__func__.__globals__ is not vars(module)
            or Path(original.__code__.co_filename).resolve() != source
            or sha256(source.read_bytes()).hexdigest() != TARGETS[module.__name__]):
        raise ValueError("Expected the unmodified CUDA Online DPO training step")
    counts = dict(slices=0, fallback=0)
    with _override(trainer, "training_step", _pair_step(original, torch, counts)):
        yield counts


class _ReferenceLoader:
    """Bounded lookahead. Only used with a full, single-device reference loader."""
    def __init__(self, loader, groups, kl, stack):
        self.stack = stack
        self.loader, self.groups, self.kl = loader, groups, kl

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        iterator = self._iter_batches()
        self.stack.callback(iterator.close)
        return iterator

    def _iter_batches(self):
        from itertools import islice
        source = iter(self.loader)
        prefixes = ("", "KL_") if self.kl else ("",)
        size = self.groups.size // len(prefixes)
        if size < 1:
            raise ValueError("Reference window cannot hold one complete batch")
        while items := list(islice(source, size)):
            planned = [(b[k+"completion_input_ids"], b[k+"completion_attention_mask"])
                       for b in items for k in prefixes]
            with self.groups.window(planned):
                yield from items


@contextmanager
def grouped_reference_loader(trainer, groups, *, deterministic_order=False):
    """Group the initial BCO/KTO reference stream on one accelerator.

    Requires a deterministic collator and no RNG consumption by scoring.
    Only full batches are eligible because lookahead changes when Accelerate
    marks the end of the stream for distributed padding and gathering.
    """
    import torch
    import jittor as jt
    from importlib import import_module
    from jittor.compat.torch.publication import namespace_owner
    from ._cuda import TARGETS
    from .prefix import ReferenceGroups
    cls = type(trainer)
    tasks = {"trl.experimental.bco.bco_trainer": "BCOTrainer",
             "trl.experimental.kto.kto_trainer": "KTOTrainer"}
    if cls.__module__ not in tasks or not isinstance(groups, ReferenceGroups):
        raise ValueError("Expected BCO/KTO and reference groups")
    module = import_module(cls.__module__)
    source = Path(module.__file__).resolve()
    acc = trainer.accelerator
    size = trainer.args.per_device_train_batch_size
    if (deterministic_order is not True or namespace_owner(torch) is not jt
            or cls is not getattr(module, tasks[cls.__module__])
            or sha256(source.read_bytes()).hexdigest() != TARGETS[module.__name__]
            or acc.device.type != "cuda" or acc.num_processes != 1
            or trainer.args.dataloader_num_workers != 0 or size <= 0
            or len(trainer.train_dataset) % size or trainer.ref_model is not None
            or trainer.is_peft_model or not trainer.precompute_ref_log_probs
            or trainer._precomputed_train_ref_log_probs
            or getattr(trainer, "is_deepspeed_enabled", False)
            or getattr(trainer, "is_fsdp_enabled", False)):
        raise ValueError("Expected an unsharded full reference stream")
    for name in ("get_train_dataloader", "compute_reference_log_probs"):
        method = getattr(trainer, name)
        if (name in vars(trainer) or getattr(method, "__self__", None) is not trainer
                or Path(method.__code__.co_filename).resolve() != source):
            raise ValueError("Expected unmodified reference methods")
    from contextlib import ExitStack
    prepare = acc.prepare
    consumed = False

    @wraps(prepare)
    def prepare_once(*args, **kw):
        nonlocal consumed
        if consumed:
            return prepare(*args, **kw)
        if (len(args)!=1 or kw or args[0].dataset is not trainer.train_dataset
                or args[0].batch_size!=size or args[0].collate_fn is not trainer.data_collator):
            raise RuntimeError("Unexpected reference loader")
        consumed = True
        return _ReferenceLoader(prepare(*args), groups, bool(getattr(trainer,"calculate_KL",False)), stack)

    with _override(acc, "prepare", prepare_once), ExitStack() as stack:
        yield
        if not consumed:
            raise RuntimeError("Missing reference loader")
