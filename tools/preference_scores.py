"""Bound FP32 log-probability gradient storage in Qwen3.5 preference benchmarks.

Single process, single CUDA device, first-order training only. The vocabulary
gradient is written once. The final timestep and ignored targets are zero.
"""
from contextlib import contextmanager
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

from fixed_training import _temporary


_HASHES = {
    "cpo": "3abfd130c3ef7445599455cd5f5bc343cc5fe27e7b733d2af663ca61edc21fab",
    "orpo": "6c7af9a6eda802b597c5dacbc7ef24b5d54d6561a8c46b3431c1109360537f0b",
}


def _eligible(x, labels, torch, *, average, encoder, task):
    return (task in _HASHES and average is (task == "orpo") and encoder is False
            and tuple(x.shape) == (4, 256, 248320) and tuple(labels.shape) == (4, 256)
            and x.device.type == "cuda" and labels.device == x.device
            and x.dtype == torch.float32 and labels.dtype == torch.int64
            and x.requires_grad and not labels.requires_grad and torch.is_grad_enabled())


def _operation(torch, jt):
    class Scores(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, labels):
            vocab = x.shape[-1]
            ids = labels[:, 1:].contiguous()
            if not ((ids == -100) | ((ids >= 0) & (ids < vocab))).all().item():
                raise IndexError("Causal target outside the vocabulary")
            safe = torch.where(ids == -100, 0, ids)
            offsets = torch.arange(1024, dtype=torch.int64, device=x.device).reshape(4, 256)[:, :-1] * vocab
            values = x.reshape(-1)[(safe + offsets).reshape(-1)].reshape(4, 255)
            norms = torch.stack([torch.logsumexp(x[i, :-1], -1) for i in range(4)]).contiguous()
            ctx.save_for_backward(x, ids, norms)
            return ((values - norms) * (ids != -100)).sum(-1)

        @staticmethod
        def backward(ctx, grad):
            x, ids, norms = ctx.saved_tensors
            if tuple(grad.shape) != (4,) or grad.dtype != x.dtype or grad.device != x.device:
                raise RuntimeError("Invalid sequence score gradient")
            dx = jt.code(x.shape, "float32", [x.contiguous(), ids, norms, grad.contiguous()],
                         backend="cuda", cuda_src=r"""
__global__ void stream_logp(const float *x,const long long *ids,const float *norm,const float *g,float *out,int vocab){
    int r=blockIdx.y,b=r/256,k=r-b;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=vocab)return;
    int j=r*vocab+i;
    if(r%256==255||ids[k]==-100){out[j]=0;return;}
    float val=__fmul_rn(g[b],expf(x[j]-norm[k]));
    out[j]=__fsub_rn(i==ids[k]?g[b]:0.f,val);
}
int v=in0->num/1024;
stream_logp<<<dim3((v+255)/256,1024),256>>>(in0_p,in1_p,in2_p,in3_p,out0_p,v);
CHECK(cudaGetLastError()==0);
""")
            return dx, None
    return Scores.apply


def _entry(trainer, torch, task, apply):
    original = trainer.get_batch_logps

    @wraps(original)
    def scores(logits, labels, average_log_prob=False, is_encoder_decoder=False):
        if not _eligible(logits, labels, torch, average=average_log_prob, encoder=is_encoder_decoder, task=task):
            return original(logits, labels, average_log_prob=average_log_prob, is_encoder_decoder=is_encoder_decoder)
        total = apply(logits, labels)
        return total / (labels[:, 1:] != -100).sum(-1) if average_log_prob else total
    return trainer, "get_batch_logps", scores


@contextmanager
def preference_scores(trainer, torch, jt, *, task):
    from jittor.compat.torch.publication import namespace_owner
    module = sys.modules.get(f"trl.experimental.{task}.{task}_trainer")
    if (task not in _HASHES or module is None or namespace_owner(torch) is not jt
            or version("trl") != "0.29.1" or version("transformers") != "5.9.0"
            or type(trainer) is not getattr(module, task.upper() + "Trainer", None)
            or trainer.model.config.model_type != "qwen3_5" or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"
            or sha256(Path(module.__file__).read_bytes()).hexdigest() != _HASHES[task]
            or Path(trainer.get_batch_logps.__code__.co_filename).resolve() != Path(module.__file__).resolve()):
        raise RuntimeError("Unexpected trainer, source, model, stack or CUDA device")
    with _temporary([_entry(trainer, torch, task, _operation(torch, jt))]):
        yield
