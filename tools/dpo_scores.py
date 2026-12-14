"""Optional single-device FP32 DPO and MPO benchmark log probabilities."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path


def _operation(torch, jt):
    class Selected(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,ids):
            assert x.dtype==torch.float32 and x.device.type=='cuda' and tuple(x.shape[:2])==(2,255)
            assert ids.dtype==torch.int64 and ids.device==x.device and tuple(ids.shape)==(2,255)
            ids=ids.contiguous()
            if not ((ids>=0)&(ids<x.shape[-1])).all().item():
                raise IndexError('Completion token outside vocabulary')
            flat=torch.arange(510,dtype=torch.int64,device=x.device)*x.shape[-1]+ids.reshape(-1)
            chosen=x.reshape(-1)[flat].reshape(2,255)
            norm=torch.stack([torch.logsumexp(x[i],-1) for i in range(2)]).contiguous()
            ctx.save_for_backward(x,ids,norm)
            return chosen-norm
        @staticmethod
        def backward(ctx,g):
            x,ids,norm=ctx.saved_tensors
            assert tuple(g.shape)==(2,255) and g.dtype==x.dtype
            dx=jt.code(x.shape,'float32',[x.contiguous(),ids,norm,g.contiguous()],backend='cuda',cuda_src=r"""
__global__ void chosen_dx(const float* x,const long long* ids,const float* n,const float* g,float* dx,int v){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y;
    if(t>=v)return;
    int i=r*v+t;
    dx[i]=__fsub_rn(t==ids[r]?g[r]:0.f,__fmul_rn(g[r],expf(x[i]-n[r])));
}
int v=in0->num/510;
chosen_dx<<<dim3((v+255)/256,510),256>>>(in0_p,in1_p,in2_p,in3_p,out0_p,v);
CHECK(cudaGetLastError()==0);
""")
            return dx,None
    return Selected.apply


def _route(original, apply, torch):
    def selected(logits, index):
        if (logits.device.type != "cuda" or index.device != logits.device
                or logits.dtype != torch.float32 or index.dtype != torch.int64
                or logits.ndim != 3 or tuple(logits.shape[:2]) != (2, 255)
                or logits.shape[-1] not in (49280, 248320, 262144)
                or tuple(index.shape) != (2, 255) or not logits.is_contiguous()):
            return original(logits, index)
        return apply(logits, index)
    return selected


@contextmanager
def _scope(module, original, replacement):
    if module.selective_log_softmax is not original:
        raise RuntimeError("Unexpected log probability function owner")
    module.selective_log_softmax = replacement
    try:
        yield
    finally:
        if module.selective_log_softmax is not replacement:
            raise RuntimeError("Log probability function owner changed")
        module.selective_log_softmax = original


@contextmanager
def dpo_scores(torch, jt):
    """First-order gradients only. Install around one standalone benchmark."""
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer import dpo_trainer, utils
    if (namespace_owner(torch) is not jt or version("trl") != "0.29.1"
            or version("transformers") != "5.9.0" or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"
            or sha256(Path(dpo_trainer.__file__).read_bytes()).hexdigest() !=
            "cf824042450a3799a78292f20003f9258fa0e5c8c0f33ee81f2e51e9b5d5d6ee"
            or sha256(Path(utils.__file__).read_bytes()).hexdigest() !=
            "e1a6acd42c169f731056bb02b14f0096008c6def977822f325c1a7bf1f645d1f"
            or utils.selective_log_softmax.__module__ != utils.__name__):
        raise RuntimeError("Unexpected DPO benchmark runtime")
    original = utils.selective_log_softmax
    with _scope(dpo_trainer, original, _route(original, _operation(torch, jt), torch)):
        yield
