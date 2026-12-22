"""Optional single-device FP32 DPO and MPO benchmark log probabilities."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path


def _operation(torch, jt):
    from selected_logp_cuda import selected_forward

    class Selected(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,ids):
            assert x.dtype==torch.float32 and x.device.type=='cuda' and x.ndim==3
            assert ids.dtype==torch.int64 and ids.device==x.device and tuple(ids.shape)==tuple(x.shape[:-1])
            ids=ids.contiguous()
            scores, norm = selected_forward(jt, x, ids, causal=False)
            ctx.save_for_backward(x,ids,norm)
            return scores
        @staticmethod
        def backward(ctx,g):
            x,ids,norm=ctx.saved_tensors
            assert tuple(g.shape)==tuple(ids.shape) and g.dtype==x.dtype
            dx=jt.code(x.shape,'float32',[x.contiguous(),ids,norm,g.contiguous()],backend='cuda',cuda_src=r"""
__global__ void chosen_dx(const float* x,const long long* ids,const float* n,const float* g,float* dx,int v){
    int t=blockIdx.x*blockDim.x+threadIdx.x,r=blockIdx.y;
    if(t>=v)return;
    int i=r*v+t;
    dx[i]=__fsub_rn(t==ids[r]?g[r]:0.f,__fmul_rn(g[r],expf(x[i]-n[r])));
}
int rows=in1->num;
int v=in0->num/rows;
chosen_dx<<<dim3((v+255)/256,rows),256>>>(in0_p,in1_p,in2_p,in3_p,out0_p,v);
CHECK(cudaGetLastError()==0);
""")
            return dx,None
    return Selected.apply


def _route(original, apply, torch):
    def selected(logits, index):
        if (logits.device.type != "cuda" or index.device != logits.device
                or logits.dtype != torch.float32 or index.dtype != torch.int64
                or logits.ndim != 3 or min(logits.shape) <= 0
                or logits.shape[-1] < 512 or logits.shape[0] * logits.shape[1] > 65535
                or logits.shape[0] * logits.shape[1] * logits.shape[2] > 2**31 - 256
                or tuple(index.shape) != tuple(logits.shape[:-1]) or not logits.is_contiguous()):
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
            or sha256(Path(dpo_trainer.__file__).read_bytes()).hexdigest() !=
            "cf824042450a3799a78292f20003f9258fa0e5c8c0f33ee81f2e51e9b5d5d6ee"
            or sha256(Path(utils.__file__).read_bytes()).hexdigest() !=
            "e1a6acd42c169f731056bb02b14f0096008c6def977822f325c1a7bf1f645d1f"
            or utils.selective_log_softmax.__module__ != utils.__name__):
        raise RuntimeError("Unexpected DPO benchmark runtime")
    original = utils.selective_log_softmax
    with _scope(dpo_trainer, original, _route(original, _operation(torch, jt), torch)):
        yield
