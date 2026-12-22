"""Scoped CUDA entropy for the pinned, finite-logit SFT benchmark."""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path


def _operation(torch, jt, orig_entropy):
    def row_entropy(logits,chunk_size=128):
        x=logits
        if (chunk_size!=128 or torch.is_grad_enabled() or x.dtype!=torch.float32 or x.device.type!='cuda'
                or x.ndim!=3 or min(x.shape) <= 0 or x.shape[-1] < 512
                or x.shape[0]*x.shape[1]*x.shape[2] > 2**31 - 512):
            return orig_entropy(x,chunk_size)
        return jt.code(list(x.shape[:-1]),'float32',[x.detach().contiguous()],backend='cuda',cuda_src=r"""
__global__ void row_entropy(const float *in,float *out,int v){
    int t=threadIdx.x,r=blockIdx.x;
    const float* a=in+r*v;
    __shared__ float mx[512],z[512],p[512];
    float m=-INFINITY;
    for(int i=t;i<v;i+=512)m=fmaxf(m,a[i]);
    mx[t]=m;
    __syncthreads();
    for(int d=256;d;d>>=1){
        if(t<d)mx[t]=fmaxf(mx[t],mx[t+d]);
        __syncthreads();
    }
    float sum=0,weighted=0;
    for(int i=t;i<v;i+=512){
        float delta=mx[0]-a[i],e=expf(-delta);
        sum+=e;weighted+=delta*e;
    }
    z[t]=sum;p[t]=weighted;
    __syncthreads();
    for(int d=256;d;d>>=1){
        if(t<d){z[t]+=z[t+d];p[t]+=p[t+d];}
        __syncthreads();
    }
    if(!t)out[r]=logf(z[0])+p[0]/z[0];
}
row_entropy<<<out0->num,512>>>(in0_p,out0_p,in0->num/out0->num);
CHECK(cudaGetLastError()==0);
""").detach()
    return row_entropy


@contextmanager
def _replace(module, original, replacement):
    if module.entropy_from_logits is not original:
        raise RuntimeError("Entropy function already replaced")
    module.entropy_from_logits = replacement
    try:
        yield
    finally:
        if module.entropy_from_logits is not replacement:
            raise RuntimeError("Entropy function owner changed")
        module.entropy_from_logits = original


@contextmanager
def sft_entropy(torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from trl.trainer import sft_trainer, utils
    if (namespace_owner(torch) is not jt or version("trl") != "0.29.1"
            or version("transformers") != "5.9.0" or torch.cuda.device_count() != 1
            or sha256(Path(sft_trainer.__file__).read_bytes()).hexdigest() !=
            "0c3a1a67e479a2b7037010844882b3170af3e8df856fe37ec1b9942e4e3c6544"
            or sha256(Path(utils.__file__).read_bytes()).hexdigest() !=
            "e1a6acd42c169f731056bb02b14f0096008c6def977822f325c1a7bf1f645d1f"
            or utils.entropy_from_logits.__module__ != utils.__name__):
        raise RuntimeError("Unexpected SFT benchmark runtime")
    original = utils.entropy_from_logits
    with _replace(sft_trainer, original, _operation(torch, jt, original)):
        yield
