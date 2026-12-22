"""Single-token inference only, pinned FP32 text model."""
from contextlib import contextmanager
from importlib.metadata import version

from fixed_training import _temporary


def _eligible(x, w, module, width, torch):
    return (not module.training and not w.requires_grad and module.weight is w
            and x.ndim >= 2 and x.shape[-1] == width
            and 0 < x.numel() <= 64 * width and x.numel() % width == 0
            and not x.requires_grad and x.dtype == w.dtype == torch.float32
            and x.device == w.device and x.device.type == "cuda")


@contextmanager
def decode_norm(text,torch,jt):
    """Scope the frozen short-row benchmark to a single inference call site."""
    from jittor.compat.torch.publication import namespace_owner
    if (namespace_owner(torch) is not jt or version("trl") != "0.29.1"
            or version("transformers") != "5.9.0" or torch.cuda.device_count()!=1
            or text.training or any(p.requires_grad for p in text.parameters())):
        raise RuntimeError("Expected the pinned frozen FP32 text decoder")
    entries=[]
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RMSNorm
    stats=[0]
    def patch(m):
        old=m.forward
        q=type(m) is Qwen3_5RMSNorm
        if type(m) is Gemma4RMSNorm and not m.with_scale:return
        w=m.weight
        d=w.numel()
        if d < 128 or d > 16384 or d % 4 or not w.is_contiguous():return
        if w.requires_grad or w.dtype!=torch.float32 or w.device.type!="cuda":return
        src=r"""
__global__ void decode_norm(const float* x,const float* w,float* out){
    int t=threadIdx.x,b=blockIdx.x*DVAL;
    float a[4]={0,0,0,0};
    for(int j=t*4;j<DVAL;j+=4*blockDim.x){
        #pragma unroll
        for(int i=0;i<4;i++){
            float v=x[b+j+i];a[i]=__fadd_rn(a[i],__fmul_rn(v,v));
        }
    }
    float s=__fadd_rn(__fadd_rn(__fadd_rn(a[0],a[1]),a[2]),a[3]);
    __shared__ float p[128];
    p[t]=s;__syncthreads();
    for(int k=blockDim.x/2;k>=32;k/=2){
        if(t<k)p[t]=__fadd_rn(p[t],p[t+k]);
        __syncthreads();
    }
    if(t>=32)return;
    s=p[t];
    for(int k=1;k<32;k*=2)s=__fadd_rn(s,__shfl_down_sync(0xffffffffu,s,k));
    float inv=rsqrtf(__fadd_rn(__fmul_rn(__shfl_sync(0xffffffffu,s,0),1.f/DVAL.f),EPSVAL));
    for(int j=t;j<DVAL;j+=32)out[b+j]=__fmul_rn(__fmul_rn(x[b+j],inv),SCALEVAL);
}
int n=in0->num/DVAL;
decode_norm<<<n,(n<8?128:n<16?64:32)>>>(in0_p,in1_p,out0_p);
CHECK(cudaGetLastError()==0);
""".replace("DVAL",str(d)).replace("EPSVAL",str(float(m.variance_epsilon if type(m) is Qwen3RMSNorm else m.eps))+'f').replace("SCALEVAL","__fadd_rn(1.f,w[j])" if q else "w[j]")
        def apply(x):
            if not _eligible(x,w,m,d,torch):return old(x)
            stats[0]+=1
            # jt.code creates a new tensor here. It never aliases the caller's
            # input or scale, so stopping its gradient needs no detach clone.
            y = jt.code(x.shape, 'float32', [x.contiguous(), w], backend='cuda', cuda_src=src)
            return y.stop_grad() if y.requires_grad else y
        entries.append((m,'forward',apply))
    for m in text.modules():
        if type(m) in (Qwen3_5RMSNorm,Gemma4RMSNorm,Qwen3RMSNorm):patch(m)
    with _temporary(entries):
        yield stats
