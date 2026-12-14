"""Frozen Gemma 4 E2B text layers for the single-process GRPO and GSPO benchmark."""
import functools
import hashlib
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from fixed_training import _temporary
from smol_frozen import _frozen, _replace

_SOURCE = 'dec6d7f852f814e882e0977bf98c79217589f24b3ff5f7790bb2a3c91cda80e2'


def _check(text, source):
    if hashlib.sha256(Path(source).read_bytes()).hexdigest() != _SOURCE:
        raise RuntimeError("Unexpected Gemma source")
    if len(text.layers) != 35 or any(
        p.requires_grad for tree in (text.layers, text.per_layer_projection_norm) for p in tree.parameters()
    ):
        raise RuntimeError("Expected frozen Gemma 4 E2B text blocks")


def _norm_entries(text, torch, jt):
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm
    def patch(module):
        if type(module) is not Gemma4RMSNorm or any(p.requires_grad for p in module.parameters()):
            raise RuntimeError("Expected a frozen RMSNorm")
        forward=module.forward
        @functools.wraps(forward)
        def ordered(x):
            d=x.shape[-1]
            if ((module.with_scale and module.weight.requires_grad) or x.requires_grad or x.device.type!='cuda' or x.dtype!=torch.float32
                    or d not in (256,512,1536) or x.numel()<4*d or x.numel()>2**31-1):
                return forward(x)
            if module.with_scale:
                assert module.weight.dtype==torch.float32 and module.weight.numel()==d and module.weight.device==x.device
            w=module.weight if module.with_scale else torch.ones((d,),device='cuda',dtype=torch.float32)
            return jt.code(x.shape,'float32',[x.contiguous(),w.contiguous()],backend='cuda',cuda_src=r"""
__global__ void llama_ordered(const float *x,const float* w,float *y,float eps) {
    const int lane=threadIdx.x;
    const int base=blockIdx.x*CHANNELS;
    float partial[4]={0.f,0.f,0.f,0.f};
    for (int j=lane*4;j<CHANNELS;j+=4*blockDim.x){
        #pragma unroll
        for(int i=0;i<4;++i) {
            float v=x[base+j+i];
            partial[i]=__fadd_rn(partial[i],__fmul_rn(v,v));
        }
    }
    float sum=__fadd_rn(__fadd_rn(__fadd_rn(partial[0],partial[1]),partial[2]),partial[3]);
    __shared__ float buf[128];
    buf[lane]=sum;
    __syncthreads();
    for(int gap=blockDim.x/2;gap>=32;gap/=2){
        if(lane<gap)buf[lane]=__fadd_rn(buf[lane],buf[lane+gap]);
        __syncthreads();
    }
    if(lane>=32)return;
    sum=buf[lane];
    for (int k=1;k<32;k*=2) sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,k));
    const float inv=rsqrtf(__fadd_rn(__fmul_rn(__shfl_sync(0xffffffffu,sum,0),1.f/CHANNELS.f),eps));
    for(int j=lane;j<CHANNELS;j+=32) y[base+j]=__fmul_rn(w[j],__fmul_rn(x[base+j],inv));
}
int rows=in0->num/CHANNELS;
llama_ordered<<<rows,(rows<8?128:rows<16?64:32)>>>(in0_p,in1_p,out0_p,EPS);
CHECK(cudaGetLastError()==0);
""".replace('EPS',str(float(module.eps))+'f').replace('CHANNELS',str(d))).detach()
        return module, "forward", ordered

    yield patch(text.per_layer_projection_norm)
    for m in text.layers.modules():
        if type(m) is Gemma4RMSNorm:
            yield patch(m)


@contextmanager
def _attention(text, torch, jt):
    from transformers.models.gemma4 import modeling_gemma4 as llama
    old = llama.eager_attention_forward
    if (getattr(old, "__module__", None) != llama.__name__ or
            getattr(old, "__name__", None) != "eager_attention_forward" or hasattr(old, "__wrapped__")):
        raise RuntimeError("Unexpected attention owner")
    owners={id(layer.self_attn) for layer in text.layers}
    assert all(not p.requires_grad for layer in text.layers for p in layer.self_attn.parameters())
    calls=[0]
    @functools.wraps(old)
    def direct(module,query,key,value,attention_mask,dropout=0.,scaling=None,softcap=None,**kwargs):
        if (id(module) not in owners or dropout or module.num_key_value_groups!=8 or scaling!=1 or softcap is not None
                or any(t.requires_grad or t.dtype!=torch.float32 or t.device.type!='cuda'
                       or tuple(t.shape)[2:]!=tuple(query.shape)[2:] for t in (query,key,value))
                or query.ndim!=4 or query.shape[-1] not in (256,512) or key.shape[1]!=1 or tuple(query.shape[:3]) != (2,8,9)
                or tuple(key.shape[:2]) != (2,1) or key.shape != value.shape):
            return old(module,query,key,value,attention_mask,scaling=scaling,softcap=softcap,dropout=dropout,**kwargs)
        b,h,n,d=query.shape
        calls[0]+=1
        key=llama.repeat_kv(key,8)
        value=llama.repeat_kv(value,8)
        scores=jt.code((b,h,n,n),'float32',[query.contiguous(),key.contiguous()],backend='cuda',cuda_src=r"""
__global__ void short_dot(const float* q,const float* k,float* out,int n,int total,int d){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    int row=i/n, col=(row/n)*n+i%n;
    float sums[4]={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int j=0;j<d/4;j++){
        #pragma unroll
        for(int s=0;s<4;s++){
            int t=j+(d/4)*s;
            sums[s]=__fmaf_rn(q[row*d+t],k[col*d+t],sums[s]);
        }
    }
    float total_dot=__fadd_rn(__fadd_rn(__fadd_rn(sums[0],sums[1]),sums[2]),sums[3]);
    out[i]=total_dot;
}
int n=in0->shape[2],d=in0->shape[3],total=in0->num/d*n;
short_dot<<<(total+127)/128,128>>>(in0_p,in1_p,out0_p,n,total,d);
CHECK(cudaGetLastError()==0);
""").detach()
        if attention_mask is not None:scores=scores+attention_mask
        weights=torch.nn.functional.softmax(scores,dim=-1,dtype=torch.float32)
        return (weights@value).transpose(1,2).contiguous(),weights
    with _replace(llama, "eager_attention_forward", old, direct):
        yield calls


@contextmanager
def frozen_gemma(text, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    if namespace_owner(torch) is not jt or version("transformers") != "5.9.0":
        raise RuntimeError("Expected pinned Jittor environment")
    _check(text, gemma.__file__)
    entries = list(_norm_entries(text, torch, jt))
    entries.extend((block, "forward", _frozen(block, torch)) for block in text.layers)
    with _temporary(entries), _attention(text, torch, jt) as calls:
        yield calls
    if not calls[0]:
        raise RuntimeError("Expected short Gemma attention was not executed")
