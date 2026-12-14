"""Private single-process benchmark scope for frozen SmolVLM2 decoder blocks."""
import functools
import hashlib
from contextlib import contextmanager
from pathlib import Path

from fixed_training import _temporary


@contextmanager
def _replace(owner, name, expected, replacement):
    if getattr(owner, name) is not expected:
        raise RuntimeError("Unexpected attention owner")
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if getattr(owner, name) is not replacement:
            raise RuntimeError("Attention changed during benchmark")
        setattr(owner, name, expected)


def _norm_entries(text,torch,jt, *, include_final=False):
    from transformers.models.llama.modeling_llama import LlamaRMSNorm
    def patch(module):
        assert type(module) is LlamaRMSNorm and not module.weight.requires_grad
        forward=module.forward
        @functools.wraps(forward)
        def ordered(x):
            if (module.weight.requires_grad or x.requires_grad or x.device.type!='cuda' or x.dtype!=torch.float32
                    or x.shape[-1]!=2048 or x.numel()<16*2048):
                return forward(x)
            assert module.weight.dtype==torch.float32 and module.weight.numel()==2048 and module.weight.device==x.device
            return jt.code(x.shape,'float32',[x.contiguous(),module.weight.contiguous()],backend='cuda',cuda_src=r"""
__global__ void llama_ordered(const float *x,const float* w,float *y,float eps) {
    const int lane=threadIdx.x;
    const int base=blockIdx.x*2048;
    float partial[4]={0.f,0.f,0.f,0.f};
    for (int j=lane*4;j<2048;j+=128){
        #pragma unroll
        for(int i=0;i<4;++i) {
            float v=x[base+j+i];
            partial[i]=__fadd_rn(partial[i],__fmul_rn(v,v));
        }
    }
    float sum=__fadd_rn(__fadd_rn(__fadd_rn(partial[0],partial[1]),partial[2]),partial[3]);
    for (int k=1;k<32;k*=2) sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,k));
    const float inv=rsqrtf(__fadd_rn(__fmul_rn(__shfl_sync(0xffffffffu,sum,0),1.f/2048.f),eps));
    for(int j=lane;j<2048;j+=32) y[base+j]=__fmul_rn(w[j],__fmul_rn(x[base+j],inv));
}
llama_ordered<<<in0->num/2048,32>>>(in0_p,in1_p,out0_p,EPS);
CHECK(cudaGetLastError()==0);
""".replace('EPS',str(float(module.variance_epsilon))+'f')).detach()
        return module, "forward", ordered
    for block in text.layers:
        yield patch(block.input_layernorm)
        yield patch(block.post_attention_layernorm)
    if include_final:
        yield patch(text.norm)


@contextmanager
def _attention(text,torch,jt):
    from transformers.models.llama import modeling_llama as llama
    assert hashlib.sha256(Path(llama.__file__).read_bytes()).hexdigest()=='46d313ec0f1116bcc1bb7f2379467ab249c140415c64fb758e2d5915cd8b89a5'
    old=llama.eager_attention_forward
    if (getattr(old,"__module__",None)!=llama.__name__ or
            getattr(old,"__name__",None)!="eager_attention_forward" or hasattr(old,"__wrapped__")):
        raise RuntimeError("Unexpected attention owner")
    owners={id(layer.self_attn) for layer in text.layers}
    assert all(not p.requires_grad for layer in text.layers for p in layer.self_attn.parameters())
    calls=[0]
    @functools.wraps(old)
    def direct(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        if (id(module) not in owners or dropout or module.num_key_value_groups!=1 or scaling!=.125
                or any(t.requires_grad or t.dtype!=torch.float32 or t.device.type!='cuda'
                       or tuple(t.shape)!=tuple(query.shape) for t in (query,key,value))
                or query.ndim!=4 or tuple(query.shape[:2])!=(2,32) or query.shape[-1]!=64 or query.shape[2]!=9):
            return old(module,query,key,value,attention_mask,scaling,dropout=dropout,**kwargs)
        b,h,n,d=query.shape
        calls[0]+=1
        scores=jt.code((b,h,n,n),'float32',[query.contiguous(),key.contiguous()],backend='cuda',cuda_src=r"""
__global__ void short_dot(const float* q,const float* k,float* out,int n,int total){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    int row=i/n, col=(row/n)*n+i%n;
    float sums[4]={0.f,0.f,0.f,0.f};
    #pragma unroll
    for(int j=0;j<16;j++){
        #pragma unroll
        for(int s=0;s<4;s++){
            int t=j+16*s;
            sums[s]=__fmaf_rn(q[row*64+t],k[col*64+t],sums[s]);
        }
    }
    float total_dot=__fadd_rn(__fadd_rn(__fadd_rn(sums[0],sums[1]),sums[2]),sums[3]);
    out[i]=__fmul_rn(total_dot,0.125f);
}
int n=in0->shape[2],total=in0->num/64*n;
short_dot<<<(total+127)/128,128>>>(in0_p,in1_p,out0_p,n,total);
CHECK(cudaGetLastError()==0);
""").detach()
        if attention_mask is not None:scores=scores+attention_mask
        weights=torch.nn.functional.softmax(scores,dim=-1,dtype=torch.float32)
        return (weights@value).transpose(1,2).contiguous(),weights
    with _replace(llama, "eager_attention_forward", old, direct):
        yield calls


def _frozen(block, torch):
    original = block.forward

    def check(value):
        if isinstance(value, torch.Tensor):
            if value.requires_grad:
                raise RuntimeError("Frozen path received a trainable input")
        elif isinstance(value, (tuple, list)):
            for item in value:
                check(item)
        elif isinstance(value, dict):
            for item in value.values():
                check(item)

    @functools.wraps(original)
    def frozen(*args, **kwargs):
        check(args)
        check(kwargs)
        with torch.no_grad():
            return original(*args, **kwargs)
    return frozen


@contextmanager
def frozen_smol(text, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    from importlib.metadata import version
    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or len(text.layers) != 24 or any(p.requires_grad for p in text.layers.parameters())):
        raise RuntimeError("Expected the frozen SmolVLM2 decoder")
    entries = list(_norm_entries(text, torch, jt))
    entries.extend((block, "forward", _frozen(block, torch)) for block in text.layers)
    with _temporary(entries), _attention(text, torch, jt) as calls:
        yield calls
    if not calls[0]:
        raise RuntimeError("Expected short attention was not executed")
