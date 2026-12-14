"""Optional Qwen3.5 FP32 short-sequence CUDA forward for standalone TRL benchmarks.

Only frozen text blocks, never an existing recurrence state or packed batch.
The public model and global Transformers functions remain untouched.
"""
from contextlib import contextmanager
from hashlib import sha256
from importlib.metadata import version
import inspect
from pathlib import Path

_RULE = "1066875a52cdd601582d9b3b8ebb31aa6a3d563de5dc34eb500ae860febbc7d0"
_KEYS = {"beta", "g", "initial_state", "output_final_state", "use_qk_l2norm_in_kernel", "cu_seqlens"}


def _eligible(torch, q, k, v, kw):
    if (kw.keys() - _KEYS or kw.get("initial_state") is not None
            or kw.get("cu_seqlens") is not None or kw.get("use_qk_l2norm_in_kernel") is not True
            or type(kw.get("output_final_state", False)) is not bool):
        return False
    tensors = (q, k, v, kw.get("g"), kw.get("beta"))
    if any(not isinstance(t, torch.Tensor) or t.dtype != torch.float32 or t.requires_grad
           or t.device.type != "cuda" or t.device != q.device for t in tensors):
        return False
    shape = tuple(q.shape)
    return (len(shape) == 4 and shape[0] in (1, 2) and shape[1] in (254, 255, 256)
            and shape[2:] == (16, 128) and tuple(k.shape) == tuple(v.shape) == shape
            and tuple(kw["beta"].shape) == tuple(kw["g"].shape) == shape[:-1])


@contextmanager
def _replace(layers, original, replacement):
    if not layers or any(m.chunk_gated_delta_rule is not original for m in layers):
        raise RuntimeError("Unexpected DeltaNet function owner")
    installed = []
    try:
        for m in layers:
            m.chunk_gated_delta_rule = replacement
            installed.append(m)
        yield
    finally:
        conflict = False
        for m in reversed(installed):
            if m.chunk_gated_delta_rule is replacement:
                m.chunk_gated_delta_rule = original
            else:
                conflict = True
        if conflict:
            raise RuntimeError("DeltaNet function owner changed")


@contextmanager
def short_delta(*models):
    import jittor as jt
    import torch
    from jittor.compat.torch.publication import namespace_owner
    from transformers.models.qwen3_5 import modeling_qwen3_5 as module

    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090":
        raise RuntimeError("This validation path requires a single RTX 4090")
    fn = module.torch_chunk_gated_delta_rule
    if (namespace_owner(torch) is not jt or version("transformers") != "5.9.0"
            or version("trl") != "0.29.1" or fn.__module__ != module.__name__
            or sha256(inspect.getsource(fn).encode()).hexdigest() != _RULE):
        raise RuntimeError("Expected pinned Qwen3.5 Torch fallback")
    layers = {id(m): m for model in models for m in model.modules()
              if type(m) is module.Qwen3_5GatedDeltaNet}
    if any(p.requires_grad for layer in layers.values() for p in layer.parameters()):
        raise RuntimeError("Expected frozen DeltaNet layers")
    stats = dict(used=0, original=0, source=sha256(Path(__file__).read_bytes()).hexdigest())

    def dispatch(q, k, v, *args, **kwargs):
        if args or not _eligible(torch, q, k, v, kwargs):
            stats["original"] += 1
            return fn(q, k, v, *args, **kwargs)
        stats["used"] += 1
        return _short(q, k, v, **kwargs)

    with _replace(list(layers.values()), fn, dispatch):
        yield stats


def _short(query, key, value, g, beta, initial_state=None, output_final_state=False,
          use_qk_l2norm_in_kernel=False, **kwargs):
    import torch
    n = query.shape[1]
    assert 1 <= n <= 256 and initial_state is None
    assert kwargs.get('cu_seqlens') is None
    assert all(t.dtype == torch.float32 and not t.requires_grad for t in (query, key, value, g, beta))
    import jittor as jt
    assert use_qk_l2norm_in_kernel and query.shape[-1]==key.shape[-1]==128
    assert tuple(query.shape)==tuple(key.shape) and query.device.type==key.device.type=='cuda'
    from transformers.models.qwen3_5.modeling_qwen3_5 import l2norm
    # For a single transposed sequence, sum four channels per lane, then
    # combine adjacent lane groups. Keep the normal reduction for paired rows.
    def normalize(x):
        if x.shape[0] != 1:
            return l2norm(x, dim=-1, eps=1.e-6)
        return jt.code(x.shape,'float32',[x.contiguous()],backend='cuda',cuda_src=r"""
__global__ void ordered_l2(const float* x,float* y){
    int i=blockIdx.x*128+threadIdx.x;
    float a=0;
    #pragma unroll
    for(int t=0;t<128;t+=32)a=__fadd_rn(a,__fmul_rn(x[i+t],x[i+t]));
    #pragma unroll
    for(int h=1;h<32;h*=2)a=__fadd_rn(a,__shfl_down_sync(0xffffffffu,a,h));
    float c=rsqrtf(__fadd_rn(__shfl_sync(0xffffffffu,a,0),1e-6f));
    for(int t=0;t<128;t+=32)y[i+t]=__fmul_rn(x[i+t],c);
}
ordered_l2<<<in0->num/128,32>>>(in0_p,out0_p);
CHECK(cudaGetLastError()==0);
""").detach()

    q, k = normalize(query), normalize(key)
    p=(-n)%64
    def prepare(x):
        r=x.transpose(1,2).contiguous()
        tail=tuple(r.shape[3:])
        if p:r=torch.nn.functional.pad(r,(0,0,0,p) if tail else (0,p))
        return r.reshape(r.shape[0],r.shape[1],-1,64,*tail)
    q,k,v,b,g=map(prepare,(q,k,value,beta,g))
    q=q*(1/128**.5)
    b=b.unsqueeze(-1)
    decay=g.cumsum(dim=-1)
    weights=(decay.unsqueeze(-1)-decay.unsqueeze(-2)).tril().exp().tril()
    power=-(((k*b)@k.transpose(-1,-2))*weights).tril(-1)
    inverse=jt.code(power.shape,'float32',[power.contiguous()],cuda_src=r"""
__global__ void solve_lower(const float* x,float* out,int n){
    const int c=threadIdx.x;
    const int offset=blockIdx.x*n*n;
    __shared__ float lower[64][64];
    for(int i=0;i<n;++i){
        if(c<n) lower[i][c]=x[offset+i*n+c];
    }
    __syncthreads();
    for(int i=1;i<n;++i){
        float acc[4]={0.f,0.f,0.f,0.f};
        if(c<i){
            for(int k=0;k<i;++k){
                const float p=__fmul_rn(x[offset+i*n+k],lower[k][c]);
                acc[k&3]=__fadd_rn(acc[k&3],p);
            }
            const float total=__fadd_rn(__fadd_rn(__fadd_rn(acc[0],acc[1]),acc[2]),acc[3]);
            lower[i][c]=__fadd_rn(lower[i][c],total);
        }
        __syncthreads();
    }
    if(c<n){
        for(int i=0;i<n;++i)
            out[offset+i*n+c]=i==c?1.f:lower[i][c];
    }
}
const int n=in0->shape[in0->shape.size()-1];
solve_lower<<<in0->num/(n*n),64>>>(in0_p,out0_p,n);
CHECK(cudaGetLastError()==0);
""",backend='cuda').detach()
    outputs=[]
    values=inverse@(v*b)
    kc=inverse@(k*b*decay.exp().unsqueeze(-1))
    state=None
    for i in range((n+63)//64):
        qi,ki,vi,di=q[:,:,i],k[:,:,i],values[:,:,i],decay[:,:,i]
        if state is not None:vi=vi-kc[:,:,i]@state
        y=((qi@ki.transpose(-1,-2))*weights[:,:,i])@vi
        if state is not None:y=(qi*di.exp().unsqueeze(-1))@state+y
        outputs.append(y)
        if i+1<(n+63)//64 or output_final_state:
            upd=(ki*(di[:,:,-1:]-di).exp().unsqueeze(-1)).transpose(-1,-2)@vi
            state=upd if state is None else state*di[:,:,-1:].exp().unsqueeze(-1)+upd
    return torch.cat(outputs,dim=2)[:,:,:n].transpose(1,2).contiguous(),state if output_final_state else None
