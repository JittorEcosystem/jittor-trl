"""Optional Qwen3.5 FP32 blockwise CUDA forward for standalone TRL benchmarks.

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
    return (len(shape) == 4 and shape[0] in (1, 2, 4) and 1 <= shape[1] <= 256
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
    def normalize(x,scale):
        B,N,H,D=x.shape
        return jt.code((B,H,N,D),'float32',[x.contiguous()],cuda_src=r"""
__global__ void qk_layout(const float* in,float* out,int n,int h,float scale){
    const int row=blockIdx.x, lane=threadIdx.x;
    const int dest=(row/(n*h)*h+row%h)*n+(row/h)%n;
    float vals[4];
    float sum=0;
    #pragma unroll
    for(int i=0;i<4;i++){
        float x=in[row*128+lane+32*i];
        vals[i]=x;
        sum=__fadd_rn(sum,__fmul_rn(x,x));
    }
    for(int step=1;step<32;step*=2)
        sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,step));
    const float inv=rsqrtf(__fadd_rn(__shfl_sync(0xffffffffu,sum,0),1.e-6f));
    #pragma unroll
    for(int i=0;i<4;i++)
        out[dest*128+lane+32*i]=__fmul_rn(__fmul_rn(vals[i],inv),scale);
}
qk_layout<<<in0->num/128,32>>>(in0_p,out0_p,in0->shape[1],in0->shape[2],SCALE);
CHECK(cudaGetLastError()==0);
""".replace("SCALE",str(scale)+"f"),backend='cuda').detach()
    q,k=normalize(query,1/(128**.5)),normalize(key,1.0)
    v,b,decay=[x.transpose(1,2).contiguous() for x in (value,beta,g)]
    # Match the original 64-token block layout, including its partial tail.
    pad=(-n)%64
    if pad:
        from torch.nn.functional import pad as fill
        q,k,v=(fill(x,(0,0,0,pad)) for x in (q,k,v))
        b,decay=(fill(x,(0,pad)) for x in (b,decay))
    result=[]
    state=None
    for start in range(0,n,64):
        end=start+64
        y,state=_chunk(jt,q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],
                       b[:,:,start:end],decay[:,:,start:end],state,end<n or output_final_state)
        result.append(y)
    return torch.cat(result,dim=2)[:,:,:n].transpose(1,2).contiguous(),state


def _chunk(jt,q,k,v,b,decay,state,keep):
    assert q.shape[2] == k.shape[2] == 64
    b = b.unsqueeze(-1)
    decay = decay.cumsum(dim=-1)
    weights = (decay.unsqueeze(-1) - decay.unsqueeze(-2)).tril().exp().tril()
    power = -(((k * b) @ k.transpose(-1, -2)) * weights).tril(-1)
    # Each block solves one unit lower triangular system, one column per lane.
    assert not power.requires_grad and power.device.type=='cuda'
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
    transformed=inverse @ (v*b)
    if state is not None:
        kcum=inverse @ (k*b*decay.exp().unsqueeze(-1))
        transformed=transformed-kcum @ state
    result=((q @ k.transpose(-1,-2))*weights) @ transformed
    if state is not None:
        result=(q*decay.exp().unsqueeze(-1)) @ state + result
    if not keep:
        return result,None
    factors=(decay[:,:,-1:]-decay).exp().unsqueeze(-1)
    update=(k*factors).transpose(-1,-2) @ transformed
    if state is not None:
        update=state*decay[:,:,-1:].exp().unsqueeze(-1)+update
    return result,update
