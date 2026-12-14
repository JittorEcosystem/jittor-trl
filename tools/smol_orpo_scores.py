"""Experimental fixed-shape SmolVLM2 ORPO benchmark on one RTX 4090.

Requires frozen text blocks and readout, with only the final text norm
trainable. Supports first-order gradients for causal, unweighted scores.
"""
from contextlib import contextmanager
import functools
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
import sys

from fixed_training import _temporary
from preference_scores import _HASHES


def _eligible(x, labels, torch, average, encoder):
    return (average is True and encoder is False and torch.is_grad_enabled()
            and tuple(x.shape) == (4, 256, 49280) and tuple(labels.shape) == (4, 256)
            and x.device.type == "cuda" and x.device == labels.device
            and x.dtype == torch.float32 and labels.dtype == torch.int64
            and x.requires_grad and not labels.requires_grad)


@contextmanager
def smol_orpo_scores(trainer, torch, jt):
    from jittor.compat.torch.publication import namespace_owner
    task = 'orpo'
    module = sys.modules.get('trl.experimental.orpo.orpo_trainer')
    model = trainer.model
    if (module is None or namespace_owner(torch) is not jt
            or version("trl") != "0.29.1" or version("transformers") != "5.9.0"
            or type(trainer) is not getattr(module, "ORPOTrainer", None)
            or model.config.model_type != "smolvlm" or torch.cuda.device_count() != 1
            or torch.cuda.get_device_name(0) != "NVIDIA GeForce RTX 4090"
            or sha256(Path(module.__file__).read_bytes()).hexdigest() != _HASHES[task]):
        raise RuntimeError("Unexpected ORPO stack")
    text = model.model.text_model
    trainable = [p for p in model.parameters() if p.requires_grad]
    if (len(trainable) != 1 or trainable[0] is not text.norm.weight
            or model.lm_head.bias is not None or tuple(model.lm_head.weight.shape) != (49280, 2048)
            or any(p.dtype != torch.float32 or p.device.type != 'cuda' for p in model.parameters())):
        raise RuntimeError("Expected CUDA FP32 final-norm training")
    entries = []
    def calc(x,jt,width,vec,order):
        return jt.code([4,256],'float32',[x],backend='cuda',cuda_src=r"""
__global__ void rownorm(const float *x,float *y){
    int t=threadIdx.x,r=blockIdx.x;
    x+=r*VOCAB;
    float mx=-INFINITY;
    __shared__ float tmp[WIDTH];
    for(int j=t;j<VOCAB;j+=WIDTH)mx=fmaxf(mx,x[j]);
    tmp[t]=mx;
    __syncthreads();
    for(int k=WIDTH/2;k>0;k/=2){
        if(t<k)tmp[t]=fmaxf(tmp[t],tmp[t+k]);
        __syncthreads();
    }
    mx=tmp[0];
    __syncthreads();
    float a[VEC]={};
    for(int j=t*VEC;j<VOCAB;j+=WIDTH*VEC){
        #pragma unroll
        for(int i=0;i<VEC;i++)a[i]=__fadd_rn(a[i],expf(x[j+i]-mx));
    }
    float v=a[0];
    for(int i=1;i<VEC;i++)v=__fadd_rn(v,a[i]);
    tmp[t]=v;
    __syncthreads();
    for(int k=WIDTH/2;k>=32;k/=2){
        if(t<k)tmp[t]=__fadd_rn(tmp[t],tmp[t+k]);
        __syncthreads();
    }
    if(t>=32)return;
    v=tmp[t];
    for(int i=0;i<5;i++)v=__fadd_rn(v,__shfl_down_sync(0xffffffffu,v,ORDER?(1<<i):(16>>i)));
    if(!t)y[r]=__fadd_rn(logf(v),mx);
}
rownorm<<<1024,WIDTH>>>(in0_p,out0_p);
CHECK(cudaGetLastError()==0);
""".replace('VOCAB',str(x.shape[2])).replace('WIDTH',str(width)).replace('VEC',str(vec)).replace('ORDER',str(order)))
    class Stream(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,labels):
            assert tuple(x.shape)==(4,256,49280) and x.dtype==torch.float32 and x.device.type=='cuda'
            assert tuple(labels.shape)==(4,256) and labels.dtype==torch.int64 and labels.device==x.device
            vocab=x.shape[2]
            ids=labels[:,1:].contiguous()
            assert ((ids==-100)|((ids>=0)&(ids<vocab))).all().item()
            safe=torch.where(ids==-100,0,ids)
            offsets=torch.arange(1024,dtype=torch.int64,device=x.device).reshape(4,256)[:,:-1]*vocab
            values=x.reshape(-1)[(safe+offsets).reshape(-1)].reshape(4,255)
            norms=calc(x.contiguous(),jt,512,4,1)[:,:-1].contiguous()
            ctx.save_for_backward(x,ids,norms)
            return jt.code([4],'float32',[((values-norms)*(ids!=-100)).contiguous()],backend='cuda',cuda_src=r"""
__global__ void score255(const float *x,float *y){
    int t=threadIdx.x,r=blockIdx.x;
    x+=255*r;
    float a[4]={};
    if(r && t>=4-r && t<4)a[0]=x[t+r-4];
    int n=(255-r)/4;
    for(int j=t;j<n;j+=32){
    #pragma unroll
    for(int i=0;i<4;i++)a[i]=__fadd_rn(a[i],x[r+4*j+i]);
    }
    int tail=r+4*n+t;
    if(tail<255)a[0]=__fadd_rn(a[0],x[tail]);
    float v=__fadd_rn(__fadd_rn(__fadd_rn(a[0],a[1]),a[2]),a[3]);
    for(int k=1;k<32;k*=2)v=__fadd_rn(v,__shfl_down_sync(0xffffffffu,v,k));
    if(!t)y[r]=v;
}
score255<<<4,32>>>(in0_p,out0_p);
CHECK(cudaGetLastError()==0);
""")
        @staticmethod
        def backward(ctx,g):
            x,ids,norms=ctx.saved_tensors
            assert tuple(g.shape)==(4,) and g.dtype==torch.float32
            out=jt.code(x.shape,'float32',[x.contiguous(),ids,norms,g.contiguous()],backend='cuda',cuda_src=r"""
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
            return out,None
    original = trainer.get_batch_logps

    @functools.wraps(original)
    def streamed(logits, labels, average_log_prob=False, is_encoder_decoder=False):
        if not _eligible(logits, labels, torch, average_log_prob, is_encoder_decoder):
            return original(logits, labels, average_log_prob=average_log_prob, is_encoder_decoder=is_encoder_decoder)
        return Stream.apply(logits, labels) / (labels[:, 1:] != -100).sum(-1)

    entries.append((trainer, 'get_batch_logps', streamed))
    class FixedHead(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x):
            return torch.nn.functional.linear(x.reshape(-1,2048),model.lm_head.weight).reshape(4,256,-1)
        @staticmethod
        def backward(ctx,g):
            mat=g.reshape(1,1024,49280).contiguous()
            mat.sync()
            y=torch.bmm(mat,model.lm_head.weight.unsqueeze(0))
            y.sync()
            return y.reshape(4,256,2048)
    original_head=model.lm_head.forward
    def materialized(x):
        if tuple(x.shape)==(4,256,2048) and x.dtype==torch.float32 and x.device.type=='cuda' and x.requires_grad:
            x=x.contiguous()
            x.sync()
            return FixedHead.apply(x)
        return original_head(x)
    entries.append((model.lm_head, "forward", materialized))
    assert not any(p.requires_grad for m in text.layers for p in m.parameters())
    def fold(m):
        original=m.forward
        assert not m.weight.requires_grad and m.bias is None and tuple(m.weight.shape)==(8192,2048)
        @functools.wraps(original)
        def block(x):
            if tuple(x.shape)!=(4,256,2048) or x.requires_grad or x.device.type!='cuda' or x.dtype!=torch.float32:
                return original(x)
            y=jt.nn.bmm_transpose(x.reshape(1,1024,2048),m.weight.unsqueeze(0))
            return y.reshape(4,256,8192)
        return (m,'forward',block)
    entries.extend(fold(m) for layer in text.layers for m in (layer.mlp.gate_proj,layer.mlp.up_proj))
    with _temporary(entries):
        yield
