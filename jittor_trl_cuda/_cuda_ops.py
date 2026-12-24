"""First-order CUDA operations on finite TRL logits. No model-specific routes."""
from . import _count


def _amp_score(torch, x):
    """CUDA autocast promotes log_softmax and cross entropy to float32."""
    return (x.dtype in (torch.float16, torch.bfloat16)
            and x.device.type == "cuda" and torch.is_autocast_enabled())


def operation(torch, jt, *, causal=False, ordered=False, log_softmax=False, tokenwise=False):
    if tokenwise and (not causal or ordered or not log_softmax):
        raise ValueError("Tokenwise mode requires shifted log_softmax without sequence reduction")
    class Selected(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, ids):
            ids = (ids[:, 1:] if causal else ids).contiguous()
            x = x.contiguous()
            fp32 = x.dtype == torch.float32
            # Capture the forward policy. Backward may run outside autocast.
            ctx.amp_score = _amp_score(torch, x)
            if ctx.amp_score:
                _count("amp_logp")
            # Low precision TRL uses log_softmax, with the subtraction before
            # rounding. FP32 uses gather and logsumexp. Keep these distinct.
            if ordered and fp32 and not log_softmax and x.shape[-1] % 4 == 0 and x.shape[-1] >= 8192:
                scores, norm, invalid = selected_rows(jt, x, ids, shifted=causal)
                if invalid.max().item():
                    raise IndexError("Target token outside vocabulary")
                ctx.save_for_backward(x, ids, norm, norm)
                return sequence_sum(scores, torch, jt) if causal else scores
            warp = not fp32 and x.shape[-1] <= 1024
            _count("logp")
            scores, norm, maxima, invalid = jt.code(
                [ids.shape] * 4, ["float32" if ctx.amp_score else x.dtype, "float32", "float32", "int32"], [x, ids],
                backend="cuda", cuda_src=r"""
__global__ void trl_logp(const in0_type *x,const long long *ids,out0_type *y,
                         float *norm,float *maxima,int *invalid,int width,int length) {
    int r=blockIdx.x,t=threadIdx.x;
    // One target per block. A skipped row must initialize every output
    // before the uniform return, including scratch used by autograd.
    long long idx=ids[r];
    if(idx<0 || idx>=width){
        if(t==0){
            invalid[r]=!(SHIFTED && idx==-100);
            y[r]=out0_type(0.f);
            norm[r]=maxima[r]=0.f;
        }
        return;
    }
    const in0_type *row=x+(SHIFTED ? r+r/(length-1) : r)*width;
    __shared__ float a[256];
    float mx=-INFINITY;
    for(int i=t;i<width;i+=blockDim.x)mx=fmaxf(mx,float(row[i]));
    a[t]=mx;
    __syncthreads();
    for(int h=blockDim.x/2;h;h>>=1){
        if(t<h)a[t]=fmaxf(a[t],a[t+h]);
        __syncthreads();
    }
    mx=a[0];
    __syncthreads();
    ACC_T z=0;
    for(int i=t;i<width;i+=blockDim.x)z+=expf(float(row[i])-mx);
    a[t]=z;
    __syncthreads();
    for(int h=blockDim.x/2;h;h>>=1){
        if(t<h)a[t]+=a[t+h];
        __syncthreads();
    }
    if(t==0){
        float l=logf(a[0]);
        norm[r]=FP32_MODE ? mx+l : l;
        maxima[r]=mx;
        invalid[r]=0;
        float s=float(row[idx]);
        y[r]=out0_type(FP32_MODE ? s-(mx+l) : (s-mx)-l);
    }
}
trl_logp<<<in1->num,THREADS>>>(in0_p,in1_p,out0_p,out1_p,out2_p,out3_p,in0->shape[2],in0->shape[1]);
CHECK(cudaGetLastError()==0);
""".replace("THREADS", "32" if warp else "256").replace(
                "ACC_T", "float" if warp else "double").replace(
                "SHIFTED", str(causal).lower()).replace("FP32_MODE", "true" if fp32 and not log_softmax else "false"))
            if invalid.max().item():
                raise IndexError("Target token outside vocabulary")
            ctx.save_for_backward(x, ids, norm, maxima)
            if tokenwise:
                return scores
            if causal and ordered:
                return sequence_sum(scores, torch, jt)
            return scores.sum(-1) if causal else scores

        @staticmethod
        def backward(ctx, grad):
            x, ids, norm, maxima = ctx.saved_tensors
            dx = _selected_backward(torch, jt, x, ids, norm, maxima, grad, causal, log_softmax, ctx.amp_score, tokenwise)
            return dx, None
    if not (causal and ordered and not log_softmax):
        return Selected.apply

    def ordered_batch(x, ids):
        if (getattr(x, "requires_grad", True) or x.dtype != torch.float32
                or x.shape[-1] < 8192 or x.shape[-1] % 4):
            return Selected.apply(x, ids)
        # Frozen scoring does not need the backward context, which otherwise
        # retains the full vocabulary tensor for every pending batch.
        with torch.no_grad():
            scores, _, invalid = selected_rows(jt, x.contiguous(), ids[:, 1:].contiguous(), shifted=True)
            if invalid.max().item():
                raise IndexError("Target token outside vocabulary")
            total = sequence_sum(scores, torch, jt)
            total.sync()
            _count("detached_sequence_score")
            return total.detach()

    return ordered_batch



def _selected_backward(torch, jt, x, ids, norm, maxima, grad, causal, log_softmax, amp_score=False, tokenwise=False):
    _count("logp_backward")
    dx = jt.code(x.shape, x.dtype, [x, ids, norm, grad.contiguous(), maxima],
                 backend="cuda", cuda_src=r"""
__global__ void trl_dx(const in0_type *x,const long long *ids,const float *n,
                       const in3_type *g,const float *mx,out0_type *dx,int width,int count,int length){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int r=i/width;
    int b=r/length, k=SHIFTED ? r-b : r;
    if(SHIFTED && (r%length==length-1 || ids[k]==-100)){
        dx[i]=out0_type(0.f);
        return;
    }
    float v=float(g[GRAD_ROW]);
    float value=float(x[i]);
    float logp=FP32_MODE ? value-n[k] : float(LOGP_TYPE((value-mx[k])-n[k]));
    dx[i]=out0_type(__fsub_rn(i-r*width==ids[k]?v:0.f,__fmul_rn(v,expf(logp))));
}
trl_dx<<<(in0->num+255)/256,256>>>(in0_p,in1_p,in2_p,in3_p,in4_p,out0_p,in0->shape[2],in0->num,in0->shape[1]);
CHECK(cudaGetLastError()==0);
""".replace("SHIFTED", str(causal).lower()).replace(
        "FP32_MODE", str(x.dtype == torch.float32 and not log_softmax).lower()).replace(
        "LOGP_TYPE", "float" if amp_score else "in0_type").replace(
        "GRAD_ROW", "k" if tokenwise else ("b" if causal else "r")))
    return dx


def entropy(torch, jt, original):
    def row_entropy(logits, chunk_size=128):
        x = logits
        if (chunk_size != 128 or (torch.is_grad_enabled() and x.requires_grad)
                or x.dtype not in (torch.float32, torch.float16, torch.bfloat16)
                or x.device.type != "cuda" or x.ndim < 2 or min(x.shape) <= 0
                or x.numel() > 2**31 - 512):
            return original(logits, chunk_size)
        warp = x.dtype != torch.float32 and x.shape[-1] <= 1024
        _count("entropy")
        return jt.code(list(x.shape[:-1]), x.dtype, [x.detach().contiguous()],
                       backend="cuda", cuda_src=r"""
__global__ void trl_entropy(const in0_type *in,out0_type *out,int v){
    int t=threadIdx.x,r=blockIdx.x;
    const in0_type *a=in+r*v;
    __shared__ float buf[256];
    float m=-INFINITY;
    for(int i=t;i<v;i+=blockDim.x)m=fmaxf(m,float(a[i]));
    buf[t]=m;
    __syncthreads();
    for(int d=blockDim.x/2;d;d>>=1){
        if(t<d)buf[t]=fmaxf(buf[t],buf[t+d]);
        __syncthreads();
    }
    m=buf[0];
    __syncthreads();
    ACC_T z=0;
    for(int i=t;i<v;i+=blockDim.x)z+=expf(float(a[i])-m);
    buf[t]=z;
    __syncthreads();
    for(int d=blockDim.x/2;d;d>>=1){
        if(t<d)buf[t]+=buf[t+d];
        __syncthreads();
    }
    float l=logf(buf[0]);
    __syncthreads();
    float h=0;
    for(int i=t;i<v;i+=blockDim.x){
        float logp=float(in0_type((float(a[i])-m)-l));
        float prob=float(in0_type(expf(logp)));
        h-=float(in0_type(prob*logp));
    }
    buf[t]=h;
    __syncthreads();
    for(int d=blockDim.x/2;d;d>>=1){
        if(t<d)buf[t]+=buf[t+d];
        __syncthreads();
    }
    if(!t)out[r]=out0_type(buf[0]);
}
trl_entropy<<<out0->num,THREADS>>>(in0_p,out0_p,in0->num/out0->num);
CHECK(cudaGetLastError()==0);
""".replace("THREADS", "32" if warp else "256").replace(
            "ACC_T", "float" if warp else "double")).detach()
    return row_entropy



def sequence_sum(scores, torch, jt):
    if (scores.ndim != 2 or scores.dtype != torch.float32 or scores.device.type != "cuda"
            or not 128 <= scores.shape[1] <= 512 or not 0 < scores.numel() < 2**31):
        return scores.sum(-1)
    # Called only inside the selected-logp autograd function. Its existing
    # backward broadcasts the upstream scalar over every unmasked token.
    _count("sequence_sum")
    return jt.code([scores.shape[0]], "float32", [scores.contiguous()], backend="cuda", cuda_src=r"""
__global__ void trl_sequence_sum(const float* x, float* y, int n) {
    int r=blockIdx.x, t=threadIdx.x;
    x+=r*n;
    int offset=int((reinterpret_cast<unsigned long long>(x)/sizeof(float))%4);
    int prefix=(4-offset)%4;
    int end=prefix+((n-prefix)/4)*4;
    float p[4]={0.f,0.f,0.f,0.f};
    if(t>=offset && t<offset+prefix)p[0]=x[t-offset];
    for(int j=prefix+4*t;j<end;j+=128){
        #pragma unroll
        for(int c=0;c<4;++c)p[c]=__fadd_rn(p[c],x[j+c]);
    }
    if(t<n-end)p[0]=__fadd_rn(p[0],x[end+t]);
    float total=__fadd_rn(__fadd_rn(__fadd_rn(p[0],p[1]),p[2]),p[3]);
    for(int gap=1;gap<32;gap*=2)total=__fadd_rn(total,__shfl_down_sync(0xffffffffu,total,gap));
    if(!t)y[r]=total;
}
trl_sequence_sum<<<in0->shape[0],32>>>(in0_p,out0_p,in0->shape[1]);
CHECK(cudaGetLastError()==0);
""")



def selected_rows(jt, x, ids, *, shifted=True):
    """One block per target. Only shifted labels may ignore -100."""
    _count("ordered_logp" if shifted else "ordered_token_logp")
    return jt.code([ids.shape] * 3, ["float32", "float32", "int32"], [x, ids],
                   backend="cuda", cuda_src=r"""
__global__ void selected_rows(const float *x, const long long *ids, float *scores,
                              float *norm, int *invalid, int width, int stride, int parts) {
    int r=blockIdx.x,t=threadIdx.x;
    const float *row=x+(SHIFTED ? r+r/stride : r)*width;
    __shared__ float tmp[512];
    long long idx=ids[r];
    if(SHIFTED && idx==-100) {
        if(t==0){scores[r]=norm[r]=0.f;invalid[r]=0;}
        return;
    }
    float mx=-INFINITY;
    for(int j=t;j<width;j+=512)mx=fmaxf(mx,row[j]);
    tmp[t]=mx;
    __syncthreads();
    for(int gap=256;gap;gap/=2){
        if(t<gap)tmp[t]=fmaxf(tmp[t],tmp[t+gap]);
        __syncthreads();
    }
    mx=tmp[0];
    __syncthreads();
    // Reproduce interleaved partial sums before the final warp reduction.
    __shared__ float partial[32];
    for(int part=0;part<parts;++part){
        float p[4]={0.f,0.f,0.f,0.f};
        for(int j=4*t+part*2048;j<width;j+=2048*parts){
            float4 v=make_float4(row[j],row[j+1],row[j+2],row[j+3]);
            p[0]=__fadd_rn(p[0],expf(v.x-mx));
            p[1]=__fadd_rn(p[1],expf(v.y-mx));
            p[2]=__fadd_rn(p[2],expf(v.z-mx));
            p[3]=__fadd_rn(p[3],expf(v.w-mx));
        }
        tmp[t]=__fadd_rn(__fadd_rn(__fadd_rn(p[0],p[1]),p[2]),p[3]);
        __syncthreads();
        for(int gap=256;gap>=32;gap/=2){
            if(t<gap)tmp[t]=__fadd_rn(tmp[t],tmp[t+gap]);
            __syncthreads();
        }
        if(t<32){
            float v=tmp[t];
            for(int gap=1;gap<32;gap*=2)v=__fadd_rn(v,__shfl_down_sync(0xffffffffu,v,gap));
            if(!t)partial[part]=v;
        }
        __syncthreads();
    }
    if(t>=32)return;
    float s=t<parts?partial[t]:0.f;
    for(int gap=1;gap<parts;gap*=2)s=__fadd_rn(s,__shfl_down_sync(0xffffffffu,s,gap));
    if(t==0){
        bool bad=idx<0 || idx>=width;
        invalid[r]=bad;
        float value=__fadd_rn(mx,logf(s));
        norm[r]=value;
        scores[r]=bad?0.f:__fsub_rn(row[idx],value);
    }
}
// TRL FP32 selective_log_softmax reduces one sequence at a time.
int width=in0->shape[2], rows=in1->shape[1], parts=1;
int work=(width+511)/512;
if(work>=256 && rows>0){
    int device,mp,threads;
    CHECK(cudaGetDevice(&device)==cudaSuccess);
    CHECK(cudaDeviceGetAttribute(&mp,cudaDevAttrMultiProcessorCount,device)==cudaSuccess);
    CHECK(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,device)==cudaSuccess);
    int target=mp*(threads/512);
    if(rows<=target){
        int count=(target+rows-1)/rows;
        if(count>(work+15)/16)count=(work+15)/16;
        if(count<(work+255)/256)count=(work+255)/256;
        // Keep the original single pass for grids beyond one warp.
        if(count<=32)parts=count;
    }
}
selected_rows<<<in1->num,512>>>(in0_p,in1_p,out0_p,out1_p,out2_p,width,rows,parts);
CHECK(cudaGetLastError()==0);
""".replace("SHIFTED", str(shifted).lower()))


def dual_scores(torch, jt):
    """Two independent shifted FP32 targets per row, with one shared normalizer."""
    class Dual(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, labels, chosen):
            x = x.contiguous()
            ids = labels[:, 1:].contiguous()
            targets = chosen[:, 1:].contiguous()
            _count("dual_scores")
            result, norm, invalid = jt.code(
                [list(ids.shape) + [2], list(ids.shape) + [2], ids.shape],
                ["float32", "float32", "int32"], [x, ids, targets], backend="cuda", cuda_src=r"""
__global__ void dual(const float* x,const long long* ids,const long long* targets,
                     float* out,float* norm,int* invalid,int n,int v,int chosen){
    int r=blockIdx.x,t=threadIdx.x;
    const float* row=x+(r+r/n)*v;
    __shared__ float s[256];
    float m=-INFINITY;
    for(int i=t;i<v;i+=256) m=fmaxf(m,row[i]);
    s[t]=m;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(t<d)s[t]=fmaxf(s[t],s[t+d]);
        __syncthreads();
    }
    m=s[0];
    __syncthreads();
    double z=0;
    for(int i=t;i<v;i+=256)z+=expf(row[i]-m);
    s[t]=z;
    __syncthreads();
    for(int d=128;d;d/=2){
        if(t<d)s[t]+=s[t+d];
        __syncthreads();
    }
    if(!t){
        long long a=ids[r], b=r<chosen?targets[r]:-100;
        bool va=a>=0 && a<v, vb=b>=0 && b<v;
        invalid[r]=(!va && a!=-100)||(!vb && b!=-100);
        float l=logf(s[0]);
        // Keep both terms. The two forward expressions round differently.
        norm[2*r]=m;
        norm[2*r+1]=l;
        out[2*r]=va?row[a]-(m+l):0.f;
        out[2*r+1]=vb?(row[b]-m)-l:0.f;
    }
}
dual<<<in1->num,256>>>(in0_p,in1_p,in2_p,out0_p,out1_p,out2_p,in1->shape[1],in0->shape[2],in2->num);
CHECK(cudaGetLastError()==0);
""")
            if invalid.max().item():
                raise IndexError("Target token outside vocabulary")
            ctx.save_for_backward(x, ids, targets, norm)
            return result

        @staticmethod
        def backward(ctx, grad):
            x, ids, targets, norm = ctx.saved_tensors
            _count("dual_scores_backward")
            dx = jt.code(x.shape, x.dtype, [x, ids, targets, norm, grad.contiguous()],
                         backend="cuda", cuda_src=r"""
__global__ void dual_grad(const float* x,const long long* ids,const long long* targets,
                          const float* norm,const float* g,float* dx,int n,int v,int chosen,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    int row=i/v, col=i%v, r=row-row/n;
    if(row%n==n-1){dx[i]=0.f;return;}
    long long a=ids[r], b=r<chosen?targets[r]:-100;
    float u=a==-100?0.f:g[2*r], w=b==-100?0.f:g[2*r+1];
    float m=norm[2*r], l=norm[2*r+1];
    float p=expf(__fsub_rn(x[i],__fadd_rn(m,l)));
    float da=__fsub_rn(col==a?u:0.f,__fmul_rn(u,p));
    if(b==-100){dx[i]=da;return;}
    // Cross entropy uses the saved log-softmax, not x - logsumexp(x).
    float q=expf(__fsub_rn(__fsub_rn(x[i],m),l));
    float db=__fmaf_rn(-w,q,col==b?w:0.f);
    dx[i]=__fadd_rn(da,db);
}
dual_grad<<<(in0->num+255)/256,256>>>(in0_p,in1_p,in2_p,in3_p,in4_p,out0_p,in0->shape[1],in0->shape[2],in2->num,in0->num);
CHECK(cudaGetLastError()==0);
""")
            return dx, None, None
    return Dual.apply
