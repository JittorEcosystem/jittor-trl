"""FP32 selected log probabilities for first-order CUDA benchmarks."""


def selected_forward(jt, logits, ids, *, causal):
    """Take one target per row, optionally skipping each final prediction.

    Causal callers pass shifted labels, with -100 for ignored positions.
    Validate indices in the same kernel before dereferencing them.
    """
    scores, norms, invalid = jt.code(
        [ids.shape] * 3, ["float32", "float32", "int32"],
        [logits.contiguous(), ids], backend="cuda", cuda_src=r"""
__global__ void selected_forward(const float *x,const long long *ids,float *y,float *norm,int *invalid,int width,int length) {
    int r=blockIdx.x,t=threadIdx.x;
    const float *row=x+(CAUSAL ? r+r/(length-1) : r)*width;
    __shared__ float a[256];
    float mx=-INFINITY;
    for(int i=t;i<width;i+=256)mx=fmaxf(mx,row[i]);
    a[t]=mx;
    __syncthreads();
    for(int h=128;h;h>>=1){
        if(t<h)a[t]=fmaxf(a[t],a[t+h]);
        __syncthreads();
    }
    mx=a[0];
    __syncthreads();
    // Avoid losing small tail probabilities when one term is near one.
    double z=0;
    for(int i=t;i<width;i+=256)z+=expf(row[i]-mx);
    a[t]=z;
    __syncthreads();
    for(int h=128;h;h>>=1){
        if(t<h)a[t]+=a[t+h];
        __syncthreads();
    }
    if(t==0){
        float n=mx+logf(a[0]);
        norm[r]=n;
        long long idx=ids[r];
        bool bad=idx<0 || idx>=width;
        invalid[r]=bad && !(CAUSAL && idx==-100);
        y[r]=bad ? 0.f : row[idx]-n;
    }
}
selected_forward<<<in1->num,256>>>(in0_p,in1_p,out0_p,out1_p,out2_p,in0->shape[2],in0->shape[1]);
CHECK(cudaGetLastError()==0);
""".replace("CAUSAL", "true" if causal else "false"))
    if invalid.max().item():
        raise IndexError("Target token outside vocabulary")
    return scores, norms
