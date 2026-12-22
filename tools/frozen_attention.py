"""Frozen short self-attention for CUDA benchmark experiments."""
import math


def eligible(q, k, v, groups, scale, mask, torch):
    if (not isinstance(scale, (float, int)) or not math.isfinite(scale)
            or not 0 < scale <= 1 or type(groups) is not int or groups < 1
            or len(q.shape) != 4 or len(k.shape) != 4
            or any(t.requires_grad or t.device != q.device or t.dtype != torch.float32
                   for t in (q, k, v)) or q.device.type != "cuda"):
        return False
    b, h, n, d = q.shape
    if (min(b, h, n, d) < 1 or n > 64 or d > 512 or d % 4 or h % groups
            or b * h * n * max(n, d) >= 2**31 - 128
            or tuple(k.shape) != (b, h // groups, n, d) or tuple(v.shape) != tuple(k.shape)):
        return False
    if mask is None:
        return True
    return (mask.device == q.device and mask.dtype == q.dtype and not mask.requires_grad
            and len(mask.shape) <= 4
            and all(a in (1, target) for a, target in zip(reversed(mask.shape), (n, n, h, b))))


def short_attention(q, k, v, groups, scale, mask, torch, jt):
    """Caller validates frozen FP32 inputs and additive mask with eligible()."""
    b, h, n, d = q.shape
    scores = jt.code((b, h, n, n), "float32", [q.contiguous(), k.contiguous()],
                     backend="cuda", cuda_src=r"""
__global__ void grouped_dot(const float* q,const float* k,float* out,int n,int total,int d,int groups){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=total)return;
    int row=i/n, col=(row/n/groups)*n+i%n;
    float sums[4]={0.f,0.f,0.f,0.f};
    for(int j=0;j<d/4;j++){
        #pragma unroll
        for(int s=0;s<4;s++){
            int t=j+(d/4)*s;
            sums[s]=__fmaf_rn(q[row*d+t],k[col*d+t],sums[s]);
        }
    }
    float dot=__fadd_rn(__fadd_rn(__fadd_rn(sums[0],sums[1]),sums[2]),sums[3]);
    out[i]=__fmul_rn(dot,SCALE);
}
int n=in0->shape[2],d=in0->shape[3],total=in0->num/d*n;
int groups=in0->shape[1]/in1->shape[1];
grouped_dot<<<(total+127)/128,128>>>(in0_p,in1_p,out0_p,n,total,d,groups);
CHECK(cudaGetLastError()==0);
""".replace("SCALE", str(float(scale))+"f")).detach()
    if mask is not None:
        scores = scores + mask
    weights = torch.nn.functional.softmax(scores, dim=-1, dtype=torch.float32)
    # Heads sharing the same values form adjacent rows of the same product.
    if groups == 1:
        result = weights @ v
    else:
        result = (weights.reshape(b, h // groups, groups*n, n) @ v).reshape(b, h, n, d)
    return result.transpose(1, 2).contiguous(), weights
