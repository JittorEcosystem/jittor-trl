"""Shared benchmark operations. The caller owns model and source checks."""
import math


def frozen_rms(x, w, eps, torch, jt):
    """Frozen FP32 RMS normalization with a four-channel reduction."""
    d = x.shape[-1]
    eps = float(eps)
    if (not 0 < d <= 16384 or tuple(w.shape) != (d,)
            or not 0 < x.numel() < 2**31 or x.numel() % d
            or w.device != x.device or x.device.type != "cuda"
            or w.dtype != torch.float32 or x.dtype != torch.float32
            or x.requires_grad or w.requires_grad or not math.isfinite(eps) or eps < 0):
        raise ValueError("Expected compatible, frozen CUDA FP32 tensors")
    return jt.code(x.shape, 'float32', [x.contiguous(), w.contiguous()], backend='cuda', cuda_src=r"""
__global__ void frozen_rms(const float *x,const float* w,float *y,float eps) {
    const int lane=threadIdx.x;
    const int base=blockIdx.x*CHANNELS;
    float partial[4]={0.f,0.f,0.f,0.f};
    for (int j=lane*4;j<CHANNELS;j+=4*blockDim.x){
        #pragma unroll
        for(int i=0;i<4 && j+i<CHANNELS;++i) {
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
frozen_rms<<<rows,(rows<8?128:rows<16?64:32)>>>(in0_p,in1_p,out0_p,EPS);
CHECK(cudaGetLastError()==0);
""".replace('EPS', str(eps)+'f').replace('CHANNELS', str(d))).detach()


def axis_positions(torch, table, position_ids, padding):
    """Sum independent coordinate embeddings, then zero padded positions."""
    axes = table.shape[0]
    if axes < 1 or position_ids.shape[-1] != axes or tuple(padding.shape) != tuple(position_ids.shape[:-1]):
        raise ValueError("Incompatible coordinate axes or padding")
    ids = position_ids.clamp(min=0).long()
    values = torch.nn.functional.embedding(ids[..., 0], table[0])
    for axis in range(1, axes):
        values = values + torch.nn.functional.embedding(ids[..., axis], table[axis])
    return torch.where(padding.unsqueeze(-1), 0.0, values)
