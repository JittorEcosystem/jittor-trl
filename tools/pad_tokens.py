"""Opt-in, index-only CUDA token padding for TRL minibatches."""
def pad_tokens(batch, *, torch, padding_side="right", padding_value=0, pad_to_multiple_of=8):
    from trl.trainer.utils import pad
    def fallback():
        return pad(batch, padding_value=padding_value, padding_side=padding_side,
                   pad_to_multiple_of=pad_to_multiple_of)
    if (not isinstance(batch, (list, tuple)) or not 1 <= len(batch) <= 32
            or padding_side not in ("left", "right") or pad_to_multiple_of != 8
            or type(padding_value) is not int or padding_value not in (0, -100)
            or not all(x.ndim == 1 and x.dtype == torch.int64 and x.device.type == "cuda"
                       and x.device == batch[0].device and x.is_contiguous() and 0 < x.shape[0] < 65536
                       for x in batch)):
        return fallback()
    import sys
    jt = sys.modules.get("jittor")
    if jt is None or not all(isinstance(x, jt.Var) for x in batch):
        return fallback()
    width = ((max(x.shape[0] for x in batch) + 7) // 8) * 8
    params=','.join(f'const jittor::int64* p{i},int n{i}' for i in range(len(batch)))
    cases=''.join(f'case {i}: row=p{i}; size=n{i}; break;' for i in range(len(batch)))
    args=','.join(f'in{i}_p,in{i}->num' for i in range(len(batch)))
    shift='width-size' if padding_side=='left' else '0'
    cuda=f"""
__global__ void pad_seq({params},jittor::int64* out,int width){{
const jittor::int64* row=nullptr;
int size=0;
switch(blockIdx.x){{{cases}}}
for(int i=threadIdx.x;i<width;i+=blockDim.x){{
    int j=i-({shift});
    out[blockIdx.x*width+i]=(j>=0 && j<size)?row[j]:{padding_value};
}}
}}
pad_seq<<<{len(batch)},256>>>({args},out0_p,out0->shape[1]);
CHECK(cudaGetLastError()==0);
"""
    return jt.code((len(batch),width),'int64',batch,cuda_src=cuda,backend='cuda')
