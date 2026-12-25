"""Opt-in, index-only CUDA token padding for TRL minibatches."""
def pad_tokens(batch, *, torch, padding_side="right", padding_value=0, pad_to_multiple_of=8):
    from trl.trainer.utils import pad
    def fallback():
        return pad(batch, padding_value=padding_value, padding_side=padding_side,
                   pad_to_multiple_of=pad_to_multiple_of)
    if (not isinstance(batch, (list, tuple)) or not batch
            or padding_side not in ("left", "right") or (pad_to_multiple_of is not None and
                                  (type(pad_to_multiple_of) is not int or pad_to_multiple_of < 1))
            or type(padding_value) is not int or not -(2**31) < padding_value < 2**31
            or not all(getattr(x, "ndim", None) in (1, 2) and x.ndim == batch[0].ndim
                       and getattr(x, "dtype", None) == torch.int64 and x.device.type == "cuda"
                       and x.device == batch[0].device and x.is_contiguous() and all(0 < n < 2**31 for n in x.shape)
                       for x in batch)):
        return fallback()
    import sys
    jt = sys.modules.get("jittor")
    if jt is None or not all(isinstance(x, jt.Var) for x in batch):
        return fallback()
    multiple = pad_to_multiple_of or 1
    width = ((max(x.shape[0] for x in batch) + multiple - 1) // multiple) * multiple
    columns = max(x.shape[1] for x in batch) if batch[0].ndim == 2 else None
    size = width * (columns or 1)
    if len(batch) * size >= 2**31 or size > 2**31 - 256:
        return fallback()
    from . import _count
    _count("pad_tokens")
    chunk = _chunk if columns is None else _matrix_chunk
    shape = width if columns is None else (width, columns)
    # One pointer and up to two int32 extents per input. Keep arguments
    # below 4 KiB while avoiding temporary outputs for medium batches.
    limit = 128
    chunks = [chunk(batch[start:start+limit], shape, padding_side, padding_value, jt)
              for start in range(0, len(batch), limit)]
    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)


def _chunk(batch, width, padding_side, padding_value, jt):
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


def _matrix_chunk(batch, shape, padding_side, padding_value, jt):
    # TRL aligns only the sequence axis. Column zero never moves.
    params = ','.join(f'const jittor::int64* p{i},int r{i},int c{i}' for i in range(len(batch)))
    cases = ''.join(f'case {i}: src=p{i}; rows=r{i}; cols=c{i}; break;' for i in range(len(batch)))
    args = ','.join(f'in{i}_p,in{i}->shape[0],in{i}->shape[1]' for i in range(len(batch)))
    shift = 'height-rows' if padding_side == 'left' else '0'
    cuda = f"""
__global__ void pad_matrix({params},jittor::int64* out,int height,int width){{
    const jittor::int64* src=nullptr;
    int rows=0, cols=0;
    switch(blockIdx.x){{{cases}}}
    const int size=height*width;
    for(int i=threadIdx.x;i<size;i+=blockDim.x){{
        int r=i/width-({shift}), c=i%width;
        out[blockIdx.x*size+i]=(r>=0 && r<rows && c<cols)?src[r*cols+c]:{padding_value};
    }}
}}
pad_matrix<<<{len(batch)},256>>>({args},out0_p,out0->shape[1],out0->shape[2]);
CHECK(cudaGetLastError()==0);
"""
    return jt.code((len(batch), *shape), 'int64', batch, cuda_src=cuda, backend='cuda')
