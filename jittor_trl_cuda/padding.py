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
    # This backend uses three-digit input indices in the JIT key.
    if len(batch) > 999:
        return fallback()
    from . import _count
    _count("pad_tokens")
    shape = (width,) if columns is None else (width, columns)
    return _launch(batch, shape, padding_side, padding_value, jt)


def _launch(batch, shape, padding_side, padding_value, jt):
    # Keep kernel arguments below 4 KiB. Each launch owns disjoint rows
    # in the same allocation, including a short final group.
    matrix = len(shape) == 2
    shift = "height-rows" if padding_side == "left" else "0"
    width = "out0->shape[2]" if matrix else "1"
    stride = f"(out0->shape[1]*{width})"
    definitions = {}
    launches = []
    for start in range(0, len(batch), 128):
        count = min(128, len(batch) - start)
        if count not in definitions:
            params = ",".join(f"const jittor::int64* p{i},int r{i},int c{i}" for i in range(count))
            cases = "".join(f"case {i}: src=p{i}; rows=r{i}; cols=c{i}; break;" for i in range(count))
            definitions[count] = f"""
__global__ void pad_rows_{count}({params},jittor::int64* out,int height,int width){{
    const jittor::int64* src=nullptr;
    int rows=0, cols=0;
    switch(blockIdx.x){{{cases}}}
    const int size=height*width;
    for(int i=threadIdx.x;i<size;i+=blockDim.x){{
        int r=i/width-({shift}), c=i%width;
        out[blockIdx.x*size+i]=(r>=0 && r<rows && c<cols)?src[r*cols+c]:{padding_value};
    }}
}}
"""
        args = ",".join(f"in{i}_p,in{i}->shape[0]," + (f"in{i}->shape[1]" if matrix else "1")
                        for i in range(start, start + count))
        launches.append(f"""
pad_rows_{count}<<<{count},256>>>({args},out0_p+{start}*{stride},out0->shape[1],{width});
CHECK(cudaGetLastError()==0);
""")
    cuda = "".join(definitions.values()) + "".join(launches)
    return jt.code((len(batch), *shape), "int64", batch, cuda_src=cuda, backend="cuda")
