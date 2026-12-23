"""Single-process statistics for ordinary causal SFT training batches."""
from . import _count
from functools import wraps


def _metrics(jt, x, labels, mask):
    # Only small per-token statistics leave the GPU. No shifted logits copy.
    _count("sft_statistics")
    values = jt.code([x.shape[0] * x.shape[1], 4], "float32",
                     [x.detach().contiguous(), labels.contiguous(), mask.contiguous()],
                     backend="cuda", cuda_src=r"""
__global__ void stats(const float* x, const long long* labels, const long long* mask,
                      float* out, int length, int width) {
    const int t=threadIdx.x, r=blockIdx.x;
    const float* row=x+r*width;
    __shared__ float a[256], b[256];
    __shared__ int ids[256];
    float m=-INFINITY;
    int idx=0;
    for(int i=t;i<width;i+=256){
        float z=row[i];
        if(z>m){m=z; idx=i;}
    }
    a[t]=m;
    ids[t]=idx;
    __syncthreads();
    for(int d=128;d;d>>=1){
        if(t<d && (a[t+d]>a[t] || (a[t+d]==a[t] && ids[t+d]<ids[t]))){
            a[t]=a[t+d]; ids[t]=ids[t+d];
        }
        __syncthreads();
    }
    m=a[0];
    __syncthreads();
    double z=0;
    float h=0;
    for(int i=t;i<width;i+=256){
        float delta=m-row[i], p=expf(-delta);
        z+=p;
        h+=delta*p;
    }
    a[t]=z;
    b[t]=h;
    __syncthreads();
    for(int d=128;d;d>>=1){
        if(t<d){a[t]+=a[t+d]; b[t]+=b[t+d];}
        __syncthreads();
    }
    if(t==0){
        long long target=r%length==length-1 ? -100 : labels[r+1];
        out[4*r]=(logf(a[0])+b[0]/a[0])*mask[r];
        out[4*r+1]=mask[r];
        out[4*r+2]=target!=-100;
        out[4*r+3]=target==ids[0];
    }
}
stats<<<in1->num,256>>>(in0_p,in1_p,in2_p,out0_p,in0->shape[1],in0->shape[2]);
CHECK(cudaGetLastError()==0);
""")
    h, tokens, valid, correct = values.sum(0).cpu().numpy()
    return float(h / tokens) if tokens else float("nan"), int(tokens), float(correct / valid) if valid else 0.


def _eligible(trainer, inputs, torch):
    labels = inputs.get("labels")
    mask = inputs.get("attention_mask")
    return (trainer.model.training and not trainer.args.use_liger_kernel
            and trainer.accelerator.num_processes == 1 and not trainer.num_virtual_tokens
            and not trainer.aux_loss_enabled and "shift_labels" not in inputs
            and labels is not None and mask is not None and labels.ndim == 2
            and labels.device.type == "cuda" and mask.device == labels.device
            and labels.dtype == mask.dtype == torch.int64 and tuple(labels.shape) == tuple(mask.shape)
            and 0 < labels.numel() <= 2**24)


def wrap(cls, original, torch, jt, module):
    @wraps(original)
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if type(self) is not cls or not _eligible(self, inputs, torch):
            return original(self, model, inputs, return_outputs, num_items_in_batch)
        labels, mask = inputs["labels"], inputs["attention_mask"]
        inputs.pop("_prediction_loss_only", None)
        inputs["use_cache"] = False
        loss, outputs = super(cls, self).compute_loss(
            model, inputs, return_outputs=True, num_items_in_batch=num_items_in_batch)
        x = outputs.logits
        with torch.no_grad():
            if (x.dtype == torch.float32 and x.ndim == 3 and x.device == labels.device
                    and tuple(x.shape[:2]) == tuple(labels.shape) and x.shape[2] > 0
                    and x.numel() <= 2**31 - 512):
                h, count, acc = _metrics(jt, x, labels, mask)
            else:
                # The forward already ran. Compute the ordinary metrics once.
                entropy = module.entropy_from_logits(x)
                count = mask.sum().item()
                h = ((entropy * mask).sum() / mask.sum()).item()
                valid = labels[:, 1:] != -100
                correct = (x[:, :-1].argmax(-1) == labels[:, 1:]) & valid
                n = valid.sum().item()
                acc = correct.sum().item() / n if n else 0.
        self._total_train_tokens += count
        metrics = self._metrics["train"]
        metrics["entropy"].append(h)
        metrics["mean_token_accuracy"].append(acc)
        metrics["num_tokens"] = [self._total_train_tokens]
        return (loss, outputs) if return_outputs else loss
    return compute_loss
