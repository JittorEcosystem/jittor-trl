"""CUDA training-only benchmark for a fixed image and two answers.

Run native first, then Jittor with the same --batch path and separate output
paths. The native processor materializes one offline input. No processor
latency, online sampling or image preprocessing parity is claimed here.
"""


def main():
    from pathlib import Path
    from contextlib import nullcontext
    import importlib.metadata,sys,copy,json,hashlib
    import torch,numpy as np
    import argparse
    from vision_preference import vision_preference
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=('smol','qwen'),required=True)
    parser.add_argument('--task',choices=('mpo','dpo'),required=True)
    parser.add_argument('--backend',choices=('native','jittor'),required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch',type=Path,required=True,help="Offline NPZ from --backend native")
    opts=parser.parse_args()
    name,task,backend,out=opts.model,opts.task,opts.backend,opts.output
    checkpoint=opts.checkpoint.resolve(strict=True)
    projection={'qwen':'model.visual.merger.linear_fc2.weight','smol':'model.connector.modality_projection.proj.weight'}
    out.mkdir(parents=True)
    repo=Path(__file__).resolve().parents[1]
    from real_model_classification import verify_transformers
    from _runtime import payload_hashes
    from benchmark_real_model_vision import StepTimer,sync
    from paired_dpo import paired_dpo
    import trl
    assert importlib.metadata.version('trl')=='0.29.1' and importlib.metadata.version('transformers')=='5.9.0'
    verify_transformers()
    assert payload_hashes(Path(trl.__file__).parent)=={k:v for k,v in json.loads((repo/'upstream/lock.json').read_text())['files'].items() if k.startswith('trl/')}
    jt=None
    if backend=='jittor':
        import jittor as jt,jittor_trl
        from jittor.compat.module_patcher import install_module_patches
        jittor_trl.arm()
        assert install_module_patches(expected_entry_points=('jittor_trl','jittor_transformers')).ok
        assert issubclass(torch.Tensor,jt.Var)
    else:
        assert 'jittor' not in sys.modules
    from datasets import Dataset
    from transformers import AutoModelForImageTextToText,TrainerCallback
    torch.set_num_threads(2)
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert torch.cuda.device_count()==1
    from PIL import Image
    from transformers import AutoProcessor
    from trl.trainer.dpo_trainer import DataCollatorForVisionPreference
    processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False)
    if name=='smol':
        processor.image_processor.do_image_splitting=False
    image=np.zeros((64,64,3),np.uint8)
    image[16:48,16:48,0]=255
    row=dict(images=[Image.fromarray(image)],prompt=[dict(role='user',content='What color is the square?')],
             chosen=[dict(role='assistant',content='The square is red.')],
             rejected=[dict(role='assistant',content='The square is green.')])
    if backend=='native':
        tensors=DataCollatorForVisionPreference(processor=processor)([row])
        batch={k:v.detach().cpu().numpy().copy() for k,v in tensors.items()}
        with opts.batch.open('xb') as file:
            np.savez(file,**batch)
    else:
        with np.load(opts.batch,allow_pickle=False) as file:
            batch={key:file[key] for key in file.files}
    assert {'pixel_values','attention_mask','input_ids','completion_mask'}<=batch.keys()
    assert batch['input_ids'].shape[0]==2 and batch['input_ids'].shape[1]<=256
    expected={k:[list(v.shape),str(v.dtype),hashlib.sha256(v.tobytes()).hexdigest()] for k,v in batch.items()}
    with jt.runtime.scope(use_cuda=1,backend_fallback='error') if jt else nullcontext():
        before=jt.core.backend_fallback_count() if jt else None
        model,loading=AutoModelForImageTextToText.from_pretrained(checkpoint,dtype=torch.float32,
            local_files_only=True,trust_remote_code=False,attn_implementation='eager',output_loading_info=True)
        assert not any(loading.get(k) for k in ('mismatched_keys','missing_keys','unexpected_keys','error_msgs')),loading
        model.to('cuda').requires_grad_(False)
        model.config.use_cache=False
        selected=dict(model.named_parameters())[projection[name]]
        selected.requires_grad_(True)
        sync(torch,jt)
        def collate(entries):
            assert len(entries)==1
            with jt.flag_scope(use_cuda=0) if jt else nullcontext():
                result={k:torch.tensor(v.copy()) for k,v in batch.items()}
                for key in ('ref_chosen_logps','ref_rejected_logps'):
                    if key in entries[0]:
                        result[key]=torch.tensor([entries[0][key]],dtype=torch.float32)
                return result
        class Timer(StepTimer,TrainerCallback):
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                if state.global_step==0:
                    assert selected.grad.device.type=='cuda'
                    grad=selected.grad.detach().cpu().numpy().copy()
                    assert np.isfinite(grad).all() and np.any(grad)
                    np.save(out/'first_grad.npy',grad)
        timer=Timer(torch,jt,5,10)
        extras={}
        from trl import DPOTrainer as Trainer,DPOConfig as Config
        data=[row]
        extras['ref_model']=copy.copy(model).eval()
        assert all(a is b for a,b in zip(model.parameters(),extras['ref_model'].parameters(),strict=True))
        opts=dict(max_length=256,precompute_ref_log_probs=True,disable_dropout=True,
            loss_type=['sigmoid','bco_pair','sft'] if task=='mpo' else ['sigmoid'],
            loss_weights=[.8,.2,1.] if task=='mpo' else None)
        lr=.001
        args=Config(output_dir=str(out/'trainer'),max_steps=15,per_device_train_batch_size=1,
            gradient_accumulation_steps=1,fp16=False,bf16=False,gradient_checkpointing=False,
            dataloader_num_workers=0,max_grad_norm=0.,remove_unused_columns=False,
            save_strategy='no',report_to='none',logging_strategy='no',disable_tqdm=True,
            lr_scheduler_type='constant',learning_rate=lr,seed=17,**opts)
        # TRL precomputes reference log probabilities in the constructor.
        from vision_preference import reference_grid
        with reference_grid(model,torch) if jt else nullcontext():
            trainer=Trainer(model=model,args=args,train_dataset=Dataset.from_list(data),processing_class=processor,
                data_collator=collate,callbacks=[timer],optimizers=(torch.optim.SGD([selected],lr=lr,momentum=.9),None),**extras)
        references=[float(trainer.train_dataset[0][k]) for k in ('ref_chosen_logps','ref_rejected_logps')]
        assert np.isfinite(references).all()
        with (paired_dpo() if jt else nullcontext() as adapter,
              vision_preference(trainer,torch) if jt else nullcontext() as variant):
            result=trainer.train()
        sync(torch,jt)
        np.save(out/'final.npy',selected.detach().cpu().numpy().copy())
        after=jt.core.backend_fallback_count() if jt else None
        assert before==after and (jt is None or after==0)
        timing=timer.result()
        info=dict(status='screening_completed',backend=backend,task=task,model=name,iterations=10,warmup=5,
            checkpoint=str(checkpoint),scope='fixed image, only '+projection[name]+', no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(result.training_loss),lr=lr,references=references,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=expected,
            fallback_before=before,fallback_after=after,adapter_sha256=variant,paired_dpo_sha256=adapter,l4_accepted=False)
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
