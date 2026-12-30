"""CUDA training-only benchmark for a fixed image and two answers.

Run native first, then Jittor with the same --batch path and separate output
paths. The native processor materializes one offline input. No processor
latency, online sampling or image preprocessing parity is claimed here.
"""


def training_config(Config,task,out):
    training_options=dict(max_length=256,precompute_ref_log_probs=True,disable_dropout=True,
        loss_type=['sigmoid','bco_pair','sft'] if task=='mpo' else ['sigmoid'],
        loss_weights=[.8,.2,1.] if task=='mpo' else None)
    lr=.001
    args=Config(output_dir=str(out/'trainer'),max_steps=15,per_device_train_batch_size=1,
        gradient_accumulation_steps=1,fp16=False,bf16=False,gradient_checkpointing=False,
        dataloader_num_workers=0,max_grad_norm=0.,remove_unused_columns=False,
        save_strategy='no',report_to='none',logging_strategy='no',disable_tqdm=True,
        lr_scheduler_type='constant',learning_rate=lr,seed=17,**training_options)
    return args,lr


def validate_positions(batch,height,width):
    """Keep processor padding and check both answers against the source grid."""
    import numpy as np
    xy=batch['image_position_ids']
    pixels=batch['pixel_values']
    n=(height//16)*(width//16)
    if (xy.shape!=(2,630,2) or pixels.shape!=(2,630,768)
            or batch['mm_token_type_ids'].shape!=batch['input_ids'].shape
            or xy.dtype.kind!='i' or not np.array_equal(xy[0],xy[1])
            or not np.array_equal(pixels[0],pixels[1])
            or not np.isfinite(pixels).all() or (xy[:,n:]!=-1).any()):
        raise ValueError("Invalid image pair or padding")
    grid=np.indices((height//16,width//16))[::-1].reshape(2,-1).T
    if not np.array_equal(xy[0,:n],grid):
        raise ValueError("Unexpected image coordinate order")


def main():
    from pathlib import Path
    from contextlib import nullcontext
    import importlib.metadata,sys,copy,json,hashlib
    import torch,numpy as np
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',choices=('smol','qwen','gemma'),required=True)
    parser.add_argument('--position-source',type=Path,help="Clean TRL 0ceb18ea checkout for image coordinates")
    parser.add_argument('--task',choices=('mpo','dpo'),required=True)
    parser.add_argument('--backend',choices=('native','jittor'),required=True)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--batch',type=Path,required=True,help="Offline NPZ from --backend native")
    parser.add_argument('--nonfla',action='store_true')
    parser.add_argument('--trim-padding',action='store_true')
    parser.add_argument('--public-vision',action='store_true')
    parser.add_argument('--public-roster',action='store_true')
    parser.add_argument('--public-suffix',action='store_true')
    parser.add_argument('--grid-compat',action='store_true')
    parser.add_argument('--cuda-extension',action='store_true')
    parser.add_argument('--image-shape',type=int,nargs=2,default=[64,64],metavar=('HEIGHT','WIDTH'))
    parser.add_argument("--trajectory-scratch", type=Path)
    opts=parser.parse_args()
    if opts.trajectory_scratch and not opts.nonfla:
        parser.error("Trace requires the isolated benchmark")
    if (opts.public_roster or opts.public_suffix or opts.public_vision) and not opts.cuda_extension:
        parser.error("Optional training paths require the public CUDA extension")
    if opts.grid_compat and not opts.nonfla:
        parser.error("Grid compatibility requires --nonfla")
    if opts.cuda_extension and (not opts.nonfla or opts.backend!='jittor'):
        parser.error("CUDA extension requires Jittor and --nonfla")
    height,width=opts.image_shape
    if min(height,width)<8 or max(height,width)>1024:
        parser.error("Image sides must be in [8,1024]")
    if not opts.nonfla and (height,width)!=(64,64):
        parser.error("Legacy fixture uses a fixed image")
    name,task,backend,out=opts.model,opts.task,opts.backend,opts.output
    checkpoint=opts.checkpoint.resolve(strict=True)
    if opts.trim_padding and not (opts.public_vision and name=="gemma"):
        parser.error("This fixture requires coordinate-based reuse for trimming")
    if opts.public_vision and name=='qwen':
        parser.error("The Qwen fixture does not expose a paired mask or coordinate encoder")
    if name=='gemma':
        if not opts.position_source or not opts.nonfla or opts.grid_compat:
            parser.error("Gemma requires --position-source and --nonfla without grid compatibility")
        if height%48 or width%48 or height*width>630*16*16:
            parser.error("Use whole 48-pixel pooling groups within the 630-patch budget")
    elif opts.position_source:
        parser.error("Unexpected source profile")
    projection={'gemma':'model.embed_vision.embedding_projection.weight','qwen':'model.visual.merger.linear_fc2.weight','smol':'model.connector.modality_projection.proj.weight'}
    out.mkdir(parents=True)
    repo=Path(__file__).resolve().parents[1]
    from real_model_classification import verify_transformers
    from _runtime import payload_hashes
    from benchmark_real_model_vision import StepTimer,sync
    import trl
    assert importlib.metadata.version('trl')=='0.29.1' and importlib.metadata.version('transformers')=='5.9.0'
    verify_transformers()
    profile=None
    if opts.position_source:
        from types import SimpleNamespace
        from real_model_vision_trajectory import verify_sources,POSITION_COMMIT
        profile=verify_sources(SimpleNamespace(trl_source=opts.position_source,trl_commit=POSITION_COMMIT))
    else:
        assert payload_hashes(Path(trl.__file__).parent)=={k:v for k,v in json.loads((repo/'upstream/lock.json').read_text())['files'].items() if k.startswith('trl/')}
    jt=None
    if backend=='jittor':
        import jittor as jt,jittor_trl
        from jittor.compat.module_patcher import install_module_patches
        jittor_trl.arm()
        if opts.cuda_extension:
            from jittor_trl_cuda import enable
            enable()
        elif opts.nonfla:
            from jittor_trl_cuda import enable_score_compatibility
            enable_score_compatibility(task="dpo")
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
    if name=='gemma':
        processor.image_processor.max_soft_tokens=70
        processor.image_processor.do_resize=False
    image=np.zeros((height,width,3),np.uint8)
    side=min(height,width)//2
    y,x=(height-side)//2,(width-side)//2
    image[y:y+side,x:x+side,0]=255
    row=dict(images=[Image.fromarray(image)],prompt=[dict(role='user',content='What color is the square?')],
             chosen=[dict(role='assistant',content='The square is red.')],
             rejected=[dict(role='assistant',content='The square is green.')])
    image_sha=hashlib.sha256(image.tobytes()).hexdigest()
    if backend=='native':
        tensors=DataCollatorForVisionPreference(processor=processor)([row])
        batch={k:v.detach().cpu().numpy().copy() for k,v in tensors.items()}
        with opts.batch.open('xb') as file:
            if opts.nonfla:
                np.savez(file,source_sha=np.array(image_sha),**batch)
            else:
                np.savez(file,**batch)
    else:
        with np.load(opts.batch,allow_pickle=False) as file:
            batch={key:file[key] for key in file.files}
        if opts.nonfla:
            assert batch.pop('source_sha').item()==image_sha
    assert {'pixel_values','attention_mask','input_ids','completion_mask'}<=batch.keys()
    if name=='gemma':
        validate_positions(batch,height,width)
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
        trace = None
        if opts.trajectory_scratch:
            from image_pair_trace import Trace
            trace = Trace(opts.trajectory_scratch, out, batch["completion_mask"], jt)
        class Timer(StepTimer,TrainerCallback):
            def on_optimizer_step(self,args,state,control,**kwargs):
                if trace:
                    trace.post(state.global_step, selected, kwargs["optimizer"])

            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                if trace:
                    trace.pre(state.global_step, selected, kwargs["optimizer"])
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
        args,lr=training_config(Config,task,out)
        # TRL precomputes reference log probabilities in the constructor.
        from contextlib import ExitStack
        adapter=variant=delta=None
        with ExitStack() as stack:
            if opts.nonfla:
                from nonfla_guard import original_delta
                delta=stack.enter_context(original_delta(model))
                if opts.grid_compat and jt:
                    from jittor_transformers_cuda import fractional_grids
                    delta["patch_grid"]=stack.enter_context(fractional_grids(model))
                if opts.public_vision:
                    from jittor_transformers_cuda import paired_vision
                    if name=='gemma':
                        scope=paired_vision(model.model.vision_tower,packed_positions=True,trim_padding=opts.trim_padding)
                    else:
                        scope=paired_vision(model.model.vision_model)
                    delta["vision_reuse"]=stack.enter_context(scope)
                grid=nullcontext()
            elif jt:
                from vision_preference import reference_grid
                grid=reference_grid(model,torch)
            else:
                grid=nullcontext()
            with grid:
                trainer=Trainer(model=model,args=args,train_dataset=Dataset.from_list(data),processing_class=processor,
                    data_collator=collate,callbacks=[timer],optimizers=(torch.optim.SGD([selected],lr=lr,momentum=.9),None),**extras)
            references=[float(trainer.train_dataset[0][k]) for k in ('ref_chosen_logps','ref_rejected_logps')]
            assert np.isfinite(references).all()
            if opts.public_suffix:
                from jittor_trl_cuda.suffix import preference_suffix
                delta["preference_suffix"]=stack.enter_context(preference_suffix(trainer))
            if jt and not opts.nonfla:
                from paired_dpo import paired_dpo
                from vision_preference import vision_preference
                adapter=stack.enter_context(paired_dpo())
                variant=stack.enter_context(vision_preference(trainer,torch))
            if opts.nonfla:
                np.save(out/'initial.npy',selected.detach().cpu().numpy().copy())
            if opts.public_roster:
                from jittor_trl_cuda.training import stable_trainer
                trainable = [p for p in model.parameters() if p.requires_grad]
                assert trainer.model is model and len(trainable) == 1 and trainable[0] is selected
                delta["image_roster"] = stack.enter_context(stable_trainer(
                    trainer, fixed_topology=True, fixed_trainability=True, stable_mode=True))
            with trace.observe(trainer) if trace else nullcontext():
                result=trainer.train()
            if opts.public_roster:
                trainable = [p for p in model.parameters() if p.requires_grad]
                assert len(trainable) == 1 and trainable[0] is selected
                assert delta["public_calls"].get("stable_gradient_clear", 0) >= 15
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
        if trace:
            info["status"] = "trajectory_only"
        if opts.nonfla:
            info.update(position_profile=profile,grid_compat=opts.grid_compat,nonfla=True,delta=delta,cuda_extension=opts.cuda_extension,
                        image_sha=image_sha,image_shape=[height,width])
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
