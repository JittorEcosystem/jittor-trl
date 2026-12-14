"""Qwen3.5-2B CPO and ORPO on 30 pinned UltraFeedback pairs.

Run each backend independently with the same local checkpoint and preferences.
Use --trajectory separately. Its per-step logging invalidates timing.
"""
from pathlib import Path
import argparse
from contextlib import nullcontext


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--preferences', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=['native', 'jittor'], required=True)
    parser.add_argument('--task', choices=['cpo', 'orpo'], required=True)
    parser.add_argument('--trajectory', action='store_true')
    opts = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    out, task, backend = opts.output, opts.task, opts.backend
    name = 'qwen'
    observed = 15 if opts.trajectory else 3
    import hashlib, importlib.metadata, json, os, sys
    import numpy as np
    import torch
    from preference_scores import preference_scores
    from real_model_classification import model_fingerprints as fingerprints

    def fingerprint(values):
        return {k: [list(v.shape), str(v.dtype), hashlib.sha256(v.tobytes()).hexdigest()] for k,v in values.items()}

    out.mkdir(parents=True, exist_ok=False)
    repo=Path(__file__).resolve().parents[1]
    sys.path.insert(0,str(repo/'tools'))
    from real_model_classification import verify_transformers
    from _runtime import payload_hashes
    from benchmark_real_model_vision import StepTimer,sync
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
    from transformers import AutoConfig,AutoTokenizer
    with jt.runtime.scope(use_cuda=1,backend_fallback='error') if jt else nullcontext():
        before=jt.core.backend_fallback_count() if jt else None
        checkpoint=opts.checkpoint.resolve()
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        assert tokenizer.pad_token_id is not None
        config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        assert config.model_type == 'qwen3_5' and config.get_text_config().vocab_size == 248320
        config.pad_token_id = tokenizer.pad_token_id
        config.get_text_config().pad_token_id = tokenizer.pad_token_id
        config.use_cache = False
        config.get_text_config().use_cache=False
        if task=='cpo':
            from trl.experimental.cpo import CPOConfig as Config,CPOTrainer as Trainer
        else:
            from trl.experimental.orpo import ORPOConfig as Config,ORPOTrainer as Trainer
        payload=opts.preferences.read_bytes()
        assert hashlib.sha256(payload).hexdigest()=='5d78ac70cc0d4147cee25596e3d8bb08ee82663a67d7a5f942fa502103de30f4'
        rows=[dict(prompt=r['pair']['chosen'][0]['content'],chosen=' '+r['pair']['chosen'][1]['content'],rejected=' '+r['pair']['rejected'][1]['content']) for r in json.loads(payload)['rows']]
        assert len(rows)==30 and all(r['chosen']!=r['rejected'] for r in rows)
        dataset=Dataset.from_list(rows)
        model, loading = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), config=config, dtype=torch.float32, local_files_only=True,
            trust_remote_code=False, attn_implementation='eager', output_loading_info=True)
        assert not any(loading.get(k) for k in ('mismatched_keys', 'error_msgs', 'unexpected_keys', 'missing_keys')), loading
        model = model.to('cuda')
        model.requires_grad_(False)
        text = model.model.language_model
        selected = text.norm.weight
        state0=fingerprints(model)
        (out/'state.json').write_text(json.dumps(state0,sort_keys=True))
        checked=[]
        def physical(x):
            assert x.device.type=='cuda'
            if jt:
                x.sync()
                assert x.location()=='device' and jt.core.dispatch_context([x])[0]=='cuda'
            checked.append(list(x.shape))
            return x.detach().cpu().numpy().copy()
        selected.requires_grad_(True)
        optimizer=torch.optim.SGD([selected], lr=.001, momentum=.9)
        initial=selected.detach().cpu().numpy().copy()
        def save(step,key,x):
            a=physical(x) if isinstance(x,torch.Tensor) else np.asarray(x)
            assert np.isfinite(a).all()
            np.save(out/f'{step}_{key}.npy',a)
        def observe(label):
            def hook(owner,inputs,output):
                if trainer.state.global_step<observed:
                    save(trainer.state.global_step,label,output.logits)
            return hook
        handles=[model.register_forward_hook(observe('logits'))]
        class Timer(StepTimer,TrainerCallback):
            def on_optimizer_step(self,args,state,control,**kwargs):
                if state.global_step<observed:
                    save(state.global_step,'updated',selected)
                    group=optimizer.param_groups[0]
                    v=group['values'][0] if 'momentum_initialized' in group else optimizer.state[selected]['momentum_buffer']
                    save(state.global_step,'momentum',v)
                    if state.global_step==observed-1:
                        for h in handles:
                            h.remove()
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                if state.global_step<observed:
                    assert all(p.grad is None for p in model.parameters() if p is not selected)
                    save(state.global_step,'lr',optimizer.param_groups[0]['lr'])
                    save(state.global_step,'pre',selected)
                    save(state.global_step,'gradient',selected.grad)
                if state.global_step==0:
                    assert selected.grad.device.type=='cuda'
                    grad=selected.grad.detach().cpu().numpy().copy()
                    assert np.isfinite(grad).all() and np.any(grad)
                    np.save(out/'first_grad.npy',grad)
        timer=Timer(torch,jt,5,10)
        args=Config(output_dir=str(out/'trainer'),max_steps=15,per_device_train_batch_size=2,
            gradient_accumulation_steps=1,bf16=False,fp16=False,gradient_checkpointing=False,
            max_grad_norm=0.,learning_rate=.001,save_strategy='no',report_to='none',seed=17,
            data_seed=17,disable_tqdm=True,disable_dropout=True,dataloader_num_workers=0,
            logging_strategy='no',max_length=256,lr_scheduler_type='constant')
        trainer=Trainer(model=model,args=args,train_dataset=dataset,processing_class=tokenizer,
                        callbacks=[timer],optimizers=(optimizer,None))
        collate=trainer.data_collator
        def ordered(examples):
            assert len(examples)==2
            batch=collate(examples)
            for k,v in list(batch.items()):
                if not k.startswith(('chosen_', 'rejected_')):continue
                if not isinstance(v,torch.Tensor):continue
                assert v.ndim==2 and v.shape[1]<=256
                val=-100 if k.endswith('labels') else 0 if k.endswith('mask') else tokenizer.pad_token_id
                if k.endswith('labels'):assert (v!=-100).any(dim=1).all().item()
                if v.shape[1]<256:
                    batch[k]=torch.cat([v,torch.full((2,256-v.shape[1]),val,dtype=v.dtype)],dim=1)
            return batch
        from torch.utils.data import DataLoader
        def fixed_loader():
            return trainer.accelerator.prepare(DataLoader(trainer.train_dataset,batch_size=2,shuffle=False,collate_fn=ordered,num_workers=0))
        trainer.get_train_dataloader=fixed_loader
        trainer.data_collator=ordered
        history=[]
        def capture(module,args,kw):
            if len(history)<observed:
                if args:
                    kw=dict(kw,input_ids=args[0])
                history.append(fingerprint({k:physical(v) for k,v in kw.items()
                    if k in ('input_ids','attention_mask')}))
        handles.append(model.register_forward_pre_hook(capture,with_kwargs=True))
        import functools
        orig_loss=trainer.compute_loss
        @functools.wraps(orig_loss)
        def recorded(*a,**kw):
            output=orig_loss(*a,**kw)
            if trainer.state.global_step<observed:
                save(trainer.state.global_step,'loss',output[0] if isinstance(output,tuple) else output)
            return output
        trainer.compute_loss=recorded
        from qwen_short_delta import short_delta
        from fixed_training import fixed_training
        from smol_frozen import _frozen
        from fixed_training import _temporary
        from qwen_reward import _projection
        entries=[]
        if jt:
            assert model.lm_head.bias is None and not model.lm_head.weight.requires_grad
            original_head=model.lm_head.forward
            def materialized(x):
                if tuple(x.shape)==(4,256,2048):
                    x=x.contiguous()
                    x.sync()
                    return torch.nn.functional.linear(x.reshape(-1,2048),model.lm_head.weight).reshape(4,256,-1)
                return original_head(x)
            entries.append((model.lm_head,'forward',materialized))
        entries+=[(m,'forward',_frozen(m,torch)) for m in text.layers]
        assert not any(p.requires_grad for m in text.layers for p in m.parameters())
        if jt:
            for layer in text.layers:
                if hasattr(layer,'linear_attn'):entries.append(_projection(layer.linear_attn.in_proj_qkv,6144,torch))
                else:entries.append(_projection(layer.self_attn.q_proj,4096,torch))
                for m in (layer.mlp.gate_proj,layer.mlp.up_proj):entries.append(_projection(m,6144,torch))
        with (preference_scores(trainer, torch, jt, task=task) if jt else nullcontext(),
              _temporary(entries) if jt else nullcontext(),
              fixed_training(trainer, model, optimizer, selected) if jt else nullcontext(),
              short_delta(model) if jt else nullcontext() as coverage):
            result=trainer.train()
        if jt:
            print("COVERAGE",coverage,flush=True)
            assert coverage['used']>0
        assert len(history)==observed and all('input_ids' in h for h in history)
        final=selected.detach().cpu().numpy().copy()
        assert np.isfinite(final).all() and np.any(initial!=final)
        np.save(out/'final.npy',final)
        np.save(out/'initial.npy',initial)
        expected=dict(rows=[r['prompt_id'] for r in json.loads(payload)['rows']],warmup_batches=history)
        sync(torch,jt)
        after=jt.core.backend_fallback_count() if jt else None
        assert before==after
        changed=[k for k,v in fingerprints(model).items() if state0[k]!=v]
        assert changed==['parameter.model.language_model.norm.weight'],changed
        assert trainer.state.global_step==15
        (out/'placement.json').write_text(json.dumps(dict(checked=checked,changed=changed,job=os.environ['SLURM_JOB_ID'],workers=0)))
        timing=timer.result()
        info=dict(status='trajectory_only' if opts.trajectory else 'screening_completed',backend=backend,task=task,model=name,iterations=10,warmup=5,
            checkpoint=str(checkpoint),scope='UltraFeedback train_prefs 30 pairs, 4x256, sequential, SGD momentum 0.9, final text norm, no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(result.training_loss),lr=.001,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=expected,
            fallback_before=before,fallback_after=after,delta=coverage,l4_accepted=False)
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
