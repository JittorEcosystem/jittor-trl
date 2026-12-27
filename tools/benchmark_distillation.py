"""Offline self-distillation using a shared immutable backbone and independent final norms."""
import argparse
import copy
from contextlib import ExitStack, nullcontext
from pathlib import Path


def distill_example(messages, tokenizer, span=128):
    if len(messages) != 2 or type(span) is not int or span < 1:
        raise ValueError("Expected a prompt, answer and positive span")
    p = tokenizer.encode(messages[0]["content"], add_special_tokens=False)[-span:]
    a = tokenizer.encode(messages[1]["content"], add_special_tokens=False)[:span]
    if not p or not a:
        raise ValueError("Empty distillation input")
    left, right = span-len(p), span-len(a)
    prompts = [tokenizer.pad_token_id]*left + p
    return dict(input_ids=prompts+a+[tokenizer.pad_token_id]*right, prompts=prompts,
                attention_mask=[0]*left+[1]*(len(p)+len(a))+[0]*right,
                labels=[-100]*span+a+[-100]*right)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "preferences", "output", "logit-scratch"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "jittor"), required=True)
    parser.add_argument("--task", choices=("gkd",), required=True)
    for flag in ("share-prefix", "trajectory-delta", "flat-expansions", "ordered-frozen", "batch-readout"):
        parser.add_argument("--"+flag, action="store_true")
    parser.add_argument("--nonfla", action="store_true")
    parser.add_argument("--cuda-extension", action="store_true")
    parser.add_argument("--public-blocks", action="store_true")
    parser.add_argument("--public-norms", action="store_true")
    parser.add_argument("--public-expansions", action="store_true")
    parser.add_argument("--public-nonexpanding", action="store_true")
    parser.add_argument("--public-readout", action="store_true")
    parser.add_argument("--public-scaled", action="store_true")
    parser.add_argument("--public-power", action="store_true")
    parser.add_argument("--public-clear", action="store_true")
    from nonfla_guard import add_roster_options, validate_roster_options
    add_roster_options(parser)
    parser.add_argument("--public-prefix",action="store_true")
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--public-training-groups",type=int,default=0)
    parser.add_argument("--public-replay-min-ms",type=float,default=0.)
    parser.add_argument("--public-walk", action="store_true",
                        help="Reuse the fixed student and teacher module order during prefix checks")
    parser.add_argument("--public-functional-l2", action="store_true")
    opts = parser.parse_args()
    if opts.public_functional_l2 and not (
            opts.backend == "jittor" and opts.nonfla and opts.cuda_extension):
        parser.error("--public-functional-l2 requires the isolated Jittor CUDA candidate")
    if opts.public_walk and not (opts.public_prefix and opts.nonfla and opts.cuda_extension
                                 and opts.backend == "jittor"):
        parser.error("--public-walk requires the isolated Jittor CUDA prefix")
    if opts.public_replay_min_ms and not (opts.nonfla and opts.cuda_extension and not opts.public_blocks and opts.public_training_groups in (0, 1)):
        parser.error("Frozen replay requires exclusive ownership of isolated layers")
    if opts.public_training_groups and not (opts.public_prefix and opts.public_training_groups >= 1
                                            and 5 % opts.public_training_groups == 0):
        parser.error("Expected grouped offline prefixes aligned with complete measured intervals")
    validate_roster_options(parser, opts)
    if opts.trajectory and not opts.nonfla:
        parser.error("Full trajectories require isolated arms")
    observed = 15 if opts.trajectory else 3
    if opts.public_prefix and not (opts.cuda_extension and opts.nonfla):
        parser.error("Prefix reuse requires the isolated candidate")
    if (opts.public_blocks or opts.public_norms or opts.public_nonexpanding or opts.public_expansions or opts.public_readout or opts.public_scaled or opts.public_power or opts.public_clear or opts.public_roster) and not (opts.cuda_extension and opts.nonfla):
        parser.error("Public model optimizations require the isolated CUDA candidate")
    if opts.cuda_extension and opts.backend != "jittor":
        parser.error("CUDA adapter requires Jittor")
    if opts.nonfla and any(getattr(opts, key, False) for key in (
            "share_prefix", "static_rollout", "reuse_critic", "ordered_frozen",
            "trajectory_delta", "flat_expansions", "batch_readout", "tiled_readout", "rollout_readout")):
        parser.error("Private optimization requested during isolated comparison")
    if opts.flat_expansions and opts.ordered_frozen:
        parser.error("Choose one projection strategy")
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    out, task, backend = opts.output, opts.task, opts.backend
    import hashlib, importlib.metadata, json, os, sys
    import numpy as np
    import torch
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
        if opts.cuda_extension:
            from jittor_trl_cuda import enable
            enable()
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
        name = {"qwen3_5": "qwen", "gemma4": "gemma", "smolvlm": "smol"}[config.model_type]
        config.pad_token_id = tokenizer.pad_token_id
        config.get_text_config().pad_token_id = tokenizer.pad_token_id
        config.use_cache = False
        config.get_text_config().use_cache=False
        from trl.experimental.gkd import GKDConfig as Config, GKDTrainer as Trainer
        payload = opts.preferences.read_bytes()
        assert hashlib.sha256(payload).hexdigest() == "e721860f1f5720a9dc5f7e711f5f42dd5020250a50344b38eaa7d8766005c16d"
        records = json.loads(payload)["rows"]
        assert len(records) == len({r["idx"] for r in records}) == 15
        rows = [dict(messages=r["pair"]["chosen"]) for r in records]

        def collate(items):
            batch = [distill_example(row["messages"], tokenizer) for row in items]
            return {k: torch.tensor([v[k] for v in batch], dtype=torch.long) for k in batch[0]}

        dataset=Dataset.from_list(rows)
        model, loading = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), config=config, dtype=torch.float32, local_files_only=True,
            trust_remote_code=False, attn_implementation='eager', output_loading_info=True)
        assert not any(loading.get(k) for k in ('mismatched_keys', 'error_msgs', 'unexpected_keys', 'missing_keys')), loading
        model = model.to('cuda')
        if name=='gemma':
            from real_model_vision_trajectory import initialize_positions_on_cuda
            initialize_positions_on_cuda(torch,model)
        model.requires_grad_(False)
        text = model.model.text_model if config.model_type == 'smolvlm' else model.model.language_model
        selected = text.norm.weight
        memo={id(v):v for v in (*model.parameters(),*model.buffers()) if v is not selected}
        teacher=copy.deepcopy(model,memo).eval()
        assert all((a is b)==(a is not selected) for a,b in zip(model.parameters(),teacher.parameters(),strict=True))
        teacher_norm=(teacher.model.text_model if config.model_type=='smolvlm' else teacher.model.language_model).norm.weight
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
        teacher_state=physical(teacher_norm)
        np.testing.assert_array_equal(teacher_state,physical(selected))

        with torch.no_grad():
            selected.add_(0.05)
        selected.requires_grad_(True)
        optimizer=torch.optim.SGD([selected], lr=.05, momentum=.9)
        initial=selected.detach().cpu().numpy().copy()
        def save(step,key,x):
            a=physical(x) if isinstance(x,torch.Tensor) else np.asarray(x)
            assert np.isfinite(a).all()
            if key == "logits" and opts.logit_scratch is not None:
                from logit_comparison import record_logits
                record_logits(a, opts.logit_scratch, out, step, backend)
                return
            np.save(out/f'{step}_{key}.npy',a)
        def observe(label):
            def hook(owner,inputs,output):
                if trainer.state.global_step<observed:
                    save(2*trainer.state.global_step+int(label=='teacher_logits'),'logits',output.logits)
            return hook
        handles=[model.register_forward_hook(observe('student_logits')),teacher.register_forward_hook(observe('teacher_logits'))]
        steps = [0]
        stats = dict(hits=0, misses=0)
        class Timer(StepTimer,TrainerCallback):
            def on_step_begin(self,args,state,control,**kw):
                steps[0] = state.global_step
                return super().on_step_begin(args,state,control,**kw)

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
                    assert all(p.grad is None for p in teacher.parameters())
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
        args=Config(output_dir=str(out/'trainer'),max_steps=15,remove_unused_columns=False,max_length=256,per_device_train_batch_size=1,
            bf16=False,fp16=False,gradient_checkpointing=False,max_grad_norm=0.,seed=17,save_strategy='no',
            report_to='none',disable_tqdm=True,dataloader_num_workers=0,use_liger_kernel=False,lmbda=0.,
            beta=.5,seq_kd=False,learning_rate=.05,lr_scheduler_type='constant')
        history=[]
        class Measured(Trainer):
            def _get_train_sampler(self,*args,**kwargs):
                return torch.utils.data.SequentialSampler(self.train_dataset)
            def compute_loss(self,model,batch,return_outputs=False,num_items_in_batch=None):
                if len(history)<observed:
                    history.append(fingerprint({k:physical(v) for k,v in batch.items() if isinstance(v,torch.Tensor)}))
                value=super().compute_loss(model,batch,return_outputs,num_items_in_batch)
                if self.state.global_step<observed:
                    save(self.state.global_step,'loss',value[0] if isinstance(value,tuple) else value)
                return value
        trainer=Measured(model=model,teacher_model=teacher,args=args,train_dataset=dataset,data_collator=collate,processing_class=tokenizer,
                         callbacks=[timer],optimizers=(optimizer,None))
        from fixed_training import _temporary, fixed_training
        from smol_frozen import _frozen
        from flat_expansions import flat_expansions
        from ordered_frozen import ordered_entries, batch_entry
        from frozen_norms import frozen_norms
        coverage = None
        hits = []
        with ExitStack() as stack:
            if opts.nonfla:
                from nonfla_guard import original_delta
                coverage = stack.enter_context(original_delta(model, functional_l2=opts.public_functional_l2, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, clear=opts.public_clear, fixed_children=opts.public_fixed_children, stable_mode=opts.public_mode, static_roster=opts.public_static_roster, roster=trainer if opts.public_roster else None))
                coverage["auxiliary"] = stack.enter_context(original_delta(teacher, count_public=False, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, clear=opts.public_clear, roster=trainer if opts.public_roster else None))
                if opts.public_replay_min_ms:
                    from jittor_trl_cuda.training import frozen_replay
                    for owner, counters in ((model, coverage), (teacher, coverage["auxiliary"])):
                        decoder = getattr(owner.model, "text_model", None)
                        if decoder is None:
                            decoder = owner.model.language_model
                        counters["layer_replay"] = stack.enter_context(frozen_replay(
                            decoder.layers, deterministic=True, min_ms=opts.public_replay_min_ms,
                            state_token=lambda layer,net=owner:(args.seed,args.fp16,
                                                              args.bf16,net.training)))
            if opts.public_walk:
                from jittor_trl_cuda.training import stable_module_walks
                coverage["module_walk"] = stack.enter_context(stable_module_walks(
                    (model.model, teacher.model), fixed_topology=True))
            if opts.public_prefix:
                from jittor_trl_cuda.prefix import shared_prefix as installed_prefix
                right = teacher.model.text_model if hasattr(teacher.model,"text_model") else teacher.model.language_model
                if opts.public_training_groups:
                    from jittor_trl_cuda.prefix import training_features
                    groups=stack.enter_context(training_features(
                        trainer,model.model,text.norm,size=opts.public_training_groups,
                        state_token=lambda core:(args.seed,args.bf16,args.fp16,torch.is_autocast_enabled()),
                        deterministic_order=True,independent=True,teacher=teacher.model,teacher_norm=right.norm))
                    coverage["training_groups"]=groups
                    stats=groups["prefix"]
                else:
                    stats=stack.enter_context(installed_prefix(model.model,teacher.model,text.norm,right.norm,
                        verify_pair=True,stateful_calls=True,step=lambda:steps[0],state_token=lambda core:(args.seed,args.bf16,args.fp16)))
            if jt and not opts.nonfla:
                if opts.share_prefix:
                    from shared_prefix import shared_prefix
                    body = "text_model" if hasattr(model.model, "text_model") else "language_model"
                    entries = shared_prefix(model.model, teacher.model, body, torch, steps, stats)
                    stack.enter_context(_temporary(entries))
                for net in (model, teacher):
                    decoder = net.model.text_model if hasattr(net.model, "text_model") else net.model.language_model
                    entries = [(layer, "forward", _frozen(layer, torch)) for layer in decoder.layers]
                    if opts.ordered_frozen:
                        entries.extend(ordered_entries(decoder, net.lm_head, torch, jt,
                                                       readout=not opts.batch_readout))
                    else:
                        choose = flat_expansions if opts.flat_expansions else frozen_norms
                        hits.append(stack.enter_context(choose(decoder, torch, jt)))
                    if opts.batch_readout:
                        entries.append(batch_entry(net.lm_head, torch, jt))
                    stack.enter_context(_temporary(entries))
                stack.enter_context(fixed_training(trainer, model, optimizer, selected))
                if opts.trajectory_delta:
                    from qwen_trajectory_delta import short_delta
                    coverage = stack.enter_context(short_delta(model, teacher))
            result = trainer.train()
        if opts.public_walk:
            walks = coverage["module_walk"]
            if len(walks) != 2 or any(not w["hits"] or w["fallback"] for w in walks):
                raise RuntimeError("Expected both backbones to use fixed module walks")
        if coverage is not None and not opts.nonfla:
            assert coverage["used"] > 0
        assert np.array_equal(teacher_state,teacher_norm.detach().cpu().numpy())
        assert len(history)==observed and all('input_ids' in h for h in history)
        final=selected.detach().cpu().numpy().copy()
        assert np.isfinite(final).all() and np.any(initial!=final)
        np.save(out/'final.npy',final)
        np.save(out/'initial.npy',initial)
        expected=dict(rows=[r['idx'] for r in records],batches=history)
        sync(torch,jt)
        after=jt.core.backend_fallback_count() if jt else None
        assert before==after
        timing=timer.result()
        changed=[k for k,v in fingerprints(model).items() if state0[k]!=v]
        assert len(changed)==1 and changed[0].endswith('.norm.weight'),changed
        assert len(checked)>=26
        assert trainer.state.global_step==15
        assert before==after and (jt is None or jt.core.backend_fallback_count()==0)
        (out/'placement.json').write_text(json.dumps(dict(checked=checked,changed=changed,
                    job=os.environ['SLURM_JOB_ID'],node=os.environ['SLURMD_NODENAME'],
                    visible=os.environ['CUDA_VISIBLE_DEVICES'],workers=0)))
        info=dict(nonfla=opts.nonfla,cuda_extension=opts.cuda_extension,status='trajectory_only' if opts.trajectory else 'screening_completed',backend=backend,task=task,model=name,iterations=10,warmup=5,
            checkpoint=str(checkpoint),scope='UltraFeedback 15 chosen pairs 128+128 offline self-teacher (+0.05 student norm) distillation, final text norm, no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(result.training_loss),lr=.05,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=expected,
            fallback_before=before,fallback_after=after,projection_hits=hits,prefix=stats,delta=coverage,l4_accepted=False)
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
