"""RLOO with two constrained greedy completions per PRM800K prompt."""
import argparse
import functools
from contextlib import ExitStack, nullcontext
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "preferences", "output", "logit-scratch"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "jittor"), required=True)
    parser.add_argument("--task", choices=("rloo",), required=True)
    for flag in ("static-rollout", "share-prefix", "trajectory-delta", "flat-expansions", "ordered-frozen", "batch-readout"):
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
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--public-old-score",action="store_true")
    parser.add_argument("--public-prefix",action="store_true")
    parser.add_argument("--public-score-windows",action="store_true")
    parser.add_argument("--public-walk",action="store_true")
    parser.add_argument("--public-frozen-replay",action="store_true")
    parser.add_argument("--public-replay-min-ms",type=float,default=0.)
    parser.add_argument("--public-independent-rollout", action="store_true")
    opts = parser.parse_args()
    if opts.public_independent_rollout and not (
            opts.backend == "jittor" and opts.nonfla and opts.cuda_extension
            and opts.task in ("online_dpo", "rloo") and not opts.static_rollout):
        parser.error("Independent rollout requires live Jittor CUDA Online DPO or RLOO in non-FLA mode")
    if opts.public_replay_min_ms and not opts.public_frozen_replay:
        parser.error("A replay threshold requires frozen replay")
    if opts.public_frozen_replay and not (opts.nonfla and opts.cuda_extension and not opts.public_blocks):
        parser.error("Replay requires the isolated candidate and exclusive frozen layer ownership")
    validate_roster_options(parser, opts)
    if (opts.public_score_windows or opts.public_walk) and not (opts.public_old_score and opts.public_prefix):
        parser.error("Scoring windows and fixed traversal require paired prefix scoring")
    if (opts.public_old_score or opts.public_prefix) and (not opts.cuda_extension or not opts.nonfla):
        parser.error("Requires a non-FLA candidate")
    if (opts.public_old_score or opts.public_prefix) and opts.public_blocks and not opts.public_score_windows:
        parser.error("With frozen blocks, limit prefix reuse to the old/current scoring window")
    if opts.trajectory and not opts.nonfla:
        parser.error("Full trajectories require isolated arms")
    observed = 15 if opts.trajectory else 3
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
        elif opts.nonfla:
            from jittor_trl_cuda import enable_score_compatibility
            enable_score_compatibility(task="rloo")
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
        from transformers import LogitsProcessor,LogitsProcessorList
        from unittest.mock import patch
        from paired_dpo import _adapt
        from trl import RLOOConfig as Config, RLOOTrainer as Trainer
        from trl.trainer import rloo_trainer as upstream
        raw=opts.preferences.read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='ccb51eaef73e97ead02f04e8c470a53923b71f1bcc75184128d65706b4508243'
        rows=json.loads(raw)
        prompt=[r['prompt'] for r in rows]
        dataset=Dataset.from_list([{'prompt':p} for p in prompt])
        allowed=[tokenizer.encode(x,add_special_tokens=False)[0] for x in (' Yes',' yes','Yes','yes',' No',' no','No','no')]
        assert len(set(allowed))==8 and not set(allowed).intersection(tokenizer.all_special_ids)
        domains = (set(allowed[:4]), set(allowed[4:8]))
        generation_calls = []

        class TokenDomains(LogitsProcessor):
            def __call__(self, input_ids, scores):
                assert scores.shape[0] == 2
                allowed_scores = np.full(tuple(scores.shape), -np.inf, dtype=np.float32)
                for row, tokens in enumerate(domains):
                    assert input_ids.shape[1] in (254,255)
                    allowed_scores[row, sorted(tokens) if input_ids.shape[1]==254 else [tokenizer.eos_token_id]] = 0.
                return scores + torch.tensor(allowed_scores, device='cuda')

        rewards=[]
        def score(completion_ids,prompts,**kwargs):
            i=len(rewards)
            assert prompts==[prompt[i]]*2
            assert all(len(ids)==2 and ids[0] in domains[n] and ids[1]==tokenizer.eos_token_id for n,ids in enumerate(completion_ids))
            value=1. if rows[i]['label'] else -1.
            rewards.append([value,-value])
            return [value,-value]
        pad0=upstream.pad
        def pad(tensors,padding_value=0,padding_side='right',pad_to_multiple_of=None):
            if padding_side=='left':
                assert len(tensors)==2 and all(0<len(v)<=254 for v in tensors)
                pad_to_multiple_of=254
            return pad0(tensors,padding_value,padding_side,pad_to_multiple_of)
        model, loading = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), config=config, dtype=torch.float32, local_files_only=True,
            trust_remote_code=False, attn_implementation='eager', output_loading_info=True)
        assert not any(loading.get(k) for k in ('mismatched_keys', 'error_msgs', 'unexpected_keys', 'missing_keys')), loading
        model = model.to('cuda')
        if config.model_type=='gemma4':
            from real_model_vision_trajectory import initialize_positions_on_cuda
            initialize_positions_on_cuda(torch,model)
        model.requires_grad_(False)
        text = model.model.text_model if config.model_type == 'smolvlm' else model.model.language_model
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
            if step=="call":
                from logit_comparison import record_logits
                record_logits(a, opts.logit_scratch, out, int(key), backend)
                return
            np.save(out/f'{step}_{key}.npy',a)
        history=[]
        def pre(owner,args,kwargs):
            ids=args[0] if args else kwargs['input_ids']
            history.append(fingerprint({k:physical(v) for k,v in dict(kwargs,input_ids=ids).items() if k in ('input_ids','attention_mask') and isinstance(v,torch.Tensor)}))
        def observe(owner,args,output):
            save('call',str(len(history)-1),output.logits)
        handles=[model.register_forward_pre_hook(pre,with_kwargs=True),model.register_forward_hook(observe)]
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
        generate=model.generate
        rollout = generate
        if opts.public_independent_rollout:
            from jittor_trl_cuda.online_memory import independent_rollout
            rollout, rollout_stats = independent_rollout(generate)
        def constrained_generate(*args,**kwargs):
            output=rollout(*args,**kwargs,logits_processor=LogitsProcessorList([TokenDomains()]))
            generation_calls.append(output.detach().cpu().numpy().tolist())
            return output
        model.generate = constrained_generate
        args = Config(output_dir=str(out/'trainer'), max_steps=15, per_device_train_batch_size=2,
                      gradient_accumulation_steps=1, bf16=False, fp16=False, gradient_checkpointing=False,
                      max_grad_norm=0., learning_rate=.001, lr_scheduler_type='constant', save_strategy='no', report_to='none', seed=17,
                      disable_tqdm=True, disable_dropout=True, dataloader_num_workers=0,
                      use_vllm=False, beta=0., num_generations=2, max_completion_length=2,
                      shuffle_dataset=False, mask_truncated_completions=False,
                      generation_kwargs={'do_sample': False, 'use_cache': False})
        trainer = Trainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                          reward_funcs=score,
                          callbacks=[timer], optimizers=(optimizer,None))
        orig_loss=trainer.compute_loss
        @functools.wraps(orig_loss)
        def recorded(*a,**kw):
            output=orig_loss(*a,**kw)
            if trainer.state.global_step<observed:
                save(trainer.state.global_step,'loss',output[0] if isinstance(output,tuple) else output)
            return output
        trainer.compute_loss=recorded
        original_shuffle=upstream.shuffle_sequence_dict
        def fixed_shuffle(batch):
            def make_order(size):
                assert size == 2
                return torch.tensor([0, 1], dtype=torch.long, device='cpu')
            with patch.object(torch, 'randperm', make_order):
                return original_shuffle(batch)

        from fixed_training import _temporary, fixed_training
        from smol_frozen import _frozen
        from flat_expansions import flat_expansions
        from ordered_frozen import ordered_entries, batch_entry
        from frozen_norms import frozen_norms
        coverage = None
        hits = []
        with ExitStack() as stack:
            stack.enter_context(patch.object(upstream,"pad",pad))
            stack.enter_context(patch.object(upstream,"shuffle_sequence_dict",fixed_shuffle))
            stack.callback(setattr,model,"generate",generate)
            if opts.nonfla:
                from nonfla_guard import original_delta
                coverage = stack.enter_context(original_delta(model, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, clear=opts.public_clear, fixed_children=opts.public_fixed_children, stable_mode=opts.public_mode, static_roster=opts.public_static_roster, roster=trainer if opts.public_roster else None))
            if opts.public_frozen_replay:
                from jittor_trl_cuda.training import frozen_replay
                coverage["layer_replay"] = stack.enter_context(frozen_replay(
                    text.layers, deterministic=True, min_ms=opts.public_replay_min_ms,
                    state_token=lambda layer:(args.seed,args.fp16,args.bf16,model.training),
                ))
            if opts.public_walk:
                from jittor_trl_cuda.training import stable_module_walks
                coverage["module_walk"] = stack.enter_context(
                    stable_module_walks((model, model.model), fixed_topology=True))
            if opts.public_score_windows:
                from jittor_trl_cuda.prefix import score_pair_windows
                score_prefix, coverage["shared_prefix"] = stack.enter_context(
                    score_pair_windows(model.model, text.norm, step=lambda:steps[0],
                        state_token=lambda core:(args.seed,args.fp16,args.bf16,core.training)))
            elif opts.public_prefix:
                from contextlib import contextmanager
                from jittor_trl_cuda.prefix import shared_prefix as installed_prefix
                @contextmanager
                def score_prefix():
                    with installed_prefix(
                            model.model, model.model, text.norm, text.norm, step=lambda: steps[0],
                            state_token=lambda core:(args.seed,args.fp16,args.bf16,core.training),
                            capacity=1, owner_metadata=True) as counters:
                        try:
                            yield
                        finally:
                            for key, value in counters.items():
                                stats[key] = stats.get(key, 0) + value
                coverage["shared_prefix"] = stats
                if not opts.public_old_score:
                    stack.enter_context(score_prefix())
            if opts.public_old_score:
                from jittor_trl_cuda.paired import rollout_score_mode
                coverage["old_score"] = stack.enter_context(rollout_score_mode(
                    trainer, grad_independent=True, observers=(pre, observe),
                    prefix=score_prefix if opts.public_prefix else None))
            if jt and not opts.nonfla:
                stack.enter_context(patch.object(upstream,"selective_log_softmax",_adapt(upstream.selective_log_softmax,torch)))
                if opts.share_prefix:
                    from shared_prefix import shared_prefix
                    body = "text_model" if hasattr(model.model,"text_model") else "language_model"
                    entries = shared_prefix(model.model, model.model, body, torch, steps, stats)
                    stack.enter_context(_temporary(entries))
                for net in (model,):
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
                    coverage = stack.enter_context(short_delta(model,))
                if opts.static_rollout:
                    # Fixed architecture only. Keep mutable trainer state and hooks live.
                    modules = tuple(model.modules())
                    stack.enter_context(_temporary([(model, "modules", lambda: list(modules))]))
                    stack.enter_context(jt.flag_scope(auto_graph_replay=0))
            result = trainer.train()
            if opts.public_independent_rollout:
                assert rollout_stats == dict(calls=15, disabled=15), rollout_stats
                coverage["independent_rollout"] = rollout_stats
            if opts.public_old_score:
                assert coverage["old_score"]==dict(calls=15,fallback=0),coverage
        if jt and opts.static_rollout and tuple(map(id, modules)) != tuple(map(id, model.modules())):
            raise RuntimeError("Module graph changed during fixed rollout")
        if jt and opts.nonfla:
            calls=coverage.get("public_calls",{})
            assert calls.get("logp_backward" if opts.cuda_extension else "vector_logp",0)>0,calls
        if coverage is not None and not opts.nonfla:
            assert coverage["used"] > 0
        assert len(generation_calls)==15
        final=selected.detach().cpu().numpy().copy()
        assert np.isfinite(final).all() and np.any(initial!=final)
        np.save(out/'final.npy',final)
        np.save(out/'initial.npy',initial)
        assert len(rewards)==15
        expected=dict(rows=[r['idx'] for r in rows],generated=[fingerprint({'ids':np.asarray(z,dtype=np.int64)}) for z in generation_calls],rewards=rewards)
        sync(torch,jt)
        after=jt.core.backend_fallback_count() if jt else None
        assert before==after
        assert len(history)==4*observed and trainer.state.global_step==15
        expected['batches']=history
        changed=[k for k,v in fingerprints(model).items() if state0[k]!=v]
        assert changed==['parameter.model.'+('text_model' if name=='smol' else 'language_model')+'.norm.weight'],changed
        (out/'placement.json').write_text(json.dumps(dict(checked=checked,changed=changed,job=os.environ['SLURM_JOB_ID'],workers=0)))
        timing=timer.result()
        info=dict(nonfla=opts.nonfla,cuda_extension=opts.cuda_extension,status='trajectory_only' if opts.trajectory else 'screening_completed',backend=backend,task=task,model=name,iterations=10,warmup=5,
            checkpoint=str(checkpoint),scope='PRM800K 15 math steps, constrained Yes/No then EOS, final text norm, no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(result.training_loss),lr=.001,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=expected,
            fallback_before=before,fallback_after=after,static_rollout=opts.static_rollout,projection_hits=hits,prefix=stats,delta=coverage,l4_accepted=False)
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
