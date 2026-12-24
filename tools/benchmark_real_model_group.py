"""CUDA GRPO/GSPO training screen with fixed completions and a frozen backbone.

Times optimizer steps only. This excludes online sampling and checkpoint loading.
Use separate native and Jittor processes on the same GPU. Compare first_grad.npy,
initial.npy and final.npy as well as result.json. This screen alone cannot certify parity.
"""


def main():
    from pathlib import Path
    from contextlib import nullcontext
    import importlib.metadata,sys,json,hashlib
    import torch,numpy as np
    from argparse import ArgumentParser
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--task',choices=('grpo','gspo'),required=True)
    parser.add_argument('--backend',choices=('native','jittor'),required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument("--cuda-extension", action="store_true")
    parser.add_argument("--nonfla", action="store_true")
    parser.add_argument("--public-features", action="store_true")
    parser.add_argument("--public-blocks", action="store_true")
    parser.add_argument("--public-norms", action="store_true")
    parser.add_argument("--public-expansions", action="store_true")
    parser.add_argument("--public-readout", action="store_true")
    parser.add_argument("--public-scaled", action="store_true")
    parser.add_argument("--public-power", action="store_true")
    parser.add_argument("--public-clear", action="store_true")
    from nonfla_guard import add_roster_options, validate_roster_options
    add_roster_options(parser)
    parser.add_argument("--public-mode", action="store_true")
    parser.add_argument("--public-gates",action="store_true")
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--logit-scratch", type=Path)
    parser.add_argument("--public-short",action="store_true")
    opts=parser.parse_args()
    validate_roster_options(parser, opts)
    if opts.public_mode and not opts.public_roster:
        parser.error("--public-mode requires --public-roster")
    if opts.public_gates and (not opts.cuda_extension or not opts.nonfla or opts.public_expansions):
        parser.error("Gated product requires isolated CUDA execution and ordinary projections")
    if opts.trajectory and not opts.nonfla:
        parser.error("Full trajectories require isolated arms")
    observed = 15 if opts.trajectory else 3
    if (opts.public_features or opts.public_short or opts.public_blocks or opts.public_norms or opts.public_expansions or opts.public_readout or opts.public_scaled or opts.public_power or opts.public_clear or opts.public_roster) and not (opts.cuda_extension and opts.nonfla):
        parser.error("Public model optimizations require the isolated CUDA candidate")
    if opts.cuda_extension and opts.backend != "jittor":
        parser.error("--cuda-extension requires Jittor")
    checkpoint=opts.checkpoint.resolve(strict=True)
    task,backend,out=opts.task,opts.backend,opts.output
    out.mkdir(parents=True)
    repo=Path(__file__).resolve().parents[1]
    from real_model_classification import verify_transformers
    from _runtime import payload_hashes
    from benchmark_real_model_vision import StepTimer,sync
    from paired_grpo import paired_grpo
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
            enable_score_compatibility()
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
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        assert tokenizer.pad_token_id is not None
        config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        config.pad_token_id = tokenizer.pad_token_id
        config.get_text_config().pad_token_id = tokenizer.pad_token_id
        config.use_cache = False
        from trl import GRPOConfig as Config, GRPOTrainer as Trainer
        prompt = 'Two plus three equals'
        prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
        completions = [tokenizer(t, add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]
                       for t in (' five.', ' seven is incorrect.')]
        assert len(completions[0]) < len(completions[1]) and completions[0][0] != completions[1][0]
        dataset = Dataset.from_list([{'prompt': prompt}])
        rollouts = []

        def fixed_rollout(prompts, trainer):
            assert prompts == [prompt, prompt] and len(rollouts)<15
            rollouts.append(True)
            return {'prompt_ids': [list(prompt_ids), list(prompt_ids)],
                    'completion_ids': [list(ids) for ids in completions], 'logprobs': None}

        def score(completion_ids, **kwargs):
            reward = {tuple(completions[0]): 1., tuple(completions[1]): -1.}
            return [reward[tuple(ids)] for ids in completion_ids]
        model, loading = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), config=config, dtype=torch.float32, local_files_only=True,
            trust_remote_code=False, attn_implementation='eager', output_loading_info=True)
        assert not any(loading.get(k) for k in ('mismatched_keys', 'error_msgs', 'unexpected_keys', 'missing_keys')), loading
        model = model.to('cuda')
        if config.model_type == 'gemma4':
            from real_model_vision_trajectory import initialize_positions_on_cuda
            initialize_positions_on_cuda(torch, model)
        model.requires_grad_(False)
        text = model.model.text_model if hasattr(model.model, 'text_model') else model.model.language_model
        selected = text.norm.weight
        selected.requires_grad_(True)
        optimizer=torch.optim.SGD([selected], lr=.01, momentum=.9)
        initial=selected.detach().cpu().numpy().copy()
        if opts.trajectory and opts.logit_scratch is None:
            parser.error("Full group trajectories require --logit-scratch")
        def capture(key, value):
            if isinstance(value,torch.Tensor):
                assert value.device.type=="cuda"
                value=value.detach().cpu().numpy().copy()
            array=np.asarray(value)
            assert array.size and np.isfinite(array).all()
            with (out/f"{trainer.state.global_step}_{key}.npy").open("xb") as stream:
                np.save(stream,array)
        class Timer(StepTimer,TrainerCallback):
            def on_optimizer_step(self,args,state,control,**kwargs):
                if opts.trajectory:
                    capture("updated",selected)
                    group=optimizer.param_groups[0]
                    buffer=(group["values"][0] if "momentum_initialized" in group
                            else optimizer.state[selected]["momentum_buffer"])
                    capture("momentum",buffer)
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                if opts.trajectory:
                    capture("gradient",selected.grad)
                    capture("lr",np.float64(optimizer.param_groups[0]["lr"]))
                    capture("pre",selected)
                if state.global_step==0:
                    assert selected.grad.device.type=='cuda'
                    grad=selected.grad.detach().cpu().numpy().copy()
                    assert np.isfinite(grad).all() and np.any(grad)
                    np.save(out/'first_grad.npy',grad)
        timer=Timer(torch,jt,5,10)
        args = Config(output_dir=str(out/'trainer'), max_steps=15, per_device_train_batch_size=2,
                      gradient_accumulation_steps=1, bf16=False, fp16=False, gradient_checkpointing=False,
                      max_grad_norm=0., learning_rate=.01, save_strategy='no', report_to='none', seed=17,
                      disable_tqdm=True, disable_dropout=True, dataloader_num_workers=0,
                      use_vllm=False, beta=0., num_generations=2, max_completion_length=16,
                      shuffle_dataset=False, lr_scheduler_type='constant', loss_type='grpo',
                      importance_sampling_level='sequence' if task == 'gspo' else 'token')
        trainer = Trainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                          rollout_func=fixed_rollout, reward_funcs=score,
                          callbacks=[timer], optimizers=(optimizer, None))
        prepare, logps, loss = trainer._prepare_inputs, trainer._get_per_token_logps_and_entropies, trainer.compute_loss

        def canonical_batch(generation_batch):
            batch = prepare(generation_batch)
            ids = batch['completion_ids'].detach().cpu().numpy().tolist()
            assert len(ids) == 2 and ids[0] != ids[1]
            order = torch.tensor(sorted(range(2), key=ids.__getitem__), device='cuda')
            return {name: (value.index_select(0, order) if isinstance(value, torch.Tensor) and value.ndim
                           and value.shape[0] == 2 else value) for name, value in batch.items()}

        trainer._prepare_inputs=canonical_batch
        from fixed_training import fixed_training
        if not opts.nonfla:
            from qwen_short_delta import short_delta
        from contextlib import ExitStack
        score_calls = None
        attention_calls = None
        with ExitStack() as scopes:
            delta = None
            if opts.nonfla:
                from nonfla_guard import original_delta
                delta = scopes.enter_context(original_delta(model, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, clear=opts.public_clear, gates=opts.public_gates, fixed_children=opts.public_fixed_children, stable_mode=opts.public_mode, static_roster=opts.public_static_roster, roster=trainer if opts.public_roster else None, short=opts.public_short))
                if opts.public_features:
                    from jittor_trl_cuda.prefix import frozen_features
                    delta["frozen_features"] = scopes.enter_context(frozen_features(
                        model.model, text.norm, deterministic=True, owner_metadata=True,
                        state_token=lambda core:(args.seed,args.bf16,args.fp16,config.use_cache)))
                if jt:
                    from trl.trainer import grpo_trainer
                    assert bool(getattr(grpo_trainer.selective_log_softmax, "_jittor_trl_vector", False)) == (not opts.cuda_extension)
                    for op in (grpo_trainer.selective_log_softmax, grpo_trainer.entropy_from_logits):
                        assert bool(getattr(op, "_jittor_trl_cuda", False)) == opts.cuda_extension
            elif jt:
                if opts.cuda_extension:
                    from trl.trainer import grpo_trainer
                    for op in (grpo_trainer.selective_log_softmax, grpo_trainer.entropy_from_logits):
                        assert getattr(op, "_jittor_trl_cuda", False)
                else:
                    score_calls = scopes.enter_context(paired_grpo(fused=True))
                scopes.enter_context(fixed_training(trainer, model, optimizer, selected))
                if config.model_type == 'qwen3_5':
                    scopes.enter_context(short_delta(model))
                from attention_scope import attention_scope
                install = attention_scope(text)
                if install is not None:
                    attention_calls = scopes.enter_context(install(text, torch, jt))
            if opts.trajectory:
                from logit_comparison import record_logits
                def observe(module,inputs,output):
                    assert output.logits.device.type=="cuda"
                    record_logits(output.logits.detach().cpu().numpy().copy(),
                                  opts.logit_scratch,out,trainer.state.global_step,backend)
                scopes.callback(model.register_forward_hook(observe).remove)
                def tracked_loss(*args,**kwargs):
                    result=loss(*args,**kwargs)
                    capture("loss",result[0] if isinstance(result,tuple) else result)
                    return result
                trainer.compute_loss=tracked_loss
            result=trainer.train()
        assert len(rollouts)==15
        final=selected.detach().cpu().numpy().copy()
        assert np.isfinite(final).all() and np.any(initial!=final)
        np.save(out/'final.npy',final)
        np.save(out/'initial.npy',initial)
        expected=dict(prompt=prompt_ids,completions=completions)
        adapter={f:hashlib.sha256((repo/'tools'/f).read_bytes()).hexdigest()
                 for f in ('attention_scope.py','paired_dpo.py','paired_grpo.py','dpo_scores.py','selected_logp_cuda.py','fixed_training.py','qwen_short_delta.py','smol_frozen.py','gemma_frozen.py','frozen_ops.py','frozen_attention.py',
                       'real_model_vision_trajectory.py',Path(__file__).name)}
        sync(torch,jt)
        after=jt.core.backend_fallback_count() if jt else None
        assert before==after and (jt is None or after==0)
        timing=timer.result()
        info=dict(nonfla=opts.nonfla,delta=delta,status='trajectory_only' if opts.trajectory else 'screening_completed',backend=backend,task=task,model=checkpoint.name,iterations=10,warmup=5,
            checkpoint=str(checkpoint),scope='fixed completions, final text norm, no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(result.training_loss),lr=.01,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=expected,
            fallback_before=before,fallback_after=after,source_sha256=adapter,attention_calls=attention_calls,score_calls=score_calls,cuda_extension=opts.cuda_extension,l4_accepted=False)
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
