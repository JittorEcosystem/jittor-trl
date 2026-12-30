"""Shared GRPO benchmark for OpenEnv Catch and periodic NeMo Gym requests."""
import argparse
import copy
from contextlib import ExitStack, nullcontext
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "output", "logit-scratch"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "jittor"), required=True)
    parser.add_argument("--task", choices=("openenv","nemo_gym"), required=True)
    for flag in ("rollout-readout", "tiled-readout", "trajectory-delta", "flat-expansions", "ordered-frozen", "batch-readout"):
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
    parser.add_argument("--public-history",action="store_true")
    parser.add_argument("--public-overlap",action="store_true")
    parser.add_argument("--public-train-scale", action="store_true")
    opts = parser.parse_args()
    from nonfla_guard import validate_scale_options
    validate_scale_options(parser, opts)
    validate_roster_options(parser, opts)
    if opts.public_overlap and not (opts.nonfla and opts.cuda_extension and opts.task=="nemo_gym"):
        parser.error("Overlap requires the isolated NeMo Gym candidate")
    if opts.public_history and not (opts.nonfla and opts.cuda_extension and opts.task=="openenv"):
        parser.error("History requires the isolated OpenEnv candidate")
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
    if opts.rollout_readout and (opts.batch_readout or opts.tiled_readout or opts.task != "nemo_gym"):
        parser.error("Select one NeMo Gym readout")
    if opts.tiled_readout and (opts.batch_readout or opts.ordered_frozen or opts.task != "openenv"):
        parser.error("Choose a single OpenEnv readout")
    tiles = {"backward": 0}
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
        checkpoint=opts.checkpoint.resolve()
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        assert tokenizer.pad_token_id is not None
        config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        name = {"qwen3_5": "qwen", "gemma4": "gemma", "smolvlm": "smol"}[config.model_type]
        config.pad_token_id = tokenizer.pad_token_id
        config.get_text_config().pad_token_id = tokenizer.pad_token_id
        config.use_cache = False
        config.get_text_config().use_cache=False
        from trl import GRPOConfig as Config, GRPOTrainer as Trainer
        waits, overlap = [], None
        frozen_history = None
        history_counts = dict(hits=0, misses=0)

        def predict(policy, ids, attention, positions, key):
            if frozen_history is None:
                return policy(input_ids=ids, attention_mask=attention, position_ids=positions,
                              use_cache=False, logits_to_keep=1).logits[0, -1]
            assert policy is model and not policy.training and not torch.is_grad_enabled()
            features = frozen_history.get(*key, input_ids=ids, attention_mask=attention, position_ids=positions)
            with jt.flag_scope(auto_graph_replay=0):
                logits = model.lm_head(text.norm(features)[:, -1:, :])
                cap = getattr(config.get_text_config(), "final_logit_softcapping", None)
                if cap is not None:
                    logits = torch.tanh(logits/cap)*cap
                return logits[0,-1]

        if task == "openenv":
            from environment_rollout import OpenEnvRollout

            prompt = 'Catch the falling object. Choose the next legal move.'
            prompt_ids = tokenizer(prompt, add_special_tokens=False)['input_ids']
            dataset = Dataset.from_list([{'prompt': prompt}])
            encoded = tokenizer(' alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho '
                                'sigma tau upsilon phi chi psi omega left stay right empty',
                                add_special_tokens=False)['input_ids']
            alphabet = list(dict.fromkeys(i for i in encoded if i not in tokenizer.all_special_ids))
            assert len(alphabet) >= 25
            action_tokens = alphabet[7:10]

            class RealCatch(OpenEnvRollout):
                def __call__(self, prompts, trainer):
                    assert prompts == [prompt, prompt] and len(self.records) == trainer.state.global_step
                    chosen, attempts = {}, []
                    action_cache={}
                    policy = trainer.model
                    was_training = policy.training
                    policy.eval()
                    try:
                        with torch.no_grad():
                            for seed in range(32*trainer.state.global_step,32*(trainer.state.global_step+1)):
                                state = self.request(op='reset', seed=seed)
                                completion, mask, episode = [], [], [state]
                                for action_step in range(30):
                                    if state['done']:
                                        break
                                    grid = state['observation']['info_state']
                                    observation = [alphabet[i % 24] for i, active in enumerate(grid) if active] or [alphabet[24]]
                                    completion.extend(observation)
                                    mask.extend([0] * len(observation))
                                    history = prompt_ids + completion
                                    padding = 96 - len(history)
                                    assert padding >= 0
                                    key=(tuple(history),tuple(state['observation']['legal_actions']))
                                    if key not in action_cache:
                                        ids = torch.tensor([[tokenizer.pad_token_id] * padding + history], device='cuda')
                                        attention = torch.tensor([[0] * padding + [1] * len(history)], device='cuda')
                                        positions = torch.tensor([[0] * padding + list(range(len(history)))], device='cuda')
                                        logits = predict(policy,ids,attention,positions,key)
                                        actions = state['observation']['legal_actions']
                                        indices = torch.tensor([action_tokens[a] for a in actions], device='cuda')
                                        available = logits.index_select(0, indices)

                                        action = int(actions[int(available.argmax().item())])
                                        action_cache[key]=action
                                    action=action_cache[key]
                                    completion.append(action_tokens[action])
                                    mask.append(1)
                                    state = self.request(op='step', action=action)
                                    episode.append(dict(action=action, **state))
                                assert state['done'] and state['reward'] in (-1, 1)
                                attempts.append(dict(seed=seed, episode=episode))
                                chosen.setdefault(state['reward'], (completion, mask))
                                if len(chosen) == 2:
                                    break
                    finally:
                        policy.train(was_training)
                    self.records.append(attempts)
                    assert set(chosen) == {-1, 1}
                    return {'prompt_ids': [list(prompt_ids), list(prompt_ids)],
                            'completion_ids': [chosen[k][0] for k in (-1, 1)],
                            'env_mask': [chosen[k][1] for k in (-1, 1)], 'logprobs': None, 'env_reward': [-1., 1.]}

        else:
            import time
            from copy import deepcopy
            from nemo_overlap import FixedRolloutOverlap
            from nemo_rollout import NemoGymRollout
            from itertools import groupby

            prompt = 'Use the weather tool when required.'
            dataset = Dataset.from_list([{'prompt': prompt}])
            source_tokenizer = AutoTokenizer.from_pretrained(os.environ['TRL_NEMO_ROLLOUT_MODEL'],
                                                             local_files_only=True, trust_remote_code=False)

            def retokenize(ids):
                text = source_tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                return tokenizer(text, add_special_tokens=False)['input_ids']

            config_path=Path(os.environ['TRL_NEMO_CONFIG'])
            rows_path=Path(json.loads(config_path.read_text())['gym_root'])/'resources_servers/example_single_tool_call/data/example.jsonl'
            rows=[json.loads(line)['responses_create_params']['input'] for line in rows_path.read_text().splitlines()][:3]
            assert len(rows)==3
            class RealNemo(NemoGymRollout):
                def __call__(self, prompts, trainer):
                    assert prompts == [prompt, prompt] and len(self.records) == trainer.state.global_step
                    for item in self.items:
                        item['responses_create_params']['input']=deepcopy(rows[trainer.state.global_step%3])
                    start=time.perf_counter()
                    original = super().__call__(prompts, trainer)
                    waits.append(time.perf_counter()-start)
                    if overlap:overlap.after_record(trainer.state.global_step)
                    assert original['env_reward'] == [1., 0.]
                    mapped_prompts = [retokenize(ids) for ids in original['prompt_ids']]
                    completions, masks = [], []
                    for ids, mask in zip(original['completion_ids'], original['env_mask'], strict=True):
                        mapped_ids, mapped_mask = [], []
                        for kind, group in groupby(zip(mask, ids, strict=True), key=lambda item: item[0]):
                            tokens = retokenize([token for _, token in group])
                            mapped_ids.extend(tokens)
                            mapped_mask.extend([kind] * len(tokens))
                        assert mapped_ids and any(mapped_mask)
                        completions.append(mapped_ids)
                        masks.append(mapped_mask)
                    assert len(mapped_prompts) == len(completions) == 2 and all(mapped_prompts)
                    # Token log-probabilities from the frozen rollout policy belong to its vocabulary.
                    return {'prompt_ids': mapped_prompts, 'completion_ids': completions, 'env_mask': masks,
                            'env_reward': original['env_reward'], 'logprobs': None}

        def score(env_reward, **kwargs):
            return env_reward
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
        if jt and not opts.nonfla and task=="openenv":
            from rollout_readout import FrozenHistory
            shared = {id(t): t for t in (*model.model.parameters(), *model.model.buffers())}
            inference = copy.deepcopy(model.model, shared)
            decoder = inference.text_model if hasattr(inference,"text_model") else inference.language_model
            decoder.norm = torch.nn.Identity()
            inference.eval()
            assert all(id(p) in shared for p in inference.parameters())
            frozen_history = FrozenHistory(inference, torch)
            history_counts = frozen_history.stats
        selected = text.norm.weight
        selected.requires_grad_(True)
        from real_model_classification import model_fingerprints
        state=model_fingerprints(model)
        (out/'state.json').write_text(json.dumps(state,sort_keys=True))
        history=[]
        checked=[]
        def physical(t):
            assert t.device.type=='cuda'
            if jt:
                t.sync()
                assert t.location()=='device' and jt.core.dispatch_context([t])[0]=='cuda'
            checked.append(list(t.shape))
            x=t.detach().cpu().numpy().copy()
            assert np.isfinite(x).all()
            return x
        from logit_comparison import record_logits
        def save(i,k,t):
            path=out/f'{i}_{k}.npy'
            assert not path.exists()
            np.save(path,physical(t))
        def record_loss(m,inputs,*a,**kw):
            i=trainer.state.global_step
            if i>=observed:return loss(m,inputs,*a,**kw)
            history.append(fingerprint({k:physical(t) for k,t in inputs.items() if isinstance(t,torch.Tensor)}))
            def observe(owner,args,result):
                record_logits(physical(result.logits),opts.logit_scratch,out,i,backend)
            handle=model.register_forward_hook(observe)
            try:result=loss(m,inputs,*a,**kw)
            finally:handle.remove()
            save(i,'loss',(result[0] if isinstance(result,tuple) else result).reshape(()))
            return result
        initial=selected.detach().cpu().numpy().copy()
        class Timer(StepTimer,TrainerCallback):
            def on_optimizer_step(self,args,state,control,**kw):
                i=state.global_step
                if i<observed:
                    g=optimizer.param_groups[0]
                    save(i,'updated',selected)
                    save(i,'momentum',g['values'][0] if 'momentum_initialized' in g else optimizer.state[selected]['momentum_buffer'])
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                i=state.global_step
                if i<observed:
                    assert all(p.grad is None for p in model.parameters() if p is not selected)
                    save(i,'pre',selected)
                    save(i,'gradient',selected.grad)
                    np.save(out/f'{i}_lr.npy',np.float64(optimizer.param_groups[0]['lr']))
                if state.global_step==0:
                    assert selected.grad.device.type=='cuda'
                    grad=selected.grad.detach().cpu().numpy().copy()
                    assert np.isfinite(grad).all() and np.any(grad)
                    np.save(out/'first_grad.npy',grad)
        optimizer=torch.optim.SGD([selected], lr=.001, momentum=.9)
        timer=Timer(torch,jt,5,10)
        args = Config(output_dir=str(out.parent/'trainer'), max_steps=15, per_device_train_batch_size=2,
                      gradient_accumulation_steps=1, bf16=False, fp16=False, gradient_checkpointing=False,
                      max_grad_norm=0., learning_rate=.001, lr_scheduler_type='constant', save_strategy='no', report_to='none', seed=17,
                      disable_tqdm=True, disable_dropout=True, dataloader_num_workers=0,
                      use_vllm=False, beta=0., num_generations=2, max_completion_length=96,
                      shuffle_dataset=False, loss_type='grpo', mask_truncated_completions=False,
                      importance_sampling_level='token')
        if task=="openenv":
            env_out = out.parent / ('catch-' + out.stem)
            env_out.mkdir()
            environment = RealCatch(torch, Path(os.environ['TRL_OPENENV_PYTHON']), env_out)
        else:
            env_out = out.parent / ('nemo-' + out.stem)
            env_out.mkdir()
            environment = RealNemo(Path(os.environ['TRL_NEMO_PYTHON']), Path(os.environ['TRL_NEMO_CONFIG']),
                                   os.environ['TRL_NEMO_ENDPOINT'], env_out)
        try:
            trainer = Trainer(model=model, args=args, train_dataset=dataset, processing_class=tokenizer,
                              rollout_func=environment, reward_funcs=score,
                              callbacks=[timer], optimizers=(optimizer,None))
        except BaseException:
            environment.close()
            raise
        prepare, logps, loss = trainer._prepare_inputs, trainer._get_per_token_logps_and_entropies, trainer.compute_loss

        def canonical_batch(generation_batch):
            batch = prepare(generation_batch)
            ids = batch['completion_ids'].detach().cpu().numpy().tolist()
            assert len(ids) == 2 and ids[0] != ids[1]
            order = torch.tensor(sorted(range(2), key=ids.__getitem__), device='cuda')
            return {name: (value.index_select(0, order) if isinstance(value, torch.Tensor) and value.ndim
                           and value.shape[0] == 2 else value) for name, value in batch.items()}


        trainer._prepare_inputs=canonical_batch
        trainer.compute_loss=record_loss
        from paired_grpo import paired_grpo
        try:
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
                    coverage = stack.enter_context(original_delta(model, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, train_scale=opts.public_train_scale, clear=opts.public_clear, fixed_children=opts.public_fixed_children, stable_mode=opts.public_mode, static_roster=opts.public_static_roster, roster=trainer if opts.public_roster else None))
                if opts.public_overlap:
                    from jittor_trl_cuda.overlap import FixedRolloutOverlap as InstalledOverlap
                    bindings=environment.functions["nemo_gym_rollout_func"].__globals__
                    overlap=stack.enter_context(InstalledOverlap(
                        bindings,"call_nemo_gym_agents",environment.records,
                        warmup=5,steps=15,period=len(rows),frozen_policy=True,fixed_requests=True,
                        state_token=lambda:(environment.source_commit,task,rows)))
                if opts.public_history:
                    from jittor_trl_cuda.prefix import rollout_history
                    history_counts=stack.enter_context(rollout_history(
                        model.model,text.norm,capacity=64,
                        state_token=lambda core:(tokenizer.pad_token_id,task,config.use_cache,"fp32",17)))
                if jt and not opts.nonfla:
                    stack.enter_context(paired_grpo())
                    if task == "nemo_gym":
                        overlap=stack.enter_context(FixedRolloutOverlap(environment, frozen_policy=True,
                                                                      fixed_requests=True, period=len(rows)))
                    for net in (model,):
                        decoder = net.model.text_model if hasattr(net.model, "text_model") else net.model.language_model
                        entries = [(layer, "forward", _frozen(layer, torch)) for layer in decoder.layers]
                        if opts.ordered_frozen:
                            entries.extend(ordered_entries(decoder, net.lm_head, torch, jt,
                                                           readout=not (opts.batch_readout or opts.rollout_readout)))
                        else:
                            choose = flat_expansions if opts.flat_expansions else frozen_norms
                            hits.append(stack.enter_context(choose(decoder, torch, jt)))
                        if opts.tiled_readout:
                            from tiled_readout import tiled_entry
                            entries.append(tiled_entry(net.lm_head, torch, tiles))
                        if opts.batch_readout:
                            entries.append(batch_entry(net.lm_head, torch, jt))
                        stack.enter_context(_temporary(entries))
                    if opts.rollout_readout:
                        from rollout_readout import rollout_readout
                        stack.enter_context(rollout_readout(model, torch, jt, task=task, experimental=True))
                    stack.enter_context(fixed_training(trainer, model, optimizer, selected))
                    if opts.trajectory_delta:
                        from qwen_trajectory_delta import short_delta
                        coverage = stack.enter_context(short_delta(model,))
                result = trainer.train()
                if jt and opts.tiled_readout:
                    assert tiles["backward"] >= 15
            if coverage is not None and not opts.nonfla:
                assert coverage["used"] > 0
        finally:
            environment.close()
        if task=="nemo_gym":
            assert len(waits)==15
            (out/"rollout_sec.json").write_text(json.dumps(waits))
            if overlap:
                (out/"wait_times.json").write_text(json.dumps(overlap.times))
        assert len(environment.records)==15
        expected=[hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest() for x in environment.records]
        if task=='openenv': assert len(set(expected))==15
        (out/'episodes.json').write_text(json.dumps(environment.records))
        final=selected.detach().cpu().numpy().copy()
        assert np.isfinite(final).all() and np.any(initial!=final)
        np.save(out/'final.npy',final)
        np.save(out/'initial.npy',initial)
        if frozen_history is not None:
            assert history_counts["misses"] > 0
        sync(torch,jt)
        after=jt.core.backend_fallback_count() if jt else None
        assert before==after
        timing=timer.result()
        changed=[k for k,v in model_fingerprints(model).items() if v!=state[k]]
        assert len(changed)==1 and changed[0].endswith('.norm.weight') and len(history)==observed
        (out/'placement.json').write_text(json.dumps(dict(changed=changed,checked=checked,history=history,job=os.environ['SLURM_JOB_ID'],workers=0)))
        info=dict(nonfla=opts.nonfla,cuda_extension=opts.cuda_extension,status='trajectory_only' if opts.trajectory else 'screening_completed',backend=backend,task=task,model=name,iterations=10,warmup=5,
            checkpoint=str(checkpoint),scope='NeMo Gym 3 weather prompts repeated 5 times, independent frozen Qwen3 rollout, train final norm' if task=='nemo_gym' else '15 sequential steps disjoint seed ranges, within-step identical history reuse, real OpenEnv Catch greedy policy, final text norm, no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(result.training_loss),lr=.001,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=dict(rows=expected,batches=history),
            fallback_before=before,fallback_after=after,rollout_readout=opts.rollout_readout,tiles=tiles,projection_hits=hits,history_counts=history_counts,delta=coverage,l4_accepted=False)
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
