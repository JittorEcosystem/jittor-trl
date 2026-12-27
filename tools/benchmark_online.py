"""PRM800K constrained greedy online preferences with a deterministic label judge."""
import argparse
import copy
from contextlib import ExitStack, nullcontext
from pathlib import Path


TRAINERS = {'online_dpo': ('OnlineDPOConfig', 'OnlineDPOTrainer'),
            'nash_md': ('NashMDConfig', 'NashMDTrainer'), 'xpo': ('XPOConfig', 'XPOTrainer')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "preferences", "output", "logit-scratch"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "jittor"), required=True)
    parser.add_argument("--task", choices=tuple(TRAINERS), required=True)
    for flag in ("static-rollout", "share-prefix", "trajectory-delta", "flat-expansions", "ordered-frozen", "batch-readout"):
        parser.add_argument("--"+flag, action="store_true")
    parser.add_argument("--nonfla", action="store_true")
    parser.add_argument("--cuda-extension", action="store_true")
    parser.add_argument("--public-prefix",action="store_true")
    parser.add_argument("--public-blocks", action="store_true")
    parser.add_argument("--public-norms", action="store_true")
    parser.add_argument("--public-expansions", action="store_true")
    parser.add_argument("--public-nonexpanding", action="store_true")
    parser.add_argument("--public-readout", action="store_true")
    parser.add_argument("--public-scaled", action="store_true")
    parser.add_argument("--public-power", action="store_true")
    parser.add_argument("--public-clear", action="store_true")
    parser.add_argument("--public-walk", action="store_true")
    from nonfla_guard import add_roster_options, validate_roster_options
    add_roster_options(parser)
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--compare-tail", action="store_true")
    parser.add_argument("--public-online-suffix", action="store_true")
    parser.add_argument("--public-scoring-only", action="store_true",
                        help="Restrict shared frozen features to paired text scoring")
    parser.add_argument("--public-output-only", action="store_true",
                        help="Declare the named fields output-only in cache-free text scoring")
    parser.add_argument("--public-score-metadata", action="append", default=[])
    parser.add_argument("--public-paired-decode", action="store_true")
    parser.add_argument("--public-implicit-positions", action="store_true")
    parser.add_argument("--public-prefill", action="store_true")
    parser.add_argument("--public-replay-min-ms",type=float,default=0.)
    parser.add_argument("--public-independent-rollout", action="store_true")
    parser.add_argument("--public-mixture-last", action="store_true")
    parser.add_argument("--public-functional-l2", action="store_true")
    opts = parser.parse_args()
    if opts.public_functional_l2 and not (
            opts.backend == "jittor" and opts.nonfla and opts.cuda_extension):
        parser.error("--public-functional-l2 requires the isolated Jittor CUDA candidate")
    if opts.public_mixture_last and not (
            opts.task == "nash_md" and opts.public_prefill and opts.backend == "jittor"
            and opts.nonfla and opts.cuda_extension and not opts.compare_tail):
        parser.error("Last-row mixture requires paired Nash-MD generation with full model outputs")
    if opts.public_independent_rollout and not (
            opts.backend == "jittor" and opts.nonfla and opts.cuda_extension
            and opts.task in ("online_dpo", "rloo") and not opts.static_rollout):
        parser.error("Independent rollout requires live Jittor CUDA Online DPO or RLOO in non-FLA mode")
    if opts.public_replay_min_ms and not (opts.nonfla and opts.cuda_extension and not opts.public_blocks):
        parser.error("Frozen replay requires exclusive ownership of isolated layers")
    if opts.public_scoring_only and (opts.task != "online_dpo" or not opts.public_prefix):
        parser.error("Scoring-only reuse requires the Online DPO prefix")
    if opts.public_implicit_positions and not opts.public_prefill:
        parser.error("Implicit position scope requires paired prefill")
    if opts.public_paired_decode and not opts.public_prefill:
        parser.error("Paired decoding requires paired prefill")
    if opts.public_prefill and (not opts.public_prefix or opts.public_score_metadata
                                or opts.task not in ("xpo", "nash_md")):
        parser.error("Paired prefill requires a plain shared completion prefix")
    if opts.public_output_only and (not opts.public_score_metadata or not opts.public_prefix
                                    or not opts.nonfla or not opts.cuda_extension):
        parser.error("Output-only fields require named metadata in isolated CUDA prefix scoring")
    if opts.public_score_metadata and (not opts.public_prefix or opts.task not in ("xpo", "nash_md", "online_dpo")):
        parser.error("Read-only metadata requires an isolated completion scoring scope")
    if opts.compare_tail and not opts.nonfla:
        parser.error("Effective tail comparison requires isolated scoring")
    if opts.public_online_suffix and not (opts.compare_tail and opts.cuda_extension):
        parser.error("Public suffix requires candidate and matched tail comparison")
    validate_roster_options(parser, opts)
    if opts.trajectory and not opts.nonfla:
        parser.error("Full trajectories require isolated arms")
    observed = 15 if opts.trajectory else 3
    if (opts.public_walk or opts.public_prefix or opts.public_blocks or opts.public_norms or opts.public_nonexpanding or opts.public_expansions or opts.public_readout or opts.public_scaled or opts.public_power or opts.public_clear or opts.public_roster) and not (opts.cuda_extension and opts.nonfla):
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
        elif opts.nonfla and task in ("xpo","nash_md"):
            from jittor_trl_cuda import enable_score_compatibility
            enable_score_compatibility(task=task)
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
        from transformers import AutoModelForImageTextToText, AutoTokenizer, LogitsProcessor, LogitsProcessorList, TrainerCallback
        from trl.experimental.judges import BasePairwiseJudge

        task_package = importlib.import_module(f'trl.experimental.{task}')
        Config, Trainer = (getattr(task_package, name) for name in TRAINERS[task])
        trainer_module = sys.modules[Trainer.__module__]
        lock = json.loads((repo / 'upstream/lock.json').read_text())
        assert hashlib.sha256(Path(trainer_module.__file__).read_bytes()).hexdigest() == lock['files'][
            f'trl/experimental/{task}/{task}_trainer.py']
        model, loading = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), config=config, dtype=torch.float32, attn_implementation='eager',
            local_files_only=True, trust_remote_code=False, output_loading_info=True)
        assert not any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
        model = model.to('cuda').requires_grad_(False)
        if name=='gemma':
            from real_model_vision_trajectory import initialize_positions_on_cuda
            initialize_positions_on_cuda(torch,model)
        model.config.use_cache = False
        model.config.pad_token_id = tokenizer.pad_token_id
        model.config.get_text_config().pad_token_id = tokenizer.pad_token_id
        body = 'text_model' if hasattr(model.model, 'text_model') else 'language_model'
        selected = getattr(model.model, body).norm.weight
        shared = {id(t): t for t in (*model.parameters(), *model.buffers()) if t is not selected}
        reference = copy.deepcopy(model, shared).eval()
        reference_weight = getattr(reference.model, body).norm.weight
        assert reference_weight is not selected and not reference_weight.requires_grad
        assert all((a is b) == (a is not selected) for a, b in zip(model.parameters(), reference.parameters(), strict=True))
        selected.requires_grad_(True)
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
        np.testing.assert_array_equal(physical(reference_weight),physical(selected))
        initial=selected.detach().cpu().numpy().copy()
        optimizer=torch.optim.SGD([selected],lr=.001,momentum=.9)
        inputs,values,steps={},{},[0]
        def digest(value):
            data=value.detach().cpu().numpy().copy()
            return [str(data.dtype),list(data.shape),hashlib.sha256(data.tobytes()).hexdigest()]
        def take(t):
            a=physical(t)
            assert np.isfinite(a).all()
            return a
        def save(k,t):
            np.save(out/(k+'.npy'),take(t))
        from logit_comparison import record_logits
        indices=[]
        def pre_observer(role):
            def before(module, args, kwargs):
                ids = args[0] if args else kwargs['input_ids']
                index = calls[role]
                inputs[f'{role}.{index}.ids'] = digest(ids)
                if kwargs.get('attention_mask') is not None:
                    inputs[f'{role}.{index}.mask'] = digest(kwargs['attention_mask'])
            return before

        def post_observer(role):
            def after(module, args, output):
                logits = output.logits
                if opts.compare_tail and not policy_generation:
                    keep = config.max_new_tokens + 1
                    assert logits.shape[1] == (keep if opts.public_online_suffix else config.max_length)
                    logits = logits[:, -keep:]
                record_logits(take(logits),opts.logit_scratch,out,len(indices),backend)
                indices.append([steps[0],role,calls[role]])
                calls[role] += 1
            return after

        calls = {'policy': 0, 'reference': 0}
        handles = []
        for role, owner in (('policy', model), ('reference', reference)):
            handles.append(owner.register_forward_pre_hook(pre_observer(role), with_kwargs=True))
            handles.append(owner.register_forward_hook(post_observer(role)))
        class Record(TrainerCallback):
            def on_pre_optimizer_step(self, args, state, control, **kwargs):
                if state.global_step>=observed: return
                assert all(p.grad is None for p in model.parameters() if p is not selected)
                assert all(p.grad is None for p in reference.parameters())
                step=state.global_step
                if step>=observed: return
                assert step==steps[0]
                values[f'{step}/gradient']=take(selected.grad)
                values[f'{step}/pre']=take(selected)
                values[f'{step}/lr']=np.asarray(optimizer.param_groups[0]['lr'],dtype=np.float64)
                assert np.any(values[f'{step}/gradient'])
            def on_optimizer_step(self,args,state,control,**kwargs):
                step=state.global_step
                if step>=observed: return
                values[f'{step}/updated']=take(selected)
                group=optimizer.param_groups[0]
                if 'momentum_initialized' in group:
                    assert group['momentum_initialized'][0]
                    momentum=group['values'][0]
                else:
                    momentum=optimizer.state[selected]['momentum_buffer']
                values[f'{step}/momentum']=take(momentum)
                assert np.any(values[f'{step}/updated']!=values[f'{step}/pre'])
            def on_step_end(self,args,state,control,**kwargs):
                if state.global_step==observed:
                    for h in handles:
                        h.remove()
                    for k,v in values.items():
                        np.save(out/(k.replace('/','_')+'.npy'),v)
                steps[0]=state.global_step

        raw=opts.preferences.read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='ccb51eaef73e97ead02f04e8c470a53923b71f1bcc75184128d65706b4508243'
        rows=json.loads(raw)
        prompt=[r['prompt'] for r in rows]
        dataset=Dataset.from_list([{'prompt':p} for p in prompt])
        allowed=[tokenizer.encode(x,add_special_tokens=False)[0] for x in (' Yes',' yes','Yes','yes',' No',' no','No','no')]
        assert len(set(allowed))==8 and not set(allowed).intersection(tokenizer.all_special_ids)
        domains = (allowed[:4],allowed[4:8])

        labels=dict(zip(prompt,[row['label'] for row in rows],strict=True))
        assert len(labels)==15
        class Constrain(LogitsProcessor):
            def __init__(self, role):
                self.role = role

            def __call__(self, input_ids, scores):
                assert scores.ndim == 2, (self.role, tuple(input_ids.shape), tuple(scores.shape))
                assert input_ids.shape[1] in (254,255)
                rows = scores.shape[0]
                bias = np.full(tuple(scores.shape), -np.inf, dtype=np.float32)
                for row in range(rows):
                    domain = row % 2 if task == 'online_dpo' and rows == 2 else int(self.role != 'policy')
                    bias[row, domains[domain] if input_ids.shape[1]==254 else [tokenizer.eos_token_id]] = 0
                return scores + torch.tensor(bias, device='cuda')

        # Online DPO generates once with the policy alone. Its successive
        # prefixes differ by construction. Only its paired scoring can reuse
        # the frozen prefix. Mixture trainers can share during rollout too.
        policy_generation = False

        def wrap_generate(original, role):
            def generate(*args, **kwargs):
                assert 'logits_processor' not in kwargs
                nonlocal policy_generation
                previous = policy_generation
                policy_generation = opts.compare_tail or task == "online_dpo"
                try:
                    output = original(*args, logits_processor=LogitsProcessorList([Constrain(role)]), **kwargs)
                finally:
                    policy_generation = previous
                key=f'{steps[0]}/{role}.generated'
                assert key not in inputs
                inputs[key] = digest(output)
                return output
            return generate

        original_policy, original_ref = model.generate, reference.generate
        rollout = original_policy
        if opts.public_independent_rollout:
            from jittor_trl_cuda.online_memory import independent_rollout
            rollout, rollout_stats = independent_rollout(rollout)
        model.generate = wrap_generate(rollout, 'policy')
        reference.generate = wrap_generate(original_ref, 'reference')
        mixture = getattr(trainer_module, 'GeometricMixtureWrapper', None)
        original_mix = mixture.generate if mixture else None
        original_prepare = mixture.prepare_inputs_for_generation if mixture else None
        normalized = []
        expert_switches = []
        added_expert_setter = False
        if mixture is not None:
            mixture.generate = wrap_generate(original_mix, 'mixture')

            def prepare(self, *args, **kwargs):
                prepared = original_prepare(self, *args, **kwargs)
                if 'logits_to_keep' in prepared and prepared['logits_to_keep'] is None:
                    normalized.append(tuple(prepared['input_ids'].shape))
                    prepared = {key: value for key, value in prepared.items() if key != 'logits_to_keep'}
                return prepared

            mixture.prepare_inputs_for_generation = prepare
            if not hasattr(mixture, 'set_experts_implementation'):
                def set_experts(self, implementation):
                    self.model.set_experts_implementation(implementation)
                    self.ref_model.set_experts_implementation(implementation)
                    expert_switches.append(implementation)

                mixture.set_experts_implementation = set_experts
                added_expert_setter = True

        class Judge(BasePairwiseJudge):
            def judge(self, prompts, completions, shuffle_order=True, return_scores=False):
                key=f'{steps[0]}/judged'
                assert len(prompts) == len(completions) == 1 and key not in inputs
                inputs[key] = hashlib.sha256(json.dumps([prompts, completions]).encode()).hexdigest()
                first, second = completions[0]
                assert first != second
                pair=[c.strip().lower() for c in (first,second)]
                assert set(pair)=={'yes','no'},pair
                rank=pair.index('yes' if labels[prompts[0]] else 'no')
                inputs[f'{steps[0]}/row']=prompt.index(prompts[0])
                inputs[f'{steps[0]}/rank']=rank
                score=0.25 if rank else 0.75
                values[f'{steps[0]}/judge.score']=np.asarray([score],dtype=np.float32)
                return [score] if return_scores else [rank]

        class Timer(StepTimer,TrainerCallback):
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                if state.global_step==0:
                    assert selected.grad.device.type=='cuda'
                    grad=selected.grad.detach().cpu().numpy().copy()
                    assert np.isfinite(grad).all() and np.any(grad)
                    np.save(out/'first_grad.npy',grad)
            def on_step_begin(self,args,state,control,**kw):
                steps[0]=state.global_step
                return super().on_step_begin(args,state,control,**kw)
        timer=Timer(torch,jt,5,10)
        data=dataset
        from unittest.mock import patch
        original_call=type(tokenizer).__call__
        def padded(self,*a,**kw):
            if self is tokenizer and kw.get('padding') and kw.get('return_tensors')=='pt':
                kw.update(padding='max_length',max_length=254)
            return original_call(self,*a,**kw)
        config = Config(output_dir=str(out / 'trainer'), max_steps=15, max_length=256, max_new_tokens=2,
                        per_device_train_batch_size=1, gradient_accumulation_steps=1, gradient_checkpointing=False,
                        bf16=False, fp16=False, max_grad_norm=0., seed=17, save_strategy='no',
                        report_to='none', disable_tqdm=True, dataloader_num_workers=0, use_vllm=False,
                        generation_kwargs={'do_sample': False, 'use_cache': False}, learning_rate=0.001,lr_scheduler_type="constant")
        try:
            trainer = Trainer(model=model, ref_model=reference, judge=Judge(), args=config, train_dataset=data,
                              processing_class=tokenizer, callbacks=[timer,Record()],
                              optimizers=(optimizer,None))
            if task in ("xpo","nash_md"):
                tokenize = trainer.tokenize_row
                def aligned(row, *args, **kw):
                    data = tokenize(row, *args, **kw)
                    n = config.max_length - config.max_new_tokens - len(data["prompt_input_ids"])
                    if n < 0:
                        raise ValueError("Prompt exceeds the configured input length")
                    data["prompt_input_ids"] = [tokenizer.pad_token_id]*n + list(data["prompt_input_ids"])
                    data["prompt_attention_mask"] = [0]*n + list(data["prompt_attention_mask"])
                    return data
                trainer.tokenize_row = aligned
            trainer._get_train_sampler=lambda *a,**kw:torch.utils.data.SequentialSampler(data)
            original_backward=trainer.accelerator.backward
            def backward(loss,*a,**kw):
                if steps[0]<observed: save(f'{steps[0]}_loss',loss)
                return original_backward(loss,*a,**kw)
            trainer.accelerator.backward=backward
            from fixed_training import _temporary, fixed_training
            from smol_frozen import _frozen
            from flat_expansions import flat_expansions
            from ordered_frozen import ordered_entries, batch_entry
            from frozen_norms import frozen_norms
            stats = dict(hits=0, misses=0)
            adapter = coverage = None
            hits = []
            with ExitStack() as stack:
                stack.enter_context(patch.object(type(tokenizer), "__call__", padded))
                if opts.nonfla:
                    from nonfla_guard import original_delta
                    coverage = stack.enter_context(original_delta(model, functional_l2=opts.public_functional_l2, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, clear=opts.public_clear, fixed_children=opts.public_fixed_children, stable_mode=opts.public_mode, static_roster=opts.public_static_roster, roster=trainer if opts.public_roster else None))
                    coverage["auxiliary"] = stack.enter_context(original_delta(reference, count_public=False, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, clear=opts.public_clear, roster=trainer if opts.public_roster else None))
                    if opts.public_replay_min_ms:
                        from jittor_trl_cuda.training import frozen_replay
                        for owner, counters in ((model, coverage), (reference, coverage["auxiliary"])):
                            decoder = getattr(owner.model, "text_model", None)
                            if decoder is None:
                                decoder = owner.model.language_model
                            counters["layer_replay"] = stack.enter_context(frozen_replay(
                                decoder.layers, deterministic=True, min_ms=opts.public_replay_min_ms,
                                state_token=lambda layer,net=owner:(trainer.args.seed,trainer.args.fp16,
                                                                  trainer.args.bf16,net.training)))
                if jt and opts.nonfla and task == "online_dpo":
                    if opts.public_online_suffix:
                        from jittor_trl_cuda.online_memory import online_suffix
                        coverage["online_suffix"] = stack.enter_context(online_suffix(trainer, causal_suffix=True))
                    from jittor_trl_cuda.online_memory import independent_reference
                    coverage["reference_memory"] = stack.enter_context(independent_reference(trainer, scoring_gate=bool(opts.public_scoring_only or opts.public_score_metadata)))
                    from jittor_trl_cuda.paired import online_pair_slices
                    coverage["pair_slices"] = stack.enter_context(online_pair_slices(trainer))
                prefill = None
                if opts.public_prefill:
                    from jittor_trl_cuda.prefix import PairedPrefill
                    prefill = PairedPrefill(shared_decode=opts.public_paired_decode,
                                            implicit_positions_only=opts.public_implicit_positions)
                if jt and opts.nonfla and task in ("nash_md", "xpo"):
                    from jittor_trl_cuda.online_memory import compact_completion_scores
                    coverage["compact_scores"] = stack.enter_context(
                        compact_completion_scores(trainer, causal_suffix=opts.public_online_suffix, prefill=prefill,
                                                  mixture_last=opts.public_mixture_last))
                if opts.public_walk:
                    from jittor_trl_cuda.training import stable_module_walks
                    owners = [model, reference]
                    if opts.public_prefix:
                        owners.extend((model.model, reference.model))
                    coverage["module_walk"] = stack.enter_context(
                        stable_module_walks(owners, fixed_topology=True))
                if opts.public_prefix:
                    from jittor_trl_cuda.prefix import shared_prefix as installed_prefix
                    from jittor_trl_cuda.online_memory import scoring_active
                    gate = (lambda: scoring_active(trainer)) if "compact_scores" in coverage or opts.public_scoring_only or opts.public_score_metadata else None
                    stats=stack.enter_context(installed_prefix(
                        model.model,reference.model,getattr(model.model,body).norm,
                        getattr(reference.model,body).norm,step=lambda: steps[0],
                        state_token=lambda core:(config.seed,config.bf16,config.fp16),
                        capacity=2, enabled=gate, prefill=prefill, verify_pair=bool(opts.public_score_metadata),
                        shared_metadata=tuple(opts.public_score_metadata),
                        output_only=bool(opts.public_score_metadata and (opts.public_output_only or task=="online_dpo"))))
                    coverage["shared_prefix"]=stats
                if jt and not opts.nonfla:
                    from online_pair import online_pair
                    from online_scores import selected_scores
                    source = getattr(trainer_module, "selective_log_softmax", None)
                    if source is not None:
                        stack.enter_context(patch.object(trainer_module, "selective_log_softmax",
                                                         selected_scores(source, torch)))
                    from shared_prefix import shared_prefix
                    if task=="online_dpo":
                        adapter=stack.enter_context(online_pair(trainer))
                    if task in ("xpo","nash_md") or opts.static_rollout:
                        stack.enter_context(jt.flag_scope(auto_graph_replay=0))
                    if opts.share_prefix:
                        stack.enter_context(_temporary(shared_prefix(
                            model.model, reference.model, body, torch, steps, stats,
                            capacity=1 if task=="online_dpo" else 6,
                            enabled=lambda: not policy_generation,
                        )))
                    snapshots = []
                    for net in (model, reference):
                        if opts.static_rollout:
                            modules = tuple(net.modules())
                            snapshots.append((net, modules))
                            stack.enter_context(_temporary([(net, "modules", lambda ms=modules: list(ms))]))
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
                        coverage = stack.enter_context(short_delta(model, reference))
                result = trainer.train()
                if opts.public_independent_rollout:
                    assert rollout_stats == dict(calls=15, disabled=15), rollout_stats
                    coverage["independent_rollout"] = rollout_stats
            if jt and opts.static_rollout:
                for net, modules in snapshots:
                    if tuple(map(id, modules)) != tuple(map(id, net.modules())):
                        raise RuntimeError("Module graph changed during fixed rollout")
        finally:
            model.generate, reference.generate = original_policy, original_ref
            if mixture is not None:
                mixture.generate = original_mix
                mixture.prepare_inputs_for_generation = original_prepare
                if added_expert_setter:
                    del mixture.set_experts_implementation

        if jt and opts.nonfla and task in ("xpo","nash_md"):
            compact = coverage["compact_scores"]
            assert compact["compact"] == trainer.state.global_step * (4 if task=="xpo" else 2)
            assert compact["fallback"] == 0
        if jt and opts.nonfla and task in ("xpo","nash_md") and not opts.cuda_extension:
            counts = coverage["public_calls"]
            assert counts.get("vector_logp") == trainer.state.global_step * (4 if task == "xpo" else 2), counts
        assert trainer.state.global_step==15 and all(f'{step}/judged' in inputs for step in range(15))
        if jt and opts.nonfla and task == "online_dpo":
            assert coverage["reference_memory"]["no_replay"] == trainer.state.global_step
            assert coverage["pair_slices"] == dict(slices=2*trainer.state.global_step, fallback=0)
        if opts.public_online_suffix:
            suffix = (coverage["online_suffix"] if task == "online_dpo"
                      else coverage["compact_scores"]["suffix"])
            assert suffix["calls"] == (4 if task == "xpo" else 2) * trainer.state.global_step
            assert not suffix["fallback"] and suffix["skipped_rows"] > 0
        assert np.array_equal(initial,reference_weight.detach().cpu().numpy())
        final=selected.detach().cpu().numpy().copy()
        assert np.isfinite(final).all() and np.any(initial!=final)
        np.save(out/'final.npy',final)
        np.save(out/'initial.npy',initial)
        if coverage is not None and not opts.nonfla:
            assert coverage['used']>0
        assert sorted(inputs[f'{i}/row'] for i in range(15))==list(range(15))
        expected=dict(rows=[r['idx'] for r in rows],batches=indices,checks=inputs)
        if opts.compare_tail:
            expected["scoring_tail"] = config.max_new_tokens + 1
        assert all(calls.values())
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
            checkpoint=str(checkpoint),scope='PRM800K 15 steps, constrained Yes/No then EOS, label judge, final text norm, no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(result.training_loss),lr=.001,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=expected,
            fallback_before=before,fallback_after=after,online_pair_sha256=adapter,delta=coverage,static_rollout=opts.static_rollout,prefix=stats,projection_hits=hits,l4_accepted=False)
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
