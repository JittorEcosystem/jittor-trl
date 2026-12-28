"""PPO on fixed PRM800K binary responses with a trainable value head."""
import argparse
import copy
from contextlib import ExitStack, nullcontext
from pathlib import Path


def _readout_roles(parser, opts):
    if opts.public_reference_readout and not (
            opts.backend == "jittor" and opts.nonfla and opts.cuda_extension and not opts.public_readout):
        parser.error("Reference-only readout requires isolated CUDA extension")
    if opts.public_response_backward and not (opts.nonfla and opts.cuda_extension and not opts.public_readout):
        parser.error("Response backward requires isolated, unmodified output projection")
    return opts.public_readout, opts.public_readout or opts.public_reference_readout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "preferences", "output", "logit-scratch"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "jittor"), required=True)
    parser.add_argument("--task", choices=("ppo",), required=True)
    for flag in ("reuse-critic", "static-rollout", "trajectory-delta", "flat-expansions", "ordered-frozen", "batch-readout"):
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
    parser.add_argument("--public-critic",action="store_true")
    parser.add_argument("--trajectory", action="store_true")
    parser.add_argument("--public-no-policy-cache", action="store_true")
    parser.add_argument("--public-no-critic-cache", action="store_true")
    parser.add_argument("--public-critic-order", action="store_true")
    parser.add_argument("--public-replay-min-ms",type=float,default=0.)
    parser.add_argument("--public-no-score-cache", action="store_true")
    parser.add_argument("--public-executor-only",action="store_true")
    parser.add_argument("--public-response-backward",action="store_true")
    parser.add_argument("--public-reference-readout", action="store_true",
                        help="Pack eligible frozen reference projections only, leaving the policy head unchanged.")
    parser.add_argument("--public-policy-value", action="store_true")
    parser.add_argument("--public-walk", action="store_true")
    parser.add_argument("--public-stable-entropy", action="store_true")
    parser.add_argument("--public-functional-l2", action="store_true")
    parser.add_argument("--isolate-response-slice", action="store_true",
                        help="Clone the response slice before temperature scaling in both Jittor arms.")
    parser.add_argument("--public-text-critic", action="store_true")
    parser.add_argument("--public-gates", action="store_true")
    opts = parser.parse_args()
    if opts.public_text_critic and not opts.public_no_critic_cache: parser.error("Expected cache-free critic")
    if opts.public_gates and not (opts.cuda_extension and opts.nonfla): parser.error("Expected CUDA extension")
    if opts.public_functional_l2 and not (opts.cuda_extension and opts.nonfla):
        parser.error("Functional L2 requires the isolated CUDA candidate")
    if opts.isolate_response_slice and not (opts.backend == "jittor" and opts.nonfla and not opts.public_response_backward):
        parser.error("Response isolation requires the original backward and non-FLA Jittor")
    if (opts.public_policy_value or opts.public_walk) and not opts.isolate_response_slice:
        parser.error("Paired scoring and module walks require isolated responses")
    if opts.public_stable_entropy and (not opts.cuda_extension or not opts.nonfla or opts.public_response_backward): parser.error("Require isolated PPO metric")
    if (opts.public_policy_value or opts.public_walk) and not (opts.cuda_extension and opts.nonfla and opts.public_no_policy_cache and (not opts.public_critic or opts.public_text_critic) and not opts.public_response_backward): parser.error("Require independent paired calls")
    policy_readout, reference_readout = _readout_roles(parser, opts)
    if opts.public_executor_only and not opts.public_replay_min_ms:
        parser.error("Executor-only replay requires active layer replay")
    if opts.public_no_score_cache and not (opts.nonfla and opts.cuda_extension and not opts.public_no_critic_cache):
        parser.error("Independent cache-free scores require the isolated candidate")
    if opts.public_replay_min_ms and not (opts.nonfla and opts.cuda_extension and not opts.public_blocks):
        parser.error("Frozen replay requires exclusive ownership of isolated layers")
    if opts.public_critic_order and not opts.public_no_critic_cache:
        parser.error("Row permutation requires cache-free critic scoring")
    if opts.public_no_critic_cache and not opts.public_critic:
        parser.error("Explicit KV suppression requires the shared critic")
    if opts.public_no_policy_cache and not (opts.nonfla and opts.cuda_extension):
        parser.error("Policy scoring option requires the public candidate")
    if opts.trajectory and not opts.nonfla:
        parser.error("Full trajectories require isolated arms")
    observed = 15 if opts.trajectory else 3
    if opts.public_critic and not (opts.nonfla and opts.cuda_extension):
        parser.error("Shared critic scoring requires the isolated candidate")
    if (opts.public_blocks or opts.public_norms or opts.public_nonexpanding or opts.public_expansions or opts.public_readout or opts.public_scaled or opts.public_power or opts.public_clear) and not (opts.cuda_extension and opts.nonfla):
        parser.error("Public model optimizations require the isolated CUDA candidate")
    if opts.cuda_extension and opts.backend != "jittor":
        parser.error("CUDA adapter requires Jittor")
    if opts.nonfla and any(getattr(opts, key, False) for key in (
            "share_prefix", "static_rollout", "reuse_critic", "ordered_frozen",
            "trajectory_delta", "flat_expansions", "batch_readout", "tiled_readout", "rollout_readout")):
        parser.error("Private optimization requested during isolated comparison")
    if (opts.reuse_critic or opts.static_rollout) and opts.backend != "jittor":
        parser.error("Rollout optimizations require the Jittor benchmark")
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
            enable_score_compatibility(task="ppo")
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
        import functools
        config = AutoConfig.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        name = {"qwen3_5": "qwen", "gemma4": "gemma", "smolvlm": "smol"}[config.model_type]
        from transformers import LogitsProcessor, LogitsProcessorList
        from trl.experimental.ppo import PPOConfig,PPOTrainer
        tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True, trust_remote_code=False)
        tokenizer.padding_side = 'left'
        assert tokenizer.pad_token_id is not None and tokenizer.eos_token_id is not None
        actor, loading = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), dtype=torch.float32, attn_implementation='eager',
            local_files_only=True, trust_remote_code=False, output_loading_info=True)
        assert not any(loading.get(k) for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs'))
        actor = actor.to('cuda').requires_grad_(False)
        if name=='gemma':
            from real_model_vision_trajectory import initialize_positions_on_cuda
            initialize_positions_on_cuda(torch,actor)
        actor.config.use_cache = False
        text = actor.model.text_model if actor.config.model_type == 'smolvlm' else actor.model.language_model
        selected = text.norm.weight
        shared = {id(t): t for t in (*actor.parameters(), *actor.buffers()) if t is not selected}
        reference = copy.deepcopy(actor, shared).eval()
        assert all((a is b) == (a is not selected) for a, b in zip(actor.parameters(), reference.parameters(), strict=True))
        selected.requires_grad_(True)
        width = int(selected.shape[0])

        class ScoreModel(torch.nn.Module):
            base_model_prefix = 'model'

            def __init__(self, scale):
                super().__init__()
                self.model = reference.model
                self.score = torch.nn.Linear(width, 1, bias=False, device='cuda', dtype=torch.float32)
                with torch.no_grad():
                    weights = np.linspace(-scale, scale, width, dtype=np.float32).reshape(1, width)
                    self.score.weight.copy_(torch.tensor(weights, device='cuda'))

        value = ScoreModel(0.005)
        from types import SimpleNamespace
        class Rule(torch.nn.Module):
            def forward(self, input_ids,**kwargs):
                assert tuple(input_ids.shape)==(2,256)
                first=input_ids[:,254:255]
                is_yes=first==valid[0]
                for t in valid[1:4]:is_yes=is_yes|(first==t)
                index=len(generated)-1
                sign=1. if rows[index]['label'] else -1.
                y=(is_yes.float()*2.-1.)*sign
                return SimpleNamespace(hidden_states=(y.unsqueeze(-1).expand(2,256,1).contiguous(),))
        class LabelReward(torch.nn.Module):
            base_model_prefix='model'
            def __init__(self):
                super().__init__()
                self.model=Rule()
                self.score=torch.nn.Identity()
        reward=LabelReward().eval()
        parameters = {'policy': selected, 'value': value.score.weight}

        def inventory():
            return {k: fingerprints(m) for k,m in [('policy',actor),('reference',reference),('reward',reward.score),('value',value.score)]}
        state0=inventory()
        (out/'state.json').write_text(json.dumps(state0,sort_keys=True))
        checked=[]
        def physical(x):
            assert x.device.type=='cuda'
            if jt:
                x.sync()
                assert x.location()=='device' and jt.core.dispatch_context([x])[0]=='cuda'
            checked.append(list(x.shape))
            arr=x.detach().cpu().numpy().copy()
            assert np.isfinite(arr).all()
            return arr
        def flat(values):
            return np.concatenate([physical(v).ravel() for v in values])
        def save(k,x):
            assert not (out/(k+'.npy')).exists()
            np.save(out/(k+'.npy'),x)
        save('initial',flat(parameters.values()))
        generated,losses=[],[]
        from logit_comparison import record_logits
        seen={}
        batches=[]
        def record(label):
            def hook(module,args,result):
                i=len(losses)//2
                if i>=observed:return
                key=str(i)+'_'+label
                j=seen.get(key,0)

                if label in ('policy','reference'):
                    # Observe the output consumed by the trainer. A child LM head
                    # may run additional times during automatic graph capture.
                    record_logits(physical(result.logits),opts.logit_scratch,out,len(batches),backend)
                    batches.append([i,label,j])
                else:
                    save(key+str(j),physical(result))
                seen[key]=j+1
            return hook
        handles=[m.register_forward_hook(record(label)) for m,label in ((actor,'policy'),(reference,'reference'),(value.score,'value'),(reward.score,'reward'))]
        raw=opts.preferences.read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='ccb51eaef73e97ead02f04e8c470a53923b71f1bcc75184128d65706b4508243'
        rows=json.loads(raw)
        valid=[tokenizer.encode(x,add_special_tokens=False)[0] for x in (' Yes',' yes','Yes','yes',' No',' no','No','no')]
        assert len(set(valid))==8 and not set(valid).intersection(tokenizer.all_special_ids)
        class Domains(LogitsProcessor):
            def __call__(self, input_ids, scores):
                bias = np.full(tuple(scores.shape), -np.inf, dtype=np.float32)
                for i in range(scores.shape[0]):
                    bias[i, valid[4 * (i % 2):4 * (i % 2) + 4] if input_ids.shape[1]==254 else [tokenizer.eos_token_id]] = 0
                return scores + torch.tensor(bias, device='cuda')

        original_generate = actor.generate

        def generate(*args, **kwargs):
            result = original_generate(*args, **kwargs, do_sample=False, use_cache=False,
                                       logits_processor=LogitsProcessorList([Domains()]))

            generated.append(result.sequences.detach())
            return result
        actor.generate=generate
        tokens=[tokenizer.encode(r['prompt'],add_special_tokens=False) for r in rows]
        assert all(0<len(ids)<=254 for ids in tokens)
        padded=[[tokenizer.pad_token_id]*(254-len(ids))+ids for ids in tokens]
        data=Dataset.from_list([{'input_ids':p} for p in padded for _ in range(2)])
        config = PPOConfig(output_dir=str(out.parent / 'trainer'), per_device_train_batch_size=1,
                           per_device_eval_batch_size=2, gradient_accumulation_steps=2, total_episodes=30,
                           num_mini_batches=1, num_ppo_epochs=1, local_rollout_forward_batch_size=2,
                           response_length=2, num_sample_generations=0, whiten_rewards=False, fp16=False,
                           bf16=False, tf32=False, gradient_checkpointing=False, max_grad_norm=0.,
                           report_to='none', save_strategy='no', disable_tqdm=True, seed=17, data_seed=17,
                           learning_rate=0.001, dataloader_num_workers=0, lr_scheduler_type='constant')

        class Timer(StepTimer,TrainerCallback):
            pass
        timer=Timer(torch,jt,5,10)
        ticks=[]
        class CountedSGD(torch.optim.SGD):
            def step(self,*a,**kw):
                ticks.append(len(losses))
                return super().step(*a,**kw)
        optimizer=CountedSGD(list(parameters.values()),lr=.001,momentum=.9)
        vector_check = None
        if jt and opts.nonfla and not opts.cuda_extension and opts.task == "ppo":
            from check_nonfla import vector_owner
            vector_check = vector_owner(opts.task)
        trainer = PPOTrainer(args=config, processing_class=tokenizer, model=actor, ref_model=reference,
                             reward_model=reward, value_model=value, train_dataset=data, eval_dataset=data,
                             callbacks=[timer], optimizers=(optimizer,None))
        from torch.utils.data import DataLoader

        trainer.dataloader = trainer.accelerator.prepare(DataLoader(data, batch_size=2, shuffle=False, drop_last=True,
                                                                   collate_fn=trainer.data_collator))

        gs=trainer.accelerator.gradient_state
        gs.plugin_kwargs['sync_with_dataloader']=False
        assert not gs.sync_with_dataloader and gs.num_steps==2
        assert config.local_batch_size==2 and len(trainer.dataloader)==15
        loader=trainer.dataloader
        class Timed:
            def __len__(self):
                return len(loader)
            def __iter__(self):
                for batch in loader:
                    timer.on_step_begin(config,trainer.state,trainer.control)
                    yield batch
        trainer.dataloader=Timed()
        backward=trainer.accelerator.backward
        def capture(loss,*args,**kwargs):
            i=len(losses)//2
            if i<observed:
                save(f'{len(losses)}_loss',physical(loss).reshape(()))
                save(f'{len(losses)}_micro_pre',flat(parameters.values()))
                if len(losses)%2==0:save(f'{i}_pre',flat(parameters.values()))
                if len(losses)%2==0:save(f'{i}_lr',np.float64(optimizer.param_groups[0]['lr']))
            losses.append(loss.detach())
            result=backward(loss,*args,**kwargs)
            if i<observed:
                assert all(p.grad is None for p in actor.parameters() if p is not selected)
                assert all(p.grad is None for p in reference.parameters())
                gradient=flat(v.grad for v in parameters.values())
                save(f'{len(losses)-1}_micro_grad',gradient)
                if len(losses)%2:return result
                save(f'{i}_gradient',gradient)
                if jt and opts.nonfla and i==0:
                    baseline=out.parent/"native"/"0_gradient.npy"
                    if baseline.is_file():
                        np.testing.assert_allclose(gradient,np.load(baseline),atol=1e-5,rtol=1e-4,equal_nan=False)
            if len(losses)==2:
                grad=np.concatenate([v.grad.detach().cpu().numpy().ravel() for v in parameters.values()])
                assert np.isfinite(grad).all() and np.any(grad)
                np.save(out/'first_grad.npy',grad)
            return result
        trainer.accelerator.backward=capture
        step=trainer.optimizer.step
        def observe_step(*a,**kw):
            result=step(*a,**kw)
            assert trainer.accelerator.sync_gradients==(len(losses)%2==0)
            if len(losses)%2:return result
            i=len(losses)//2-1
            if i<observed:
                save(f'{i}_updated',flat(parameters.values()))
                g=optimizer.param_groups[0]
                items=g['values'] if 'momentum_initialized' in g else [optimizer.state[p]['momentum_buffer'] for p in parameters.values()]
                save(f'{i}_momentum',flat(items))
                if i==observed-1:
                    for h in handles:h.remove()
            return result
        trainer.optimizer.step=observe_step
        np.random.seed(17)
        from fixed_training import _temporary, fixed_training
        from smol_frozen import _frozen
        from flat_expansions import flat_expansions
        from ordered_frozen import ordered_entries, batch_entry
        from frozen_norms import frozen_norms
        coverage = None
        hits = []
        def frozen_block(layer):
            frozen = _frozen(layer, torch)
            @functools.wraps(frozen)
            def run(*args, **kw):
                with jt.flag_scope(auto_graph_replay=replay):
                    return frozen(*args, **kw)
            return run
        replay = jt.flags.auto_graph_replay if jt else None
        reuse = dict(hits=0, misses=0)
        snapshots = []
        with ExitStack() as stack:
            if opts.public_functional_l2:
                from jittor_transformers_cuda import functional_l2_norms
                module=sys.modules[type(actor).__module__]
                l2calls=stack.enter_context(functional_l2_norms(module))
            if opts.nonfla:
                from nonfla_guard import original_delta
                coverage = stack.enter_context(original_delta(actor, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=policy_readout, scaled=opts.public_scaled, power=opts.public_power, gates=opts.public_gates, clear=opts.public_clear))
                coverage["auxiliary"] = stack.enter_context(original_delta(reference, count_public=False, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=reference_readout, scaled=opts.public_scaled, power=opts.public_power, gates=opts.public_gates, clear=opts.public_clear))
                if opts.public_replay_min_ms:
                    from jittor_trl_cuda.training import frozen_replay
                    for owner, counters in ((actor, coverage), (reference, coverage["auxiliary"])):
                        decoder = getattr(owner.model, "text_model", None)
                        if decoder is None:
                            decoder = owner.model.language_model
                        counters["layer_replay"] = stack.enter_context(frozen_replay(
                            decoder.layers, deterministic=True, min_ms=opts.public_replay_min_ms,
                            record_cuda=not opts.public_executor_only,
                            state_token=lambda layer,net=owner:(trainer.args.seed,trainer.args.fp16,
                                                              trainer.args.bf16,net.training)))
            if jt and not opts.nonfla:
                stack.enter_context(jt.flag_scope(auto_graph_replay=0))
            if jt and not opts.nonfla:
                if opts.reuse_critic:
                    from frozen_critic import critic_entry
                    if (value.model is not reference.model or actor.model is reference.model
                            or getattr(text.config, 'attention_dropout', None) != 0):
                        raise RuntimeError("Expected one deterministic shared critic backbone")
                    entry = critic_entry(reference.model, torch, lambda: len(losses), reuse)
                    stack.enter_context(_temporary([entry]))
                for net in (actor, reference):
                    if opts.static_rollout:
                        # This fixture never adds or removes layers. Preserve a
                        # fresh list for each caller and restore after training.
                        modules = tuple(net.modules())
                        snapshots.append((net, modules))
                        stack.enter_context(_temporary([(net, "modules", lambda ms=modules: list(ms))]))
                    decoder = net.model.text_model if hasattr(net.model, "text_model") else net.model.language_model
                    entries = [(layer, "forward", frozen_block(layer)) for layer in decoder.layers]
                    if opts.ordered_frozen:
                        entries.extend(ordered_entries(decoder, net.lm_head, torch, jt,
                                                       readout=not opts.batch_readout))
                    else:
                        choose = flat_expansions if opts.flat_expansions else frozen_norms
                        hits.append(stack.enter_context(choose(decoder, torch, jt)))
                    if opts.batch_readout:
                        entries.append(batch_entry(net.lm_head, torch, jt))
                    stack.enter_context(_temporary(entries))

                if opts.trajectory_delta:
                    from qwen_trajectory_delta import short_delta
                    coverage = stack.enter_context(short_delta(actor, reference))
            if opts.public_critic:
                from jittor_trl_cuda.critic import critic_cache
                # Both calls use the same deterministic frozen model, fixed FP32
                # and no sampling inside the backbone. Heads still run separately.
                if getattr(text.config,"attention_dropout",None) != 0 or actor.model is reference.model:
                    raise RuntimeError("Unexpected stochastic or shared policy backbone")
                reuse=stack.enter_context(critic_cache(reference.model,value.model,cache_free=opts.public_no_critic_cache, independent_rows=opts.public_critic_order, empty_text_options=opts.public_text_critic,
                    step=lambda:len(losses)//2,state_token=lambda:(opts.task,config.seed,config.fp16,config.bf16)))
            if jt and opts.nonfla:
                from jittor_trl_cuda.online_memory import ppo_independent_forwards
                cache_stats = stack.enter_context(ppo_independent_forwards(
                    trainer, no_policy_cache=opts.public_no_policy_cache, no_score_cache=opts.public_no_score_cache))
                if opts.public_no_score_cache:
                    coverage["score_cache"] = cache_stats
                if opts.public_no_policy_cache:
                    coverage["policy_cache"] = cache_stats
                coverage["auto_graph_replay"]=int(jt.flags.auto_graph_replay)
                assert coverage["auto_graph_replay"]==0
                if opts.isolate_response_slice:
                    from jittor_trl_cuda.ppo_rows import independent_response_slices
                    norms=None
                    if opts.public_walk:
                        from jittor_trl_cuda.training import stable_module_walks
                        coverage["module_walk"]=stack.enter_context(stable_module_walks(
                            (actor,reference,actor.model,reference.model), fixed_topology=True))
                    if opts.public_policy_value:
                        other=getattr(reference.model,"text_model",None)
                        if other is None: other=reference.model.language_model
                        norms=(text.norm,other.norm)
                    counts=stack.enter_context(independent_response_slices(
                        trainer,paired_norms=norms,deterministic=opts.public_policy_value))
                    if opts.public_policy_value:
                        coverage["policy_value"]=counts
            if opts.public_response_backward:
                from jittor_trl_cuda.ppo_rows import ppo_response_backward
                coverage["response_backward"] = stack.enter_context(
                    ppo_response_backward(trainer, frozen_output=True))
            if opts.public_stable_entropy:
                from jittor_trl_cuda.ppo_rows import stable_ppo_entropy
                coverage["stable_entropy"]=stack.enter_context(stable_ppo_entropy(trainer))
            if opts.public_functional_l2:
                coverage["functional_l2"]=l2calls
            trainer.train()
            if opts.public_stable_entropy:
                assert coverage["stable_entropy"]==dict(calls=30,fallback=0)
            if opts.isolate_response_slice:
                assert counts["slices"]==30
                coverage["independent_slices"]=counts["slices"]
        if jt and opts.nonfla:
            assert jt.flags.auto_graph_replay==replay
        for net, modules in snapshots:
            if tuple(map(id, modules)) != tuple(map(id, net.modules())):
                raise RuntimeError("Module graph changed during fixed PPO rollout")
        if coverage is not None and not opts.nonfla:
            assert coverage["used"] > 0
        sync(torch,jt)
        assert trainer.state.global_step==len(generated)==15 and len(losses)==30
        assert ticks==list(range(2,31,2)),ticks
        changed={k:sorted(key for key,x in v.items() if x!=state0[k][key]) for k,v in inventory().items()}
        assert changed['value']==['parameter.weight'] and not changed['reference'] and not changed['reward'],changed
        assert changed['policy']==['parameter.model.'+('text_model' if name=='smol' else 'language_model')+'.norm.weight'],changed
        (out/'placement.json').write_text(json.dumps(dict(changed=changed,checked=checked,seen=seen,workers=0,job=os.environ['SLURM_JOB_ID'])))
        timing=timer.result()
        np.save(out/'final.npy',np.concatenate([v.detach().cpu().numpy().ravel() for v in parameters.values()]))
        inputs=[x.cpu().numpy().tolist() for x in generated]
        assert len(inputs)==len(rows)==15
        for i,pair in enumerate(inputs):
            assert len(pair)==2
            for j,seq in enumerate(pair):
                assert seq[:254]==[0 if t==tokenizer.pad_token_id else t for t in padded[i]] and seq[254] in valid[4*j:4*j+4] and seq[255]==tokenizer.eos_token_id
        expected_calls=[(i,role,j) for i in range(observed)
                        for role,j in (("policy",0),("policy",1),("reference",0),("policy",2),("policy",3))]
        if [tuple(x) for x in batches]!=expected_calls:
            raise RuntimeError(f"Unexpected PPO output order: {batches}")
        inputs=dict(rows=[r['idx'] for r in rows],batches=batches,generated=[fingerprint({'ids':np.asarray(x,dtype=np.int64)}) for x in inputs])
        trace=[float(x.item()) for x in losses]
        assert np.isfinite(trace).all()
        after=jt.core.backend_fallback_count() if jt else None
        assert before==after and (jt is None or after==0)
        info=dict(microbatch=1,accumulation=2,update_ticks=ticks,nonfla=opts.nonfla,cuda_extension=opts.cuda_extension,status='trajectory_only' if opts.trajectory else 'screening_completed',backend=backend,task=task,model=name,iterations=10,warmup=5,
            checkpoint=str(checkpoint),scope='PRM800K PPO with label reward, constrained Yes/No then EOS, from prepared batch through on_step_end, final norm and value head, no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(np.mean(trace)),losses=trace,lr=.001,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=inputs,
            fallback_before=before,fallback_after=after,projection_hits=hits,delta=coverage,critic_reuse=reuse,static_rollout=opts.static_rollout,l4_accepted=False)
        if opts.nonfla:
            from check_nonfla import ppo_metrics
            info["ppo_metrics"] = ppo_metrics(trainer.state.log_history)
        if vector_check is not None:
            if vector_owner(opts.task) != vector_check:
                raise RuntimeError("Compatibility score changed during training")
            info["compatibility_vector_module"] = vector_check[1]
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
