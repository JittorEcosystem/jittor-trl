"""Multimodal-checkpoint text SFT, CPO, ORPO, DPO, MPO, KTO and BCO on 30 pinned UltraFeedback pairs.

Run each backend independently with the same local checkpoint and preferences.
Use --trajectory separately. Its per-step logging invalidates timing.
"""
from pathlib import Path
import argparse
import math
from contextlib import nullcontext


def _validate_replay(parser, opts):
    threshold = opts.public_replay_min_ms
    if threshold is None:
        return
    if not math.isfinite(threshold) or threshold <= 0:
        parser.error("Replay requires a finite positive timing threshold")
    if (opts.task != "sft" or opts.backend != "jittor" or not opts.nonfla
            or not opts.cuda_extension or opts.public_blocks or opts.public_training_groups):
        parser.error("Replay requires isolated CUDA SFT without block overrides or training groups")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--preferences', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=['native', 'jittor'], required=True)
    parser.add_argument('--task', choices=['cpo', 'orpo', 'dpo', 'mpo', 'kto', 'bco', 'sft'], required=True)
    parser.add_argument('--trajectory', action='store_true')
    parser.add_argument("--cuda-extension", action="store_true")
    parser.add_argument("--logit-scratch", type=Path,
                        help="Private job directory shared by native then Jittor; retain only comparison summaries")
    parser.add_argument("--ordered-frozen", action="store_true")
    parser.add_argument("--pair-batch", type=int, choices=(1,2),
                        help="CPO/ORPO pairs per forward pass. Keep two pairs per update.")
    parser.add_argument("--flat-expansions", action="store_true")
    parser.add_argument("--packed-bco", action="store_true")
    parser.add_argument("--trajectory-delta", action="store_true")
    parser.add_argument("--batch-readout", action="store_true")
    parser.add_argument("--packed-kto", action="store_true")
    parser.add_argument("--kl-eager", action="store_true",
                        help="Skip whole-model replay discovery only for KTO's no-grad KL call")
    parser.add_argument("--ordered-scale", action="store_true")
    parser.add_argument("--nonfla", action="store_true")
    parser.add_argument("--public-blocks", action="store_true")
    parser.add_argument("--public-norms", action="store_true")
    parser.add_argument("--public-nonexpanding", action="store_true")
    parser.add_argument("--public-expansions", action="store_true")
    parser.add_argument("--public-readout", action="store_true")
    parser.add_argument("--public-scaled", action="store_true")
    parser.add_argument("--public-power", action="store_true")
    parser.add_argument("--public-clear", action="store_true")
    from nonfla_guard import add_roster_options, validate_roster_options
    add_roster_options(parser)
    parser.add_argument("--public-gates",action="store_true")
    parser.add_argument("--public-metrics",action="store_true")
    parser.add_argument("--public-reference-mode", action="store_true")
    parser.add_argument("--public-pair-order", action="store_true")
    parser.add_argument("--public-paired", action="store_true")
    parser.add_argument("--public-kl-mode", action="store_true")
    parser.add_argument("--public-reference-features", type=int, default=0)
    parser.add_argument("--public-reference-groups", type=int, default=0)
    parser.add_argument("--public-training-groups", type=int, default=0)
    parser.add_argument("--public-train-scale", action="store_true")
    parser.add_argument("--public-replay-min-ms", type=float,
                        help="Replay eligible frozen SFT layers after two calls meet this time floor")
    opts = parser.parse_args()
    _validate_replay(parser, opts)
    from nonfla_guard import validate_scale_options
    validate_scale_options(parser, opts)
    if opts.public_training_groups and not (
            opts.task in ("sft", "cpo", "orpo") and opts.nonfla and opts.cuda_extension
            and opts.public_training_groups >= 2 and 5 % opts.public_training_groups == 0):
        parser.error("Frozen training groups must align with the warmup and measured intervals")
    if opts.public_reference_groups and not (
            2 <= opts.public_reference_groups <= opts.public_reference_features
            and opts.task in ("dpo","mpo","bco","kto") and not opts.public_reference_mode):
        parser.error("Group size must fit the reference feature capacity")
    if opts.public_reference_features and not (
            opts.public_reference_features > 0 and opts.cuda_extension and opts.nonfla
            and opts.task in ("dpo", "mpo", "bco", "kto")):
        parser.error("Reference features require isolated precomputed reference scores")
    validate_roster_options(parser, opts)
    if opts.public_gates and (not opts.cuda_extension or not opts.nonfla):
        parser.error("Gated product requires isolated CUDA execution")
    if opts.public_kl_mode and (not opts.public_reference_mode or opts.task!="kto" or opts.kl_eager):
        parser.error("KL mode requires KTO shared reference mode without replay overrides")
    if opts.public_reference_mode and (not opts.cuda_extension or not opts.nonfla or opts.task not in ("dpo","mpo","bco","kto") or opts.public_blocks):
        parser.error("Reference mode requires an isolated preference candidate without frozen block overrides")
    if opts.public_pair_order and not (opts.public_paired and opts.public_reference_mode):
        parser.error("Paired reduction requires paired and reference scopes")
    if opts.public_paired and not (opts.cuda_extension and opts.nonfla and opts.task=="dpo"):
        parser.error("Paired statistics require the non-FLA DPO candidate")
    if opts.public_metrics and not (opts.nonfla and opts.cuda_extension and opts.task in ("bco","kto")):
        parser.error("Public metrics require a non-FLA BCO/KTO candidate")
    if (opts.public_blocks or opts.public_norms or opts.public_nonexpanding or opts.public_expansions or opts.public_readout or opts.public_scaled or opts.public_power or opts.public_clear or opts.public_roster) and not (opts.cuda_extension and opts.nonfla):
        parser.error("Public model optimizations require the isolated CUDA candidate")
    if opts.nonfla and any((opts.ordered_scale, opts.batch_readout, opts.ordered_frozen,
                            opts.trajectory_delta, opts.flat_expansions, opts.packed_kto,
                            opts.packed_bco, opts.kl_eager)):
        parser.error("Non-FLA comparison disallows private benchmark options")
    if opts.ordered_scale and (opts.backend!="jittor" or opts.ordered_frozen):
        parser.error("--ordered-scale requires Jittor without --ordered-frozen")
    if opts.kl_eager and not opts.packed_kto:
        parser.error("--kl-eager requires --packed-kto")
    if opts.packed_kto and (opts.task != "kto" or opts.backend != "jittor"):
        parser.error("--packed-kto requires Jittor KTO")
    if opts.packed_bco and (opts.task != "bco" or opts.backend != "jittor"):
        parser.error("--packed-bco requires Jittor BCO")
    if opts.batch_readout and opts.backend != "jittor":
        parser.error("--batch-readout requires Jittor")
    if opts.pair_batch and opts.task not in ("cpo", "orpo"):
        parser.error("--pair-batch is for CPO and ORPO only")
    if opts.flat_expansions and (opts.ordered_frozen or opts.backend != "jittor"):
        parser.error("Select only one Jittor projection strategy")
    if opts.ordered_frozen and opts.backend != "jittor":
        parser.error("--ordered-frozen requires Jittor")
    if opts.cuda_extension and opts.backend != "jittor":
        parser.error("--cuda-extension requires Jittor")
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    out, task, backend = opts.output, opts.task, opts.backend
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
        if opts.cuda_extension:
            from jittor_trl_cuda import enable
            enable()
        elif opts.nonfla:
            from jittor_trl_cuda import enable_score_compatibility
            enable_score_compatibility(task="dpo" if opts.task=="mpo" else opts.task)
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
        unpaired = task in ("bco", "kto")
        reference_run = task in ("dpo", "mpo")
        accumulation = 2 if reference_run or opts.pair_batch == 1 else 1
        batch_size = 2 // accumulation
        sft = task == "sft"
        if sft:
            from trl import SFTConfig as Config, SFTTrainer as Trainer
        elif reference_run:
            from trl import DPOConfig as Config, DPOTrainer as Trainer
            from reference_pairs import pair_batch, precompute
        elif task == "kto":
            from trl.experimental.kto import KTOConfig as Config, KTOTrainer as Trainer
        elif task == "bco":
            from trl.experimental.bco import BCOConfig as Config, BCOTrainer as Trainer
        elif task=='cpo':
            from trl.experimental.cpo import CPOConfig as Config,CPOTrainer as Trainer
        else:
            from trl.experimental.orpo import ORPOConfig as Config,ORPOTrainer as Trainer
        payload=opts.preferences.read_bytes()
        assert hashlib.sha256(payload).hexdigest()=='5d78ac70cc0d4147cee25596e3d8bb08ee82663a67d7a5f942fa502103de30f4'
        rows=[dict(prompt=r['pair']['chosen'][0]['content'],chosen=' '+r['pair']['chosen'][1]['content'],rejected=' '+r['pair']['rejected'][1]['content']) for r in json.loads(payload)['rows']]
        assert len(rows)==30 and all(r['chosen']!=r['rejected'] for r in rows)
        if unpaired:
            from unpaired_benchmark import labeled, pad_completions
            rows = labeled(rows)
        if sft:
            from supervised_pairs import supervised
            rows = supervised(rows, tokenizer, 256)
        dataset=Dataset.from_list(rows)
        model, loading = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), config=config, dtype=torch.float32, local_files_only=True,
            trust_remote_code=False, attn_implementation='eager', output_loading_info=True)
        assert not any(loading.get(k) for k in ('mismatched_keys', 'error_msgs', 'unexpected_keys', 'missing_keys')), loading
        model = model.to('cuda')
        model.requires_grad_(False)
        if name == "gemma":
            from real_model_vision_trajectory import initialize_positions_on_cuda
            initialize_positions_on_cuda(torch, model)
        text = model.model.text_model if name == "smol" else model.model.language_model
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
            if key == "logits" and opts.logit_scratch is not None:
                from logit_comparison import record_logits
                record_logits(a, opts.logit_scratch, out, step, backend)
                return
            np.save(out/f'{step}_{key}.npy',a)
        def observe(label):
            def hook(owner,inputs,output):
                if trainer.state.global_step<observed:
                    save(len(history)-1,label,output.logits)
            return hook
        handles=[]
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
        extra = dict(precompute_ref_log_probs=True) if unpaired else {}
        options = {}
        if sft:
            extra = dict(remove_unused_columns=False, dataset_kwargs={"skip_prepare_dataset": True})
            def supervised_batch(items):
                return {k: torch.tensor([x[k] for x in items], dtype=torch.long)
                        for k in ("input_ids", "attention_mask", "labels")}
            options = dict(data_collator=supervised_batch)
        else:
            extra["disable_dropout"] = True
        if reference_run:
            import copy
            extra = dict(remove_unused_columns=False, disable_dropout=True,
                         loss_type=["sigmoid", "bco_pair", "sft"] if task == "mpo" else ["sigmoid"],
                         loss_weights=[.8, .2, 1.] if task == "mpo" else None)
            def pairs(rows):
                return pair_batch(rows, tokenizer.pad_token_id, 256, torch)
            options = dict(ref_model=copy.copy(model).eval(), data_collator=pairs)
        args=Config(output_dir=str(out/'trainer'),max_steps=15,per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=accumulation,bf16=False,fp16=False,gradient_checkpointing=False,
            max_grad_norm=0.,learning_rate=.001,save_strategy='no',report_to='none',seed=17,
            data_seed=17,disable_tqdm=True,dataloader_num_workers=0,
            logging_strategy='no',max_length=256,lr_scheduler_type='constant',**extra)
        trainer=Trainer(model=model,args=args,train_dataset=dataset,processing_class=tokenizer,
                        callbacks=[timer],optimizers=(optimizer,None),**options)
        collate=trainer.data_collator
        def ordered(examples):
            if reference_run or sft:
                return collate(examples)
            assert len(examples)==batch_size
            batch=collate(examples)
            if unpaired:
                return pad_completions(batch, 256, tokenizer.pad_token_id, torch)
            for k,v in list(batch.items()):
                if not k.startswith(('chosen_', 'rejected_')):continue
                if not isinstance(v,torch.Tensor):continue
                assert v.ndim==2 and v.shape[1]<=256
                val=-100 if k.endswith('labels') else 0 if k.endswith('mask') else tokenizer.pad_token_id
                if k.endswith('labels'):assert (v!=-100).any(dim=1).all().item()
                if v.shape[1]<256:
                    batch[k]=torch.cat([v,torch.full((batch_size,256-v.shape[1]),val,dtype=v.dtype)],dim=1)
            return batch
        from torch.utils.data import DataLoader
        def fixed_loader():
            return trainer.accelerator.prepare(DataLoader(trainer.train_dataset,batch_size=batch_size,shuffle=False,collate_fn=ordered,num_workers=0))
        if not unpaired:
            trainer.get_train_dataloader=fixed_loader
        trainer.data_collator=ordered
        history=[]
        calls = (15 + observed) * (2 if task == "kto" else 1) if unpaired else observed*accumulation
        def capture(module,args,kw):
            if len(history)<calls:
                if args:
                    kw=dict(kw,input_ids=args[0])
                history.append(fingerprint({k:physical(v) for k,v in kw.items()
                    if k in ('input_ids','attention_mask','labels')}))
        stats=[]
        pairs_log=[]
        import functools
        orig_loss=trainer.compute_loss
        @functools.wraps(orig_loss)
        def recorded(*a,**kw):
            output=orig_loss(*a,**kw)
            if task=="dpo":
                pairs_log.append([float(trainer._metrics['train'][key][-1]) for key in (
                    'entropy','num_tokens','logits/chosen','logits/rejected','mean_token_accuracy',
                    'rewards/chosen','rewards/rejected','rewards/accuracies','rewards/margins',
                    'logps/chosen','logps/rejected')])
            if reference_run or sft:
                stats.append([float(trainer._metrics['train'][k][-1])
                              for k in ('entropy', 'mean_token_accuracy')])
            if trainer.state.global_step<observed:
                save(trainer.state.global_step if unpaired else len(history)-1,'loss',output[0] if isinstance(output,tuple) else output)
            return output
        trainer.compute_loss=recorded
        if unpaired:
            measurements = []
            if opts.public_metrics:
                from jittor_trl_cuda.metrics import packed_metrics
                get_metrics=packed_metrics(trainer)
            elif opts.packed_kto:
                from kto_metrics import checked_entry
                get_metrics = checked_entry(trainer, torch, jt)[2]
            elif opts.packed_bco:
                from bco_metrics import checked_entry
                get_metrics = checked_entry(trainer, torch, jt)[2]
            else:
                get_metrics = trainer.get_batch_loss_metrics

            @functools.wraps(get_metrics)
            def track_metrics(*a, **kw):
                loss, metrics = get_metrics(*a, **kw)
                measurements.append({k: float(v) for k, v in metrics.items()})
                return loss, metrics

            trainer.get_batch_loss_metrics = track_metrics
        if opts.nonfla:
            from nonfla_guard import original_delta
        elif opts.trajectory_delta:
            if not jt or name != "qwen":
                raise ValueError("Expected Jittor and a supported DeltaNet operator")
            from qwen_trajectory_delta import short_delta
        else:
            from qwen_short_delta import short_delta
        from fixed_training import fixed_training
        from smol_frozen import _frozen
        from fixed_training import _temporary
        from frozen_norms import frozen_norms
        assert not any(p.requires_grad for m in text.layers for p in m.parameters())
        def block_forward(block):
            frozen = _frozen(block, torch)
            if not opts.kl_eager:
                return frozen

            @functools.wraps(frozen)
            def run(*args, **kwargs):
                with jt.flag_scope(auto_graph_replay=block_replay):
                    return frozen(*args, **kwargs)
            return run

        block_replay = jt.flags.auto_graph_replay if jt else None
        entries = [] if opts.nonfla else [(m, 'forward', block_forward(m)) for m in text.layers]
        if opts.kl_eager:
            kl = trainer._compute_kl_logps

            @functools.wraps(kl)
            def compute_kl(*args, **kwargs):
                with jt.flag_scope(auto_graph_replay=0):
                    return kl(*args, **kwargs)
            entries.append((trainer, "_compute_kl_logps", compute_kl))
        if opts.ordered_scale:
            from scaled_norm import scale_entry
            entries.append(scale_entry(text.norm, torch, jt))
        if opts.batch_readout:
            from ordered_frozen import batch_entry
            entries.append(batch_entry(model.lm_head, torch, jt))
        if opts.ordered_frozen:
            from ordered_frozen import ordered_entries
            entries.extend(ordered_entries(text, model.lm_head, torch, jt, readout=not opts.batch_readout))
        if opts.cuda_extension and sft:
            assert getattr(Trainer.compute_loss, "_jittor_trl_cuda", False)
        elif opts.cuda_extension and reference_run:
            from trl.trainer import dpo_trainer
            for func in (dpo_trainer.selective_log_softmax, dpo_trainer.entropy_from_logits):
                assert getattr(func, "_jittor_trl_cuda", False)
        elif opts.cuda_extension:
            assert getattr(Trainer.get_batch_logps, "_jittor_trl_cuda", False)
        projection_scope = nullcontext()
        if opts.flat_expansions:
            from flat_expansions import flat_expansions
            projection_scope = flat_expansions(text, torch, jt)
        elif jt and not opts.nonfla and not opts.ordered_frozen:
            projection_scope = frozen_norms(text, torch, jt)
        paired_scope = nullcontext()
        if opts.public_paired:
            from jittor_trl_cuda.paired import paired_statistics
            paired_scope = paired_statistics(trainer, ordered=opts.public_pair_order)
        collecting = False
        feature_scope = nullcontext()
        groups = None
        if opts.public_reference_groups:
            from jittor_trl_cuda.prefix import ReferenceGroups
            groups = ReferenceGroups(opts.public_reference_groups, independent=True)
        if opts.public_training_groups:
            from jittor_trl_cuda.prefix import training_features
            feature_scope = training_features(
                trainer, model.model, text.norm, size=opts.public_training_groups,
                layout="text" if task == "sft" else task,
                state_token=lambda core:(args.seed,args.fp16,args.bf16,torch.is_autocast_enabled()),
                deterministic_order=True, independent=True)
        if opts.public_reference_features:
            from jittor_trl_cuda.prefix import reference_features
            if unpaired:
                assert trainer.ref_model is None and trainer.model is model and trainer.precompute_ref_log_probs
            else:
                assert trainer.ref_model.model is model.model
            feature_scope = reference_features(
                model.model, text.norm, recording=lambda: collecting,
                state_token=lambda core: (args.seed, args.bf16, args.fp16, torch.is_autocast_enabled()),
                deterministic=True, auxiliary_scores=(task == "kto" and not opts.public_kl_mode), capacity=opts.public_reference_features, groups=groups)
        replay_scope = nullcontext()
        if opts.public_replay_min_ms is not None:
            from jittor_trl_cuda.training import frozen_replay
            replay_scope = frozen_replay(
                text.layers, deterministic=True, min_ms=opts.public_replay_min_ms,
                state_token=lambda layer: (args.seed, args.fp16, args.bf16, model.training))
        vector_check = None
        if jt and opts.nonfla and not opts.cuda_extension and opts.task in ("cpo", "orpo", "kto", "bco"):
            from check_nonfla import vector_owner
            vector_check = vector_owner(opts.task)
        with (paired_scope as packed, preference_scores(trainer, torch, jt, task=task) if jt and not opts.nonfla and not opts.cuda_extension and not reference_run and not unpaired and not sft else nullcontext(),
              _temporary(entries) if jt and not opts.nonfla else nullcontext(),
              projection_scope as hits,
              fixed_training(trainer, model, optimizer, selected) if jt and not opts.nonfla else nullcontext(),
              original_delta(model, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, train_scale=opts.public_train_scale, clear=opts.public_clear, gates=opts.public_gates, fixed_children=opts.public_fixed_children, stable_mode=opts.public_mode, static_roster=opts.public_static_roster, roster=trainer if opts.public_roster else None) if opts.nonfla else short_delta(model) if jt and name == "qwen" else nullcontext() as coverage, feature_scope as features,
              replay_scope as replay):
            reference_seconds = None
            if reference_run:
                context = nullcontext()
                if opts.public_reference_mode:
                    from jittor_trl_cuda.paired import reference_mode
                    context = reference_mode(trainer, grad_independent=True, ordered=opts.public_pair_order)
                sync(torch,jt)
                torch.cuda.reset_peak_memory_stats()
                collecting = True
                with context as refs_mode:
                    masks, reference_seconds = precompute(trainer, collate, fingerprint, out, jt, groups=groups)
                sync(torch,jt)
                collecting = False
                if opts.public_reference_features:
                    coverage["reference_features"] = features
                if groups is not None:
                    coverage["reference_groups"] = groups.stats
                reference_peak = int(torch.cuda.max_memory_allocated())
                if opts.public_reference_mode:
                    assert refs_mode == dict(calls=30, fallback=0), refs_mode
                    coverage["reference_mode"] = refs_mode
                (out/"reference_stage.json").write_text(json.dumps(dict(
                    seconds=reference_seconds, peak_bytes=reference_peak, mode=refs_mode)))
            observer = observe('logits')
            handles.extend([model.register_forward_hook(observer),
                            model.register_forward_pre_hook(capture,with_kwargs=True)])
            if unpaired:
                import time
                context = nullcontext()
                if opts.public_reference_mode:
                    from jittor_trl_cuda.paired import unpaired_reference_mode
                    context = unpaired_reference_mode(trainer, grad_independent=True, observers=(capture, observer))
                if groups is not None:
                    from jittor_trl_cuda.paired import grouped_reference_loader
                    context = grouped_reference_loader(trainer, groups, deterministic_order=True)
                sync(torch,jt)
                torch.cuda.reset_peak_memory_stats()
                start = time.monotonic()
                collecting = True
                with context as refs_mode:
                    trainer.get_train_dataloader()
                collecting = False
                if opts.public_reference_features:
                    coverage["reference_features"] = features
                sync(torch,jt)
                reference_seconds = time.monotonic() - start
                if groups is not None:
                    coverage["reference_groups"] = groups.stats
                (out/"reference_stage.json").write_text(json.dumps(dict(
                    seconds=reference_seconds, peak_bytes=int(torch.cuda.max_memory_allocated()), mode=None)))
                if opts.public_reference_mode:
                    assert refs_mode == dict(calls=15*(2 if task=="kto" else 1), fallback=0), refs_mode
                    coverage["unpaired_reference_mode"] = refs_mode
                keys = ["reference_logps"]
                if task == "kto":
                    keys.append("reference_KL_logps")
                refs = np.asarray([[r[k] for k in keys] for r in trainer.train_dataset], dtype=np.float32)
                assert refs.shape == (30, len(keys)) and np.isfinite(refs).all()
                np.save(out/"refs.npy", refs)
            if opts.public_kl_mode:
                from jittor_trl_cuda.paired import kto_kl_mode
                with kto_kl_mode(trainer, grad_independent=True, observers=(capture, observer)) as kl_mode:
                    result=trainer.train()
                assert kl_mode == dict(calls=15, fallback=0), kl_mode
                coverage["kto_kl_mode"]=kl_mode
            else:
                result=trainer.train()
            if replay is not None:
                coverage["layer_replay"] = replay
            if opts.public_training_groups:
                coverage["training_groups"] = features
            if task=="dpo":
                assert np.shape(pairs_log)==(30,11) and np.isfinite(pairs_log).all()
                np.save(out/"pair_metrics.npy", np.asarray(pairs_log))
            if opts.public_paired:
                coverage["paired"]=packed
                assert packed==dict(calls=30,fallback=0),packed
            if unpaired:
                assert len(measurements) == 15
                (out / "unpaired.json").write_text(json.dumps(measurements, allow_nan=False))
                if task == "kto":
                    np.save(out / "kl.npy", np.asarray([r["kl"] for r in measurements]))
            if reference_run or sft:
                assert len(stats) == (15 if sft else 30) and np.isfinite(stats).all()
                np.save(out/'metrics.npy', np.asarray(stats))
        if jt and name == "qwen":
            print("COVERAGE",coverage,flush=True)
            assert coverage['original' if opts.nonfla else 'used']>0
        assert len(history)==calls and all('input_ids' in h for h in history)
        final=selected.detach().cpu().numpy().copy()
        assert np.isfinite(final).all() and np.any(initial!=final)
        np.save(out/'final.npy',final)
        np.save(out/'initial.npy',initial)
        expected=dict(rows=[r['prompt_id'] for r in json.loads(payload)['rows']],warmup_batches=history)
        if reference_run:
            expected["masks"] = masks
        sync(torch,jt)
        after=jt.core.backend_fallback_count() if jt else None
        assert before == after and (jt is None or after == 0)
        changed=[k for k,v in fingerprints(model).items() if state0[k]!=v]
        owner = "text_model" if name == "smol" else "language_model"
        assert changed == [f"parameter.model.{owner}.norm.weight"], changed
        assert trainer.state.global_step==15
        (out/'placement.json').write_text(json.dumps(dict(checked=checked,changed=changed,job=os.environ['SLURM_JOB_ID'],workers=0)))
        timing=timer.result()
        info=dict(nonfla=opts.nonfla,status='trajectory_only' if opts.trajectory else 'screening_completed',backend=backend,task=task,model=name,iterations=10,warmup=5,
            checkpoint=str(checkpoint),reference_seconds=reference_seconds,pair_batch=batch_size,scope='UltraFeedback 30 chosen responses 2x256 with prompt masked, final text norm, no LoRA' if sft else 'UltraFeedback 30 unpaired labeled completions 2x256 with precomputed reference, final text norm, no LoRA' if unpaired else 'UltraFeedback 30 pairs 2x256 accumulation 2 precomputed reference, final text norm, no LoRA' if reference_run else 'UltraFeedback train_prefs 30 pairs, two 2x256 microbatches per update, sequential, SGD momentum 0.9, final text norm, no LoRA' if accumulation == 2 else 'UltraFeedback train_prefs 30 pairs, 4x256, sequential, SGD momentum 0.9, final text norm, no LoRA',dtype='float32',
            hardware=torch.cuda.get_device_name(0),training_loss=float(result.training_loss),lr=.001,
            median_step_seconds=timing['median_step_seconds'],step_seconds=timing['step_seconds'],
            peak_allocated_bytes=timing['measured_memory']['peak_allocated_bytes'],inputs=expected,
            fallback_before=before,fallback_after=after,delta=coverage,batch_readout=opts.batch_readout,trajectory_delta=opts.trajectory_delta,packed_kto=opts.packed_kto,kl_eager=opts.kl_eager,ordered_scale=opts.ordered_scale,packed_bco=opts.packed_bco,flat_expansions=opts.flat_expansions,ordered_frozen=opts.ordered_frozen,projection_hits=hits,cuda_extension=opts.cuda_extension,l4_accepted=False)
        if vector_check is not None:
            if vector_owner(opts.task) != vector_check:
                raise RuntimeError("Compatibility score changed during training")
            info["compatibility_vector_module"] = vector_check[1]
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
