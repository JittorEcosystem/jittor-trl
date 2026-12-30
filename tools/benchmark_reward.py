"""Frozen Gemma 4 E2B, Qwen3.5-2B and SmolVLM2-2.2B FP32 Reward and PRM training screens.

Use identical local checkpoints, independent native/candidate processes, and
separate --trajectory runs. Timing includes the trainer step after collation.
No optimizer state beyond the stateless SGD learning rate is used.
"""
import argparse
import json
import time
import statistics
from pathlib import Path
from contextlib import nullcontext


def prm_samples(path, tokenizer, trainer, vocab):
    import hashlib
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != "cfaac2b017344e6af05e56b9d676abd88557768413934b1bb8531352551e4876":
        raise ValueError("Unexpected PRM800K fixture")
    meta = json.loads(raw)
    samples, hashes = [], []
    for entry in meta["rows"]:
        sample = trainer.tokenize_row(entry["row"], tokenizer, "\n", None, None, False, False)
        ids = sample["input_ids"]
        assert 32 <= len(ids) <= 256 and min(ids) >= 0 and max(ids) < vocab
        assert [v for v in sample["labels"] if v != -100] == entry["row"]["labels"]
        hashes.append(hashlib.sha256(json.dumps(sample, sort_keys=True).encode()).hexdigest())
        samples.append(sample)
    assert len(samples) == 30 == len(set(hashes))
    return samples, dict(dataset=meta["dataset"], split=meta["split"], sha256=digest, tokens=hashes)


def check_prm_batch(ids, mask, labels, samples):
    if ids.shape != labels.shape or ids.shape != mask.shape or len(samples) != len(ids):
        raise ValueError("Mismatched PRM batch")
    if (labels[mask == 0] != -100).any():
        raise ValueError("Padding contributes to the PRM loss")
    for i, sample in enumerate(samples):
        for values, key in ((ids, "input_ids"), (labels, "labels")):
            if values[i][mask[i].astype(bool)].tolist() != sample[key]:
                raise ValueError("PRM token or step label differs from the fixture")


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--backend', choices=['native', 'jittor'], required=True)
    fixtures = p.add_mutually_exclusive_group(required=True)
    fixtures.add_argument("--preferences", type=Path, help="30 UltraFeedback pairs")
    fixtures.add_argument("--solutions", type=Path, help="30 PRM800K training solutions")
    p.add_argument('--trajectory', action='store_true')
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument("--plain-projections", action="store_true",
                   help="Keep the original projections and normalization for a control run")
    p.add_argument("--flat-expansions", action="store_true")
    p.add_argument("--trajectory-delta", action="store_true")
    p.add_argument("--nonfla", action="store_true")
    p.add_argument("--cuda-extension", action="store_true")
    p.add_argument("--public-blocks", action="store_true")
    p.add_argument("--public-norms", action="store_true")
    p.add_argument("--public-expansions", action="store_true")
    p.add_argument("--public-nonexpanding", action="store_true")
    p.add_argument("--public-readout", action="store_true")
    p.add_argument("--public-scaled", action="store_true")
    p.add_argument("--public-power", action="store_true")
    p.add_argument("--public-clear", action="store_true")
    from nonfla_guard import add_roster_options, validate_roster_options
    add_roster_options(p)
    p.add_argument("--public-training-groups", type=int, default=0)
    p.add_argument("--public-replay-min-ms",type=float,default=0.)
    a = p.parse_args()
    if a.public_replay_min_ms and not (a.nonfla and a.cuda_extension and not a.public_training_groups and not a.public_blocks):
        p.error("Frozen replay requires exclusive ownership of isolated layers")
    if a.public_training_groups and not (a.cuda_extension and a.nonfla and
            a.public_training_groups >= 2):
        p.error("Frozen training groups must align with the warmup and measured intervals")
    validate_roster_options(p, a)
    if (a.public_blocks or a.public_norms or a.public_nonexpanding or a.public_expansions or a.public_readout or a.public_scaled or a.public_power or a.public_clear or a.public_roster) and not (a.cuda_extension and a.nonfla):
        p.error("Public model optimizations require the isolated CUDA candidate")
    if a.nonfla and (a.trajectory_delta or a.flat_expansions):
        p.error("Private options disabled for isolated comparison")
    if a.flat_expansions and (a.backend != "jittor" or a.plain_projections):
        p.error("Select only one Jittor projection strategy")
    if a.plain_projections and a.backend != "jittor":
        p.error("Choose one Jittor projection strategy")
    a.output.mkdir(parents=True, exist_ok=False)
    prm = a.solutions is not None
    a.task = "prm" if prm else "reward"
    a.repo = Path(__file__).resolve().parents[1]
    a.warmup, a.iterations = 5, 10
    observed = 15 if a.trajectory else 3
    if a.cuda_extension and a.backend != "jittor":
        raise ValueError("CUDA adapter requires Jittor")
    if not __debug__:
        raise RuntimeError("Validation requires assertions")
    import torch
    import numpy as np
    import sys
    import importlib.metadata
    sys.path.insert(0, str(a.repo / 'tools'))
    from real_model_classification import verify_transformers
    from _runtime import payload_hashes
    import trl
    assert importlib.metadata.version('trl') == '0.29.1'
    assert importlib.metadata.version('transformers') == '5.9.0'
    lock = json.loads((a.repo/'upstream/lock.json').read_text())
    assert payload_hashes(Path(trl.__file__).parent) == {k:v for k,v in lock['files'].items() if k.startswith('trl/')}
    verify_transformers()
    jt = None
    if a.backend == 'jittor':
        import jittor as jt
        import jittor_trl
        from jittor.compat.module_patcher import install_module_patches
        jittor_trl.arm()
        if a.cuda_extension:
            from jittor_trl_cuda import enable
            enable()
        assert install_module_patches(expected_entry_points=('jittor_trl', 'jittor_transformers')).ok
        assert issubclass(torch.Tensor, jt.Var)
    from transformers import AutoConfig, AutoTokenizer, TrainerCallback
    from datasets import Dataset
    torch.manual_seed(17)
    torch.cuda.manual_seed_all(17)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert torch.cuda.device_count() == 1
    def sync():
        if jt is not None:
            jt.sync_all()
        torch.cuda.synchronize()
    context = jt.runtime.scope(use_cuda=1, backend_fallback='error') if jt else nullcontext()
    with context:
        fallback = jt.core.backend_fallback_count() if jt else None
        tokenizer = AutoTokenizer.from_pretrained(a.checkpoint, local_files_only=True)
        config = AutoConfig.from_pretrained(a.checkpoint, local_files_only=True)
        assert config.model_type in ('qwen3_5','smolvlm','gemma4')
        gemma = config.model_type == 'gemma4'
        smol = config.model_type == 'smolvlm'
        config.num_labels = 2 if prm else 1
        config.pad_token_id = tokenizer.pad_token_id
        config.get_text_config().pad_token_id = tokenizer.pad_token_id
        config.classifier_dropout = 0.
        config.use_cache = False
        if prm:
            config.get_text_config().use_cache = False
        if smol or gemma:
            from transformers.modeling_layers import GenericForSequenceClassification, GenericForTokenClassification
            if smol:
                from transformers.models.smolvlm.modeling_smolvlm import SmolVLMPreTrainedModel as Base
            else:
                from transformers.models.gemma4.modeling_gemma4 import Gemma4PreTrainedModel as Base
            mixin = GenericForTokenClassification if prm else GenericForSequenceClassification
            suffix = "ForTokenClassification" if prm else "ForSequenceClassification"
            factory = type(("SmolVLM" if smol else "Gemma4") + suffix,
                           (mixin, Base), {"__module__": __name__})
        else:
            from transformers import AutoModelForSequenceClassification, AutoModelForTokenClassification
            factory = AutoModelForTokenClassification if prm else AutoModelForSequenceClassification
        model, loading = factory.from_pretrained(a.checkpoint, config=config, dtype=torch.float32,
            local_files_only=True, attn_implementation='eager', output_loading_info=True)
        expected_loss = 'ForSequenceClassification' if a.task == 'reward' else 'ForTokenClassification'
        assert model.loss_type == expected_loss, (type(model).__name__, model.loss_type)
        assert not any(loading.get(k) for k in ('mismatched_keys', 'error_msgs')), loading
        assert set(loading['unexpected_keys']) <= {'lm_head.weight'}, loading
        head = dict(model.score.named_parameters())
        assert set(loading['missing_keys']) == {'score.' + k for k in head}, loading
        model.to('cuda').requires_grad_(False)
        if gemma:
            from real_model_vision_trajectory import initialize_positions_on_cuda
            initialize_positions_on_cuda(torch, model)
        sync()
        rng = np.random.default_rng(17)
        with torch.no_grad():
            for name, param in sorted(head.items()):
                param.copy_(torch.tensor(rng.normal(0., .015, tuple(param.shape)).astype(np.float32), device='cuda'))
        for param in head.values():
            param.requires_grad_(True)
        config_options = {}
        trainer_options = {}
        if prm:
            from trl.experimental.prm import PRMConfig as Config, PRMTrainer as Trainer
            from transformers import DataCollatorForTokenClassification
            samples, row = prm_samples(a.solutions, tokenizer, Trainer, config.get_text_config().vocab_size)
            trainer_options["data_collator"] = DataCollatorForTokenClassification(
                tokenizer, padding="max_length", max_length=256)
        else:
            config_options["pad_to_multiple_of"] = 256
            from trl import RewardConfig as Config, RewardTrainer as Trainer
            import hashlib
            raw=a.preferences.read_bytes()
            digest=hashlib.sha256(raw).hexdigest()
            assert digest=='5d78ac70cc0d4147cee25596e3d8bb08ee82663a67d7a5f942fa502103de30f4'
            meta=json.loads(raw)
            samples=[]
            id_hashes=[]
            for entry in meta['rows']:
                item={}
                for key,msg in entry['pair'].items():
                    texts=[m['content'].strip() for m in msg]
                    if smol:
                        msg=[dict(role=m['role'],content=[dict(type='text', text=m['content'])]) for m in msg]
                    rendered=tokenizer.apply_chat_template(msg,tokenize=False)
                    assert all(t and t in rendered for t in texts)
                    ids=tokenizer.apply_chat_template(msg,tools=None,return_dict=True)['input_ids']
                    assert 32<=len(ids)<=256 and max(ids)<config.get_text_config().vocab_size
                    item[key+'_ids']=ids
                assert item['chosen_ids']!=item['rejected_ids']
                id_hashes.append(hashlib.sha256(json.dumps(item,sort_keys=True).encode()).hexdigest())
                samples.append(item)
            assert len(samples)==30==len(set(id_hashes))
            row=dict(dataset=meta['dataset'],split=meta['split'],sha256=digest,tokens=id_hashes)
        import functools, hashlib
        backbone=getattr(model,model.base_model_prefix)
        assert not any(p.requires_grad for p in backbone.parameters())
        original_forward=backbone.forward
        @functools.wraps(original_forward)
        def frozen(*args,**kwargs):
            if any(isinstance(x,torch.Tensor) and x.requires_grad for x in (*args,*kwargs.values())):
                return original_forward(*args,**kwargs)
            with torch.no_grad():
                return original_forward(*args,**kwargs)
        if not a.public_training_groups:
            backbone.forward=frozen
        import os
        from real_model_classification import model_fingerprints as fingerprints
        state0=fingerprints(model)
        (a.output/'state.json').write_text(json.dumps(state0,sort_keys=True))
        checked=[]
        history=[]
        def physical(t):
            assert t.device.type=='cuda'
            if jt:
                t.sync()
                assert t.location()=='device' and jt.core.dispatch_context([t])[0]=='cuda'
            checked.append(list(t.shape))
            v=t.detach().cpu().numpy().copy()
            assert np.isfinite(v).all()
            return v
        def save(k,v):
            f=a.output/(k+'.npy')
            assert not f.exists(),k
            np.save(f,v)
        def flat(grad=False):
            return np.concatenate([physical(p.grad if grad else p).ravel() for _,p in sorted(head.items())])
        save('initial',flat())
        def observe(m,args,output):
            if trainer.state.global_step<observed:
                save(f'{trainer.state.global_step}_logits',physical(output.logits))
        times = []
        class Timer(TrainerCallback):
            def on_pre_optimizer_step(self,args,state,control,**kwargs):
                i=state.global_step
                if i<observed:
                    assert all(p.grad is None for p in backbone.parameters())
                    save(f'{i}_lr',np.float64(optimizer.param_groups[0]['lr']))
                    save(f'{i}_pre',flat())
                    grad=flat(True)
                    assert np.any(grad)
                    save(f'{i}_gradient',grad)
                    if i==0:save('first_grad',grad)
            def on_optimizer_step(self,args,state,control,**kwargs):
                if state.global_step<observed:
                    save(f'{state.global_step}_updated',flat())
                    if state.global_step==observed-1:handle.remove()
            def on_step_begin(self, args, state, control, **kwargs):
                sync()
                if state.global_step == a.warmup:
                    torch.cuda.reset_peak_memory_stats()
                self.started = time.perf_counter()
            def on_step_end(self, args, state, control, **kwargs):
                sync()
                elapsed = time.perf_counter() - self.started
                if state.global_step > a.warmup:
                    times.append(elapsed)
        args = Config(output_dir=str(a.output/'trainer'), max_steps=a.warmup+a.iterations,
            max_length=256, **config_options, per_device_train_batch_size=2, gradient_accumulation_steps=1,
            bf16=False, fp16=False, gradient_checkpointing=False, max_grad_norm=0.,
            learning_rate=.00002, lr_scheduler_type='constant', save_strategy='no', report_to='none',
            logging_strategy='no', seed=17, disable_tqdm=True, disable_dropout=True, dataloader_num_workers=0)
        trainer = Trainer(model=model, args=args, train_dataset=Dataset.from_list(samples),
            processing_class=tokenizer, callbacks=[Timer()], **trainer_options,
            optimizers=(torch.optim.SGD(list(head.values()), lr=.00002), None))
        assert len(trainer.train_dataset)==30
        trainer._get_train_sampler=lambda *a,**kw:torch.utils.data.SequentialSampler(trainer.train_dataset)
        handle=model.register_forward_hook(observe)
        optimizer=trainer.optimizer
        original_loss=trainer.compute_loss
        @functools.wraps(original_loss)
        def record(m,inputs,*args,**kwargs):
            i=trainer.state.global_step
            if i<observed:
                batch={}
                for k,v in inputs.items():
                    if isinstance(v,torch.Tensor):
                        arr=physical(v)
                        batch[k]=[list(arr.shape),str(arr.dtype),hashlib.sha256(arr.tobytes()).hexdigest()]
                assert 'input_ids' in batch
                assert batch['input_ids'][0] == [2 if prm else 4, 256]
                assert 'attention_mask' in batch
                mask=physical(inputs['attention_mask'])
                ids=physical(inputs['input_ids'])
                assert np.isin(mask,[0,1]).all()
                if prm:
                    check_prm_batch(ids, mask, physical(inputs["labels"]), samples[2*i:2*i+2])
                else:
                    for j in range(2):
                        for r,key in [(j,'chosen_ids'),(j+2,'rejected_ids')]:
                            assert ids[r][mask[r].astype(bool)].tolist()==samples[2*i+j][key],(i,j,key)
                history.append(batch)
            output=original_loss(m,inputs,*args,**kwargs)
            if i<observed:save(f'{i}_loss',physical(output[0] if isinstance(output,tuple) else output).reshape(()))
            return output
        trainer.compute_loss=record
        if a.nonfla:
            from nonfla_guard import original_delta
        elif a.trajectory_delta:
            if not jt or config.model_type != "qwen3_5":
                raise ValueError("Expected Jittor and a supported DeltaNet operator")
            from qwen_trajectory_delta import short_delta
        else:
            from qwen_short_delta import short_delta
        from fixed_training import fixed_training
        body = nullcontext()
        if a.flat_expansions:
            from flat_expansions import flat_expansions
            body = flat_expansions(backbone.language_model if hasattr(backbone, "language_model")
                                   else backbone.text_model, torch, jt)
        elif jt and not a.nonfla and not a.plain_projections:
            from frozen_norms import frozen_norms
            body = frozen_norms(backbone, torch, jt)
        replay_scope = nullcontext()
        if a.public_replay_min_ms:
            from jittor_trl_cuda.training import frozen_replay
            text = getattr(backbone, "language_model", backbone)
            replay_scope = frozen_replay(
                text.layers, deterministic=True, min_ms=a.public_replay_min_ms,
                state_token=lambda layer:(args.seed,args.fp16,args.bf16,model.training))
        group_scope = nullcontext()
        if a.public_training_groups:
            from jittor_trl_cuda.prefix import training_features
            text = getattr(backbone, "language_model", backbone)
            group_scope = training_features(
                trainer, backbone, text.norm, size=a.public_training_groups,
                state_token=lambda core:(args.seed,args.fp16,args.bf16,torch.is_autocast_enabled()),
                deterministic_order=True, independent=True, frozen_body=True, boundaries=(a.warmup,))
        assert set(head) == ({"weight", "bias"} if prm else {"weight"})
        with (
            fixed_training(trainer, model, trainer.optimizer, tuple(head.values())) if jt and not a.nonfla else nullcontext(),
            body if jt else nullcontext() as projection_hits,
            original_delta(model, blocks=a.public_blocks, norms=a.public_norms, expansions=a.public_expansions, nonexpanding=a.public_nonexpanding, readout=a.public_readout, scaled=a.public_scaled, power=a.public_power, clear=a.public_clear, fixed_children=a.public_fixed_children, stable_mode=a.public_mode, static_roster=a.public_static_roster, roster=trainer if a.public_roster else None) if a.nonfla else short_delta(model) if jt and config.model_type == 'qwen3_5' else nullcontext() as coverage,
            group_scope as features,
            replay_scope as replay,
        ):
            outcome = trainer.train()
            if replay is not None:
                coverage["layer_replay"] = replay
            if features is not None:
                coverage["training_groups"] = features
        sync()
        save('final',flat())
        changed=sorted(k for k,v in fingerprints(model).items() if state0[k]!=v)
        assert changed and set(changed)<=set('parameter.score.'+k for k in head),changed
        assert len(history)==observed and trainer.state.global_step==15
        (a.output/'placement.json').write_text(json.dumps(dict(checked=checked,changed=changed,
            job=os.environ['SLURM_JOB_ID'],workers=0,head={k:list(p.shape) for k,p in head.items()})))
        assert len(times) == a.iterations
        after = jt.core.backend_fallback_count() if jt else None
        assert fallback == after and (jt is None or after == 0)
        result = dict(nonfla=a.nonfla,cuda_extension=a.cuda_extension,lr=.00002,trajectory_delta=a.trajectory_delta, flat_expansions=a.flat_expansions, projection_hits=projection_hits, plain_projections=a.plain_projections, status='trajectory_only' if a.trajectory else 'screening_completed', backend=a.backend, task=a.task,
            checkpoint=a.checkpoint, model_type=config.model_type, inputs=dict(row=row,batches=history),delta=coverage, dtype='float32',
            scope='PRM800K train, 30 solutions, 15 steps, SGD lr=2e-5, batch 2 x 256, frozen backbone no_grad, only classification head trainable, no LoRA' if prm else 'UltraFeedback train_prefs, 30 preferences, 15 steps, SGD lr=2e-5, batch 2 x 2 x 256, frozen backbone no_grad, only classification head trainable, no LoRA',
            warmup=a.warmup, iterations=a.iterations, step_seconds=times,
            median_step_seconds=statistics.median(times), training_loss=float(outcome.training_loss),
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),
            hardware=torch.cuda.get_device_name(0), fallback_before=fallback, fallback_after=after,
            l4_accepted=False, limitation='Requires paired numerical and provenance checks before L4 acceptance')
        (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
