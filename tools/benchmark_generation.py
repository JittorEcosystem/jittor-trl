"""Greedy generation stage of the paired local judge benchmark."""
import argparse
from contextlib import ExitStack, nullcontext
from pathlib import Path


def main(recurrence=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "preferences", "output", "logit-scratch"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--backend", choices=("native", "jittor"), required=True)
    parser.add_argument("--task", choices=("evaluation",), required=True)
    parser.add_argument("--grouped-decode", action="store_true",
                        help="Use verified grouped attention for one-token FP32 decoding")
    parser.add_argument("--decode-norm", action="store_true")
    parser.add_argument("--static-generation", action="store_true")
    parser.add_argument("--short-delta", action="store_true")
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
    parser.add_argument("--public-decode", action="store_true")
    parser.add_argument("--public-walk", action="store_true",
                        help="Reuse public module traversal for this fixed evaluation tree")
    parser.add_argument("--public-state-replay", action="store_true")
    opts = parser.parse_args()
    if (opts.public_walk or opts.public_decode or opts.public_blocks or opts.public_norms or opts.public_nonexpanding or opts.public_expansions or opts.public_readout or opts.public_scaled or opts.public_power or opts.public_clear) and not (opts.cuda_extension and opts.nonfla):
        parser.error("Public model optimizations require the isolated CUDA candidate")
    if opts.nonfla and any((opts.grouped_decode,opts.decode_norm,opts.static_generation,opts.short_delta,recurrence)):
        parser.error("Private options disabled for isolated comparison")
    if opts.cuda_extension and opts.backend != "jittor":
        raise ValueError("CUDA adapter requires Jittor")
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
        model, loading = AutoModelForImageTextToText.from_pretrained(
            str(checkpoint), config=config, dtype=torch.float32, local_files_only=True,
            trust_remote_code=False, attn_implementation='eager', output_loading_info=True)
        assert not any(loading.get(k) for k in ('mismatched_keys', 'error_msgs', 'unexpected_keys', 'missing_keys')), loading
        model = model.to('cuda')
        if config.model_type=="gemma4":
            from real_model_vision_trajectory import initialize_positions_on_cuda
            initialize_positions_on_cuda(torch,model)
        model.requires_grad_(False)

        import time,statistics,functools
        model.eval()
        raw=opts.preferences.read_bytes()
        assert hashlib.sha256(raw).hexdigest()=='5d78ac70cc0d4147cee25596e3d8bb08ee82663a67d7a5f942fa502103de30f4'
        prompts=[r['pair']['chosen'][0]['content'] for r in json.loads(raw)['rows']]
        assert len(set(prompts))==30
        tokens=[]
        tokenizer.padding_side='left'
        template=(json.loads((checkpoint/'chat_template.json').read_text())['chat_template'] if (checkpoint/'chat_template.json').is_file()
                  else (checkpoint/'chat_template.jinja').read_text())
        def render(prompt):
            return tokenizer.apply_chat_template([{'role':'user','content':[{'type':'text','text':prompt}]}],
                chat_template=template,tokenize=False,add_generation_prompt=True,enable_thinking=False)
        profile=[]
        original=model.forward
        @functools.wraps(original)
        def wrapped(*a,**kw):
            sync(torch,jt)
            start=time.perf_counter()
            result=original(*a,**kw)
            sync(torch,jt)
            profile[-1].append((time.perf_counter()-start)*1000)
            return result
        times=[]
        answers=[]
        coverage = normcalls = grouped_hits = None
        with torch.no_grad(), ExitStack() as stack:
            if opts.nonfla:
                from nonfla_guard import original_delta
                coverage=stack.enter_context(original_delta(model, blocks=opts.public_blocks, norms=opts.public_norms, expansions=opts.public_expansions, nonexpanding=opts.public_nonexpanding, readout=opts.public_readout, scaled=opts.public_scaled, power=opts.public_power, clear=opts.public_clear))
            if opts.public_state_replay:
                if not (opts.nonfla and opts.cuda_extension and jt):
                    raise RuntimeError("Requires non-FLA CUDA candidate")
                from jittor_trl_cuda.training import frozen_state_replay
                layers = model.model.language_model.layers
                kinds = config.get_text_config().layer_types
                slots = [(i,layer) for i,layer in enumerate(layers) if kinds[i]=="linear_attention"]
                coverage["state_replay"] = stack.enter_context(frozen_state_replay(
                    slots, deterministic=True, state_token=lambda layer:(layer.training,layer.layer_type)))
            if opts.public_walk:
                from jittor_trl_cuda.training import stable_module_walk
                if model.training:
                    raise RuntimeError("Expected a frozen evaluation topology")
                coverage["generation_walk"] = stack.enter_context(
                    stable_module_walk(model, fixed_topology=True))
            if opts.public_decode:
                from jittor_transformers_cuda import grouped_decode as public_decode
                coverage["decode"] = stack.enter_context(public_decode(model))
            if jt and opts.grouped_decode:
                from grouped_decode import grouped_decode
                grouped_hits = stack.enter_context(grouped_decode(model, torch))
            if jt and opts.decode_norm:
                from decode_norm import decode_norm
                text = getattr(model.model,"text_model",None)
                if text is None:
                    text = model.model.language_model
                normcalls=stack.enter_context(decode_norm(text, torch, jt))
            if jt and opts.short_delta:
                from qwen_short_delta import short_delta
                coverage=stack.enter_context(short_delta(model))
                if recurrence is not None:
                    stack.enter_context(recurrence(model))
            if jt and opts.static_generation:
                from fixed_training import _temporary
                assert not model.training
                original_modules=model.modules
                modules=tuple(original_modules())
                stack.enter_context(_temporary([(model,"modules",lambda: list(modules))]))
                stack.enter_context(jt.flag_scope(auto_graph_replay=0))
            for i in range(15):
                if i==1: model.forward=wrapped
                if i==4: model.forward=original
                sync(torch,jt)
                if i==5: torch.cuda.reset_peak_memory_stats()
                t0=time.perf_counter()
                batch=tokenizer([render(p) for p in prompts[2*i:2*i+2]],add_special_tokens=False,padding='max_length',max_length=256,return_tensors='pt',return_token_type_ids=False)
                encoded={k:v.to('cuda') for k,v in batch.items()}
                assert tuple(encoded['input_ids'].shape)==(2,256)
                sync(torch,jt)
                t1=time.perf_counter()
                profile.append([])
                output=model.generate(**encoded,do_sample=False,use_cache=True,max_new_tokens=16,disable_compile=True)
                sync(torch,jt)
                t2=time.perf_counter()
                assert output.device.type=='cuda'
                if jt:
                    output.sync()
                    assert output.location()=='device'
                rows=output[:,encoded['input_ids'].shape[1]:].detach().cpu().numpy().tolist()
                strings=tokenizer.batch_decode(rows,skip_special_tokens=True)
                t3=time.perf_counter()
                answers.append(dict(ids=rows,text=strings))
                if i==0: print('ANSWER',rows,strings,flush=True)
                assert all(x.strip() for x in strings)
                times.append([t1-t0,t2-t1,t3-t2,t3-t0])
                tokens.append({k:v.detach().cpu().numpy().tolist() for k,v in encoded.items()})
                del output,encoded,batch
        if jt and opts.static_generation:
            assert tuple(map(id,modules))==tuple(map(id,model.modules()))
        if coverage is not None and not opts.nonfla:
            assert coverage["used"]>0
        assert len(answers)==len(tokens)==15
        assert all(len(c)>1 for c in profile[1:4])
        after=jt.core.backend_fallback_count() if jt else None
        assert before==after and (jt is None or after==0)
        if grouped_hits is not None and not grouped_hits[0]:
            raise RuntimeError("No eligible grouped decoding calls")
        if normcalls is not None:assert normcalls[0]>0
        measured=[t[1] for t in times[5:]]
        info=dict(status='generation_only',task=task,model=name,backend=backend,iterations=10,warmup=5,
            checkpoint=str(checkpoint),scope='generation only, greedy, use_cache=True, 16 token limit, batch two',dtype='float32',
            hardware=torch.cuda.get_device_name(0),prompts=prompts,answers=answers,inputs=tokens,
            median_step_seconds=statistics.median(measured),step_seconds=measured,
            stages_s=times[5:],profile_forward_ms=profile[1:4],
            peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),fallback_before=before,fallback_after=after,
            nonfla=opts.nonfla,cuda_extension=opts.cuda_extension,grouped_hits=grouped_hits,delta=coverage,norm_calls=normcalls,static_generation=opts.static_generation,l4_accepted=False)
        (out/'result.json').write_text(json.dumps(info,indent=2))


if __name__ == "__main__":
    main()
