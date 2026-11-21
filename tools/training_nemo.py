"""Three-step external-rollout GRPO with a real NeMo Gym service and frozen rollout policy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from collections.abc import Mapping

TRAINER_CLASSES={'nemo':'GRPOTrainer'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=('cuda', 'ascend'), default='cuda')
    p.add_argument('--backend', choices=['torch', 'jittor'], required=True)
    p.add_argument('--algorithm', choices=['nemo'], required=True)
    p.add_argument('--environment-python', type=Path, required=True)
    p.add_argument('--environment-config', type=Path, required=True)
    p.add_argument('--model-endpoint', required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--initial', type=Path, required=True)
    p.add_argument('--steps', type=int, default=3)
    a = p.parse_args()
    from _runtime import runtime_context, outside_output
    out = outside_output(a.output)
    out.mkdir()
    result = dict(status='running', algorithm=a.algorithm, steps=a.steps,
                  scope='tiny Qwen3, FP32, one CUDA GPU, no LoRA, synthetic data, SGD momentum; no checkpoint-resume claim')
    arrays, metadata = {}, {}
    environment=None
    try:
        if a.backend == 'jittor':
            # Source-mode launchers may have imported native Jittor before the
            # Torch frontend. That supported import order requires explicit arm.
            import torch
            import jittor_trl
            if a.device == 'cuda':
                import jittor_deepspeed
                jittor_deepspeed.arm()
            jittor_trl.arm()
        with runtime_context(a.backend, a.device) as (torch, device, identity):
            import numpy as np
            from datasets import Dataset
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import (PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM,
                                      Qwen3ForSequenceClassification, Qwen3ForTokenClassification, TrainerCallback)
            torch.manual_seed(17)
            np.random.seed(17)
            if a.backend == 'torch' and a.device == 'cuda':
                torch.backends.cuda.matmul.allow_tf32 = False
                torch.backends.cudnn.allow_tf32 = False
            from transformers import AutoTokenizer
            tokenizer=AutoTokenizer.from_pretrained(a.model,local_files_only=True)
            tokenizer.padding_side='left'
            config = Qwen3Config(vocab_size=len(tokenizer), hidden_size=8, intermediate_size=16, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1, head_dim=4, max_position_embeddings=2048,
                pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id,
                bos_token_id=tokenizer.bos_token_id, attention_dropout=0., tie_word_embeddings=False)
            if a.device == 'ascend':
                config = Qwen3Config.from_pretrained(a.model, local_files_only=True)
                config.max_position_embeddings = 512
            config._attn_implementation = 'eager'
            model = Qwen3ForCausalLM(config)
            if a.device == 'ascend' and a.backend == 'torch':
                from safetensors.torch import load_file
                model.load_state_dict(load_file(str(a.model / 'model.safetensors')))
            model = model.to(device)
            refs = {};online = False
            models = {'policy':model, **refs}
            result['parameter_names']={role:[n for n,_ in m.named_parameters()] for role,m in models.items()}
            result['buffer_names']={role:[n for n,_ in m.named_buffers()] for role,m in models.items()}
            physical_count = 0
            def physical(t):
                nonlocal physical_count
                if t.device.type != device:
                    raise RuntimeError('tensor left declared device')
                if a.backend == 'jittor':
                    import jittor as jt
                    t.sync()
                    if t.location() != 'device' or jt.core.dispatch_context([t])[0] != ('acl' if a.device == 'ascend' else 'cuda'):
                        raise RuntimeError('tensor not physically resident on the requested accelerator')
                physical_count += 1
            def capture(key, value):
                if isinstance(value, torch.Tensor):
                    physical(value)
                    arrays[key] = value.detach().cpu().numpy().copy()
                    metadata[key] = str(value.dtype)
                elif value is None or isinstance(value, (str,int,float,bool)):
                    metadata[key] = value
                elif isinstance(value, Mapping):
                    for k,v in value.items(): capture(key+'/'+str(k), v)
                elif isinstance(value, (tuple,list)):
                    for i,v in enumerate(value): capture(key+'/'+str(i),v)
                else:
                    raise TypeError('unhandled evidence type '+str(type(value)))
            def model_tensors(m):
                # state_dict omits non-persistent buffers such as rotary inv_freq.
                return dict(list(m.named_parameters())+list(m.named_buffers()))
            initial = {}
            for role,m in models.items():
                for name,t in model_tensors(m).items(): initial[role+'/'+name] = t.detach().cpu().numpy().copy()
            if a.backend == 'torch':
                if a.initial.exists(): raise FileExistsError(a.initial)
                np.savez(a.initial, **initial)
            else:
                with np.load(a.initial, allow_pickle=False) as saved:
                    if set(saved.files) != set(initial): raise RuntimeError('initial model inventory differs')
                    with torch.no_grad():
                        for role,m in models.items():
                            for name,t in model_tensors(m).items():
                                t.copy_(torch.tensor(saved[role+'/'+name],device=device,dtype=t.dtype))
            for role,m in models.items(): capture('initial/'+role,model_tensors(m))
            result['initial_sha256'] = hashlib.sha256(a.initial.read_bytes()).hexdigest()
            pair = [{'prompt':'Two plus three equals','chosen':' five <eos>','rejected':' seven <eos>'},
                    {'prompt':'The capital of France is','chosen':' Paris <eos>','rejected':' Berlin <eos>'}]
            common = dict(output_dir=str(out/'trainer'), max_steps=a.steps, learning_rate=1e-3,
                per_device_train_batch_size=2, gradient_accumulation_steps=1, gradient_checkpointing=False,
                bf16=False, fp16=False, tf32=False, optim='sgd', max_grad_norm=0., save_strategy='no',
                report_to='none', dataloader_num_workers=0, disable_tqdm=True, logging_steps=1,
                seed=17, data_seed=17, lr_scheduler_type='constant')
            kwargs = dict(model=model, processing_class=tokenizer)
            from trl import GRPOConfig as Config, GRPOTrainer as Trainer
            from nemo_rollout import NemoGymRollout
            common.update(num_generations=2,max_completion_length=192 if a.device == 'ascend' else 64,use_vllm=False,beta=0.,shuffle_dataset=False,
                          loss_type='grpo',importance_sampling_level='token',mask_truncated_completions=False)
            data=Dataset.from_list([{'prompt':r['prompt']} for r in pair])
            environment=NemoGymRollout(a.environment_python,a.environment_config,a.model_endpoint,out,
                                       project_tiny_vocab=a.device == 'ascend')
            def reward(completions,env_reward,**kw):return env_reward
            kwargs.update(rollout_func=environment,reward_funcs=reward)
            result['scope']='tiny random Qwen3 FP32 GRPO with the Qwen3 tokenizer, one CUDA GPU, SGD momentum, real NeMo Gym weather tool and positive/negative verifier branches; frozen native vLLM Qwen3-0.6B rollout policy; upstream HTTP/parser helper; no on-policy weight synchronization, LoRA, stochastic-sampling or task-quality claim'
            if a.device == 'ascend':
                result['scope'] = ('9,984-parameter Qwen3 FP32 GRPO on one Ascend 910B3 with SGD momentum; '
                                   'real NeMo Gym weather tool and both verifier branches; frozen official Qwen3-0.6B '
                                   'non-thinking rollout on Torch NPU; compact encoding into the tiny vocabulary')
            optimizer=torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
            if Trainer.__name__!=TRAINER_CLASSES[a.algorithm]:raise RuntimeError('algorithm dispatched to wrong Trainer class')
            result['trainer_class']=Trainer.__module__+'.'+Trainer.__qualname__
            trainer=Trainer(args=Config(**common), train_dataset=data, optimizers=(optimizer,None), **kwargs)
            # The official grouped trainer shuffles rollout rows internally.
            # Canonicalize the supplied training batch, not any computed math.
            original_prepare=trainer._prepare_inputs
            def ordered_prepare(inputs):
                prepared=original_prepare(inputs)
                if isinstance(prepared,Mapping) and 'completion_ids' in prepared:
                    ids=prepared['completion_ids'].detach().cpu().numpy().tolist()
                    order=sorted(range(len(ids)),key=lambda i:ids[i])
                    permutation=torch.tensor(order,device=device,dtype=torch.long)
                    return {k:(v.index_select(0,permutation) if isinstance(v,torch.Tensor) and v.ndim and v.shape[0]==len(order) else v) for k,v in prepared.items()}
                return prepared
            trainer._prepare_inputs=ordered_prepare
            result['data_order']='sequential; grouped trainers retain official RepeatSampler with shuffle_dataset=False'
            result['grouped_batch_order']='completion token IDs lexicographic after official rollout preparation'
            result['training_arguments']=common
            result['input_gradient_applicability']='Token IDs, masks and labels are integer inputs; no differentiable external inputs. All model parameter gradients are captured.'
            call_counts={role:0 for role in models}
            handles=[]
            for role,m in models.items():
                def pre(module, args, kwargs, role=role):
                    capture('forward/'+role+'/'+str(call_counts[role])+'/inputs', kwargs)
                def post(module, args, output, role=role):
                    capture('forward/'+role+'/'+str(call_counts[role])+'/logits', output.logits)
                    if getattr(output,'loss',None) is not None: capture('forward/'+role+'/'+str(call_counts[role])+'/loss',output.loss)
                    call_counts[role]+=1
                handles.extend([m.register_forward_pre_hook(pre,with_kwargs=True),m.register_forward_hook(post)])
            orig=trainer.compute_loss
            loss_count=0
            def compute(*args,**kwargs):
                nonlocal loss_count
                if len(args)>1: capture('loss_inputs/'+str(loss_count), args[1])
                elif 'inputs' in kwargs:capture('loss_inputs/'+str(loss_count), kwargs['inputs'])
                value=orig(*args,**kwargs)
                capture('loss/'+str(loss_count),value[0] if isinstance(value,tuple) else value)
                loss_count+=1
                return value
            trainer.compute_loss=compute
            # Some online trainers implement training_step rather than compute_loss.
            # Observing backward sees their actual loss without replacing its math.
            original_backward=trainer.accelerator.backward
            backward_count=0
            def observed_backward(loss,*args,**kw):
                nonlocal backward_count
                if online:capture('loss/'+str(backward_count),loss)
                value=original_backward(loss,*args,**kw)
                backward_count+=1
                return value
            trainer.accelerator.backward=observed_backward
            class Record(TrainerCallback):
                def on_log(self,args,state,control,logs=None,**kw):
                    for name,value in (logs or {}).items():
                        if isinstance(value,(int,float)) and not any(x in name for x in ('runtime','per_second','step_time','total_flos')):
                            key='metrics/'+str(state.global_step)+'/'+name
                            arrays[key]=np.asarray(value,dtype=np.float64)
                            metadata[key]='scalar training metric'
                def on_pre_optimizer_step(self,args,state,control,**kw):
                    if not any(p.grad is not None for p in model.parameters()): raise RuntimeError('no gradients')
                    capture('step/'+str(state.global_step)+'/gradients',{n:p.grad for n,p in model.named_parameters()})
                def on_step_end(self,args,state,control,**kw):
                    capture('step/'+str(state.global_step)+'/parameters', model_tensors(model))
                    for n,param in model.named_parameters():
                        capture('step/'+str(state.global_step)+'/optimizer/'+n, optimizer.state.get(param,{}))
            trainer.add_callback(Record())
            try:trained=trainer.train()
            finally:trainer.accelerator.backward=original_backward
            result['environment_source_commit']=environment.source_commit
            result['environment_upstream_source_sha256']=environment.upstream_source_sha256
            result['environment_trajectory_sha256']=environment.close();environment=None
            result['environment_harness_sha256']={name:hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in ('nemo_rollout.py','nemo_worker.py')}
            for h in handles:h.remove()
            if trainer.state.global_step!=a.steps:raise RuntimeError('incomplete trajectory')
            if not any(not np.array_equal(arrays['initial/policy/'+n],arrays['step/'+str(a.steps)+'/parameters/'+n]) for n,_ in model.named_parameters()):
                raise RuntimeError('no parameter update')
            for role,m in refs.items(): capture('final/'+role,model_tensors(m))
            result.update(status='complete', identity=identity, physical_checks=physical_count,
                          loss=float(trained.training_loss), forward_calls=call_counts)
        np.savez(out/'arrays.npz',**arrays)
        (out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        result['arrays_sha256']=hashlib.sha256((out/'arrays.npz').read_bytes()).hexdigest()
        result['harness_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except BaseException as error:
        result.update(status='failed',error=type(error).__name__+': '+str(error))
        raise
    finally:
        if environment is not None:environment.close()
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
