"""Bounded, source-checked TRL training trajectories in independent processes.

This harness uses unmodified Trainer APIs, tiny random Qwen3 models and synthetic
data. It does not grant support to official example scripts or external services.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from collections.abc import Mapping

TRAINER_CLASSES={'sft':'SFTTrainer','dpo':'DPOTrainer','reward':'RewardTrainer','kto':'KTOTrainer',
    'bco':'BCOTrainer','cpo':'CPOTrainer','orpo':'ORPOTrainer','prm':'PRMTrainer','gkd':'GKDTrainer',
    'grpo':'GRPOTrainer','gspo':'GRPOTrainer','online_dpo':'OnlineDPOTrainer','nash_md':'NashMDTrainer',
    'xpo':'XPOTrainer','rloo':'RLOOTrainer'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cuda','ascend'),default='cuda')
    p.add_argument('--backend', choices=['torch', 'jittor'], required=True)
    p.add_argument('--algorithm', choices=['sft','dpo','reward','kto','bco','cpo','orpo','prm','gkd','grpo','gspo','online_dpo','nash_md','xpo','rloo'], required=True)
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
    if a.device == 'ascend':
        result['scope'] = result['scope'].replace('one CUDA GPU', 'one Ascend 910B3')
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
        with runtime_context(a.backend,a.device) as (torch, device, identity):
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
            words = ['<pad>','<eos>','<bos>','<unk>','user','assistant','Two','plus','three','equals',
                     'five','seven','The','capital','of','France','is','Paris','Berlin','A','week','has',
                     'days','Hello','world','Good','bad','.','?','one','two','four']
            if a.device == 'ascend':
                words = ['<pad>','<eos>','<bos>','<unk>','two','plus','equals','four','three','five']
            tok = Tokenizer(WordLevel({w:i for i,w in enumerate(words)}, unk_token='<unk>'))
            tok.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token='<pad>', eos_token='<eos>',
                bos_token='<bos>', unk_token='<unk>', model_max_length=64)
            tokenizer.chat_template = "{% for m in messages %}{{ m['role'] + ' ' + m['content'] + ' <eos> ' }}{% endfor %}{% if add_generation_prompt %}assistant {% endif %}"
            config = Qwen3Config(vocab_size=len(words), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=128,
                pad_token_id=0, eos_token_id=1, bos_token_id=2, attention_dropout=0., tie_word_embeddings=False)
            config._attn_implementation = 'eager'
            config.num_labels = 1 if a.algorithm == 'reward' else 2
            cls = Qwen3ForSequenceClassification if a.algorithm=='reward' else Qwen3ForTokenClassification if a.algorithm=='prm' else Qwen3ForCausalLM
            model = cls(config)
            if a.device == 'ascend' and a.backend == 'torch':
                from safetensors.torch import load_file
                model.load_state_dict(load_file(str(Path(os.environ['TRL_ASCEND_TINY_CHECKPOINT'])/'model.safetensors')))
            model = model.to(device)
            refs = {}
            if a.algorithm == 'gkd':
                refs['teacher'] = Qwen3ForCausalLM(config).to(device)
            online = a.algorithm in ('online_dpo','nash_md','xpo','rloo')
            if a.algorithm in ('dpo','kto','bco','online_dpo','nash_md','xpo','rloo'):
                refs['reference'] = Qwen3ForCausalLM(config).to(device)
            if online:
                import copy
                reward_config=copy.deepcopy(config);reward_config.num_labels=1
                refs['reward']=Qwen3ForSequenceClassification(reward_config).to(device)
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
                        raise RuntimeError('tensor not physically resident/dispatched on CUDA')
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
            if a.algorithm == 'sft':
                from trl import SFTConfig as Config, SFTTrainer as Trainer
                common.update(max_length=32, packing=False)
                data = Dataset.from_list([{'text':r['prompt']+r['chosen']} for r in pair])
            elif a.algorithm in ('dpo','cpo','orpo'):
                if a.algorithm == 'dpo':
                    from trl import DPOConfig as Config, DPOTrainer as Trainer
                    kwargs['ref_model']=refs['reference']
                elif a.algorithm == 'cpo':
                    from trl.experimental.cpo import CPOConfig as Config, CPOTrainer as Trainer
                else:
                    from trl.experimental.orpo import ORPOConfig as Config, ORPOTrainer as Trainer
                common.update(max_length=32)
                data=Dataset.from_list(pair)
            elif a.algorithm in ('kto','bco'):
                if a.algorithm=='kto':
                    from trl.experimental.kto import KTOConfig as Config, KTOTrainer as Trainer
                else:
                    from trl.experimental.bco import BCOConfig as Config, BCOTrainer as Trainer
                kwargs['ref_model']=refs['reference']
                common.update(max_length=32)
                data=Dataset.from_list([{'prompt':r['prompt'],'completion':r[k],'label':k=='chosen'} for r in pair for k in ('chosen','rejected')])
            elif a.algorithm=='reward':
                from trl import RewardConfig as Config, RewardTrainer as Trainer
                common.update(max_length=32)
                data=Dataset.from_list([{'chosen':r['prompt']+r['chosen'],'rejected':r['prompt']+r['rejected']} for r in pair])
            elif a.algorithm=='prm':
                from trl.experimental.prm import PRMConfig as Config, PRMTrainer as Trainer
                common.update(max_length=32)
                data=Dataset.from_list([{'input_ids':[6,7,8,9,10+i,1],'labels':[-100]*4+[i,-100]} for i in range(2)])
            elif a.algorithm=='gkd':
                from trl.experimental.gkd import GKDConfig as Config, GKDTrainer as Trainer
                common.update(max_length=32, lmbda=0., max_new_tokens=3)
                kwargs['teacher_model']=refs['teacher']
                data=Dataset.from_list([{'messages':[{'role':'user','content':r['prompt']},{'role':'assistant','content':r['chosen']}]} for r in pair])
            elif online:
                if a.algorithm=='online_dpo':
                    from trl.experimental.online_dpo import OnlineDPOConfig as Config, OnlineDPOTrainer as Trainer
                elif a.algorithm=='nash_md':
                    from trl.experimental.nash_md import NashMDConfig as Config, NashMDTrainer as Trainer
                elif a.algorithm=='xpo':
                    from trl.experimental.xpo import XPOConfig as Config, XPOTrainer as Trainer
                else:
                    from trl import RLOOConfig as Config, RLOOTrainer as Trainer
                kwargs.update(reward_funcs=[refs['reward']],reward_processing_classes=[tokenizer])
                if a.algorithm=='nash_md':
                    # NashMD forwards processing_class to its parent internally.
                    kwargs.pop('reward_processing_classes')
                if a.algorithm=='rloo':
                    common.update(num_generations=2,max_completion_length=3,beta=0.01,shuffle_dataset=False,
                                  generation_kwargs={'do_sample':False,'use_cache':False})
                    # RLOO constructs its frozen reference from the policy.
                    # Align that registered reference after Trainer construction.
                else:
                    kwargs['ref_model']=refs['reference']
                    common.update(max_length=32,max_new_tokens=3,
                                  generation_kwargs={'do_sample':False,'use_cache':False})
                data=Dataset.from_list([{'prompt':r['prompt']} for r in pair])
                result['scope']+='; real constrained greedy generation with row-dependent token domains; random reward model; no stochastic-sampling claim'
            else:
                from trl import GRPOConfig as Config, GRPOTrainer as Trainer
                common.update(num_generations=2,max_completion_length=3,use_vllm=False,beta=0.,shuffle_dataset=False,
                    loss_type='grpo',importance_sampling_level='sequence' if a.algorithm=='gspo' else 'token')
                data=Dataset.from_list([{'prompt':r['prompt']} for r in pair])
                def fixed_rollouts(prompts,trainer):
                    return dict(prompt_ids=[tokenizer(x,add_special_tokens=False)['input_ids'] for x in prompts],
                                completion_ids=[[10+i%2,1] for i in range(len(prompts))], logprobs=None)
                def reward(completions,**kw):
                    return [1. if 'five' in c else -1. for c in completions]
                kwargs.update(rollout_func=fixed_rollouts,reward_funcs=reward)
                result['scope']+='; declared rollout_func with fixed completions, no generation or environment acceptance'
            optimizer=torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9)
            if a.algorithm=='rloo':
                # RLOO initializes its KL reference from config._name_or_path.
                # Provide a real local checkpoint, then use the aligned reference
                # already included in this fixture's complete initial inventory.
                bootstrap=out/'bootstrap'
                model.save_pretrained(bootstrap)
                model.config._name_or_path=str(bootstrap)
            if Trainer.__name__!=TRAINER_CLASSES[a.algorithm]:raise RuntimeError('algorithm dispatched to wrong Trainer class')
            result['trainer_class']=Trainer.__module__+'.'+Trainer.__qualname__
            trainer=Trainer(args=Config(**common), train_dataset=data, optimizers=(optimizer,None), **kwargs)
            if a.algorithm not in ('grpo','gspo','rloo'):
                from torch.utils.data import SequentialSampler
                trainer._get_train_sampler=lambda dataset=None: SequentialSampler(trainer.train_dataset if dataset is None else dataset)
            else:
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
            if a.algorithm=='rloo':
                # Public ref_model attribute is the actual model used by RLOO.
                trainer.ref_model=refs['reference']
                for parameter in trainer.ref_model.parameters():parameter.requires_grad_(False)
                trainer.ref_model.eval()
            if online:
                from transformers import LogitsProcessor, LogitsProcessorList
                class TokenDomains(LogitsProcessor):
                    """Declared input constraint; logits still choose among eight tokens."""
                    def __call__(self,input_ids,scores):
                        mask=torch.full_like(scores,float('-inf'))
                        for row in range(scores.shape[0]):
                            width=3 if a.device=='ascend' else 8
                            start=4+width*(row%2)
                            mask[row,start:start+width]=0
                        return scores+mask
                for generation_model in (model,refs['reference']):
                    original_generate=generation_model.generate
                    def constrained(*args,_generate=original_generate,**kw):
                        kw.update(do_sample=False,use_cache=False,logits_processor=LogitsProcessorList([TokenDomains()]))
                        return _generate(*args,**kw)
                    generation_model.generate=constrained
            result['training_arguments']=common
            result['input_gradient_applicability']='Token IDs, masks and labels are integer inputs; no differentiable external inputs. All model parameter gradients are captured.'
            call_counts={role:0 for role in models}
            handles=[]
            for role,m in models.items():
                def pre(module, args, kwargs, role=role):
                    capture('forward/'+role+'/'+str(call_counts[role])+'/inputs', kwargs)
                    capture('forward/'+role+'/'+str(call_counts[role])+'/inputs_positional', args)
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
        (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
