"""Source-checked PPO actor/value/reward/reference trajectory, constrained greedy rollout."""
import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cuda','ascend'),default='cuda')
    p.add_argument('--backend',choices=('torch','jittor'),required=True)
    p.add_argument('--algorithm',choices=('ppo',),default='ppo')
    p.add_argument('--output',type=Path,required=True);p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--steps',type=int,default=3);a=p.parse_args()
    from _runtime import runtime_context,outside_output
    out=outside_output(a.output);out.mkdir();arrays={};metadata={}
    result=dict(status='running',algorithm='ppo',steps=a.steps,
        scope='tiny Qwen3 PPO actor and value model, FP32, one CUDA GPU, SGD momentum, constrained greedy rollout, random reward model; no stochastic sampling, LoRA or checkpoint-resume')
    if a.device == 'ascend':
        result['scope'] = result['scope'].replace('one CUDA GPU', 'one Ascend 910B3')
    try:
        if a.backend=='jittor':
            import torch,jittor_trl
            if a.device == 'cuda':
                import jittor_deepspeed
                jittor_deepspeed.arm()
            jittor_trl.arm()
        with runtime_context(a.backend,a.device) as (torch,device,identity):
            import copy
            import numpy as np
            from datasets import Dataset
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import (PreTrainedTokenizerFast,Qwen3Config,Qwen3ForCausalLM,
                Qwen3ForSequenceClassification,TrainerCallback,LogitsProcessor,LogitsProcessorList)
            from trl.experimental.ppo import PPOConfig,PPOTrainer
            torch.manual_seed(17);np.random.seed(17)
            if a.backend=='torch' and a.device=='cuda':torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            words=['<pad>','<eos>','<bos>','<unk>','Two','plus','three','equals','The','capital','of','France','is','five','Paris','seven','Berlin']
            if a.device == 'ascend':
                words = ['<pad>','<eos>','<bos>','<unk>','two','plus','equals','four','three','five']
            tok=Tokenizer(WordLevel({w:i for i,w in enumerate(words)},unk_token='<unk>'));tok.pre_tokenizer=Whitespace()
            tokenizer=PreTrainedTokenizerFast(tokenizer_object=tok,pad_token='<pad>',eos_token='<eos>',bos_token='<bos>',unk_token='<unk>',padding_side='left')
            config=Qwen3Config(vocab_size=len(words),hidden_size=32,intermediate_size=64,num_hidden_layers=1,num_attention_heads=2,
                num_key_value_heads=1,head_dim=16,max_position_embeddings=128,pad_token_id=0,eos_token_id=1,bos_token_id=2,attention_dropout=0.)
            config._attn_implementation='eager'
            actor=Qwen3ForCausalLM(config)
            if a.device == 'ascend' and a.backend == 'torch':
                import os
                from safetensors.torch import load_file
                actor.load_state_dict(load_file(str(Path(os.environ['TRL_ASCEND_TINY_CHECKPOINT'])/'model.safetensors')))
            actor=actor.to(device);reference=Qwen3ForCausalLM(config).to(device)
            score_config=copy.deepcopy(config);score_config.num_labels=1
            value=Qwen3ForSequenceClassification(score_config).to(device);reward=Qwen3ForSequenceClassification(score_config).to(device)
            model=torch.nn.ModuleDict({'actor':actor,'value':value})
            models={'policy':model,'reference':reference,'reward':reward}
            result['parameter_names']={role:[n for n,_ in m.named_parameters()] for role,m in models.items()}
            result['buffer_names']={role:[n for n,_ in m.named_buffers()] for role,m in models.items()}
            physical_count=0
            def capture(key,v):
                nonlocal physical_count
                if isinstance(v,torch.Tensor):
                    if v.device.type!=device:raise RuntimeError('off-device tensor: '+key)
                    if a.backend=='jittor':
                        import jittor as jt
                        v.sync()
                        if v.location()!='device' or jt.core.dispatch_context([v])[0] != ('acl' if a.device == 'ascend' else 'cuda'):raise RuntimeError('physical placement failure')
                    physical_count+=1;arrays[key]=v.detach().cpu().numpy().copy();metadata[key]=str(v.dtype)
                elif isinstance(v,Mapping):
                    for k,x in v.items():capture(key+'/'+str(k),x)
                elif isinstance(v,(tuple,list)):
                    for i,x in enumerate(v):capture(key+'/'+str(i),x)
                elif v is None or isinstance(v,(str,int,float,bool)):metadata[key]=v
                else:raise TypeError('unhandled capture '+str(type(v)))
            def tensors(m):return dict(list(m.named_parameters())+list(m.named_buffers()))
            initial={role+'/'+n:t.detach().cpu().numpy().copy() for role,m in models.items() for n,t in tensors(m).items()}
            if a.backend=='torch':
                if a.initial.exists():raise FileExistsError(a.initial)
                np.savez(a.initial,**initial)
            else:
                with np.load(a.initial,allow_pickle=False) as saved:
                    if set(saved.files)!=set(initial):raise RuntimeError('initial inventories differ')
                    with torch.no_grad():
                        for role,m in models.items():
                            for n,t in tensors(m).items():t.copy_(torch.tensor(saved[role+'/'+n],dtype=t.dtype,device=device))
            for role,m in models.items():capture('initial/'+role,tensors(m))
            result['initial_sha256']=hashlib.sha256(a.initial.read_bytes()).hexdigest()
            class TokenDomains(LogitsProcessor):
                def __call__(self,input_ids,scores):
                    mask=torch.full_like(scores,float('-inf'))
                    for row in range(scores.shape[0]):
                        width=3 if a.device=='ascend' else 6;start=4+width*(row%2);mask[row,start:start+width]=0
                    return scores+mask
            generate=actor.generate
            def constrained(*args,**kw):
                kw.update(do_sample=False,use_cache=False,logits_processor=LogitsProcessorList([TokenDomains()]))
                return generate(*args,**kw)
            actor.generate=constrained
            data=Dataset.from_list([{'input_ids':tokenizer(x,add_special_tokens=False)['input_ids']} for x in ('Two plus three equals','The capital of France is')])
            common=dict(output_dir=str(out/'trainer'),per_device_train_batch_size=2,per_device_eval_batch_size=2,
                gradient_accumulation_steps=1,gradient_checkpointing=False,total_episodes=2*a.steps,
                num_mini_batches=1,num_ppo_epochs=1,local_rollout_forward_batch_size=2,response_length=3,
                num_sample_generations=0,whiten_rewards=False,missing_eos_penalty=None,bf16=False,fp16=False,tf32=False,
                optim='sgd',learning_rate=1e-3,max_grad_norm=0.,lr_scheduler_type='constant',report_to='none',save_strategy='no',
                disable_tqdm=True,seed=17,data_seed=17)
            optimizer=torch.optim.SGD(model.parameters(),lr=1e-3,momentum=.9)
            trainer=PPOTrainer(args=PPOConfig(**common),processing_class=tokenizer,model=actor,ref_model=reference,
                reward_model=reward,value_model=value,train_dataset=data,eval_dataset=data,optimizers=(optimizer,None))
            result['trainer_class']=type(trainer).__module__+'.'+type(trainer).__qualname__
            from torch.utils.data import DataLoader
            trainer.dataloader=trainer.accelerator.prepare(DataLoader(data,batch_size=2,shuffle=False,drop_last=True,collate_fn=trainer.data_collator))
            result.update(training_arguments=common,data_order='sequential',grouped_batch_order='not applicable',
                input_gradient_applicability='Integer token IDs and masks are not differentiable; all actor and value parameter gradients are captured.')
            forward_models={'policy':actor,'reference':reference,'value_backbone':value.model,'reward_backbone':reward.model,'value_score':value.score,'reward_score':reward.score}
            counts={role:0 for role in forward_models};handles=[]
            for role,m in forward_models.items():
                def pre(module,args,kwargs,role=role):
                    capture('forward/'+role+'/'+str(counts[role])+'/inputs',kwargs)
                    capture('forward/'+role+'/'+str(counts[role])+'/activations',args)
                def post(module,args,output,role=role):
                    v=output if isinstance(output,torch.Tensor) else getattr(output,'logits',getattr(output,'last_hidden_state',None))
                    if v is None:raise RuntimeError('missing observed model output')
                    capture('forward/'+role+'/'+str(counts[role])+'/output',v);counts[role]+=1
                handles.extend([m.register_forward_pre_hook(pre,with_kwargs=True),m.register_forward_hook(post)])
            backward=trainer.accelerator.backward;updates=0
            def observed_backward(loss,*args,**kw):
                nonlocal updates
                capture('loss/'+str(updates),loss);backward(loss,*args,**kw)
                capture('step/'+str(updates)+'/gradients',{n:p.grad for n,p in model.named_parameters()});updates+=1
            trainer.accelerator.backward=observed_backward
            class Record(TrainerCallback):
                def on_step_end(self,args,state,control,**kw):
                    capture('step/'+str(state.global_step)+'/parameters',tensors(model))
                    for n,p in model.named_parameters():capture('step/'+str(state.global_step)+'/optimizer/'+n,optimizer.state.get(p,{}))
                def on_log(self,args,state,control,logs=None,**kw):
                    for name,v in (logs or {}).items():
                        if isinstance(v,(int,float)) and not any(x in name for x in ('runtime','per_second','step_time','total_flos','eps')):
                            key='metrics/'+str(state.global_step)+'/'+name;arrays[key]=np.asarray(v,dtype=np.float64);metadata[key]='scalar training metric'
            trainer.add_callback(Record())
            try:trainer.train()
            finally:trainer.accelerator.backward=backward
            for handle in handles:handle.remove()
            if trainer.state.global_step!=a.steps or updates!=a.steps:raise RuntimeError('incomplete PPO trajectory')
            for branch in ('actor.','value.'):
                if not any(not np.array_equal(arrays['initial/policy/'+n],arrays['step/'+str(a.steps)+'/parameters/'+n]) for n,_ in model.named_parameters() if n.startswith(branch)):
                    raise RuntimeError('no update for '+branch)
            for role in ('reference','reward'):
                capture('final/'+role,tensors(models[role]))
                for n in tensors(models[role]):
                    if not np.array_equal(arrays['initial/'+role+'/'+n],arrays['final/'+role+'/'+n]):raise RuntimeError('frozen '+role+' changed')
            result.update(status='complete',identity=identity,physical_checks=physical_count,forward_calls=counts,
                          loss=float(np.mean([arrays['loss/'+str(i)] for i in range(a.steps)])))
        np.savez(out/'arrays.npz',**arrays);(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        result['arrays_sha256']=hashlib.sha256((out/'arrays.npz').read_bytes()).hexdigest()
        result['harness_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except BaseException as e:result.update(status='failed',error=repr(e));raise
    finally:(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
