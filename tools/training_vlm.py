"""Paired three-step image-only Qwen2-VL SFT, DPO and MPO trajectories."""
import argparse
from collections.abc import Mapping
import hashlib
import json
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=('cuda','ascend'),default='cuda')
    p.add_argument('--backend',choices=('torch','jittor'),required=True)
    p.add_argument('--algorithm',choices=('sft_vlm','dpo_vlm','mpo'),required=True)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--initial',type=Path,required=True)
    p.add_argument('--image-patch-size',type=int,choices=(4,14),default=14)
    p.add_argument('--steps',type=int,default=3);a=p.parse_args()
    from _runtime import runtime_context,outside_output
    out=outside_output(a.output);out.mkdir()
    result=dict(status='running',algorithm=a.algorithm,steps=a.steps,
        scope='tiny random Qwen2-VL, image-only FP32, one CUDA GPU, synthetic 28x28 RGB images, SGD momentum, no LoRA or checkpoint-resume')
    side = 2 * a.image_patch_size
    result['scope'] = result['scope'].replace('28x28', f'{side}x{side}')
    arrays={};metadata={}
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
            import numpy as np
            from PIL import Image
            from datasets import Dataset
            from tokenizers import Tokenizer
            from tokenizers.models import WordLevel
            from tokenizers.pre_tokenizers import Whitespace
            from transformers import (Qwen2TokenizerFast,Qwen2VLConfig,Qwen2VLForConditionalGeneration,
                Qwen2VLImageProcessor,Qwen2VLProcessor,ProcessorMixin,TrainerCallback)
            from trl import SFTConfig,SFTTrainer,DPOConfig,DPOTrainer
            torch.manual_seed(17);np.random.seed(17)
            if a.backend=='torch' and a.device=='cuda':
                torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            elif a.backend == 'torch' and a.device == 'ascend':
                torch.npu.conv.allow_hf32 = False
                torch.npu.matmul.allow_hf32 = False
            words=['<pad>','<eos>','<bos>','<unk>','user','assistant','What','color','Red','Blue','.','?',
                '<|im_start|>','<|im_end|>','<|vision_start|>','<|vision_end|>','<|image_pad|>','<|video_pad|>']
            tok=Tokenizer(WordLevel({w:i for i,w in enumerate(words)},unk_token='<unk>'));tok.pre_tokenizer=Whitespace()
            tokenizer=Qwen2TokenizerFast(tokenizer_object=tok,pad_token='<pad>',eos_token='<eos>',bos_token='<bos>',unk_token='<unk>',padding_side='left')
            tokenizer.add_special_tokens({'additional_special_tokens':words[12:]})
            template="{% for message in messages %}<|im_start|>{{ message['role'] }} {% if message['content'] is string %}{{ message['content'] }}{% else %}{% for item in message['content'] %}{% if item['type'] == 'image' %}<|vision_start|><|image_pad|><|vision_end|>{% elif item['type'] == 'text' %}{{ item['text'] }}{% endif %}{% endfor %}{% endif %}<|im_end|> {% endfor %}{% if add_generation_prompt %}<|im_start|>assistant {% endif %}"
            class ImageOnlyProcessor(Qwen2VLProcessor):
                attributes=['image_processor','tokenizer']
                def __init__(self,ip,tok):
                    self.image_token='<|image_pad|>';self.video_token='<|video_pad|>'
                    self.image_token_id=tok.convert_tokens_to_ids(self.image_token);self.video_token_id=tok.convert_tokens_to_ids(self.video_token)
                    self.video_processor=None
                    ProcessorMixin.__init__(self,ip,tok,chat_template=template)
            processor=ImageOnlyProcessor(Qwen2VLImageProcessor(min_pixels=side*side,max_pixels=side*side,patch_size=a.image_patch_size),tokenizer)
            config=Qwen2VLConfig(text_config=dict(vocab_size=len(tokenizer),hidden_size=32,intermediate_size=64,
                num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,max_position_embeddings=128,
                rope_scaling={'rope_type':'default','mrope_section':[2,3,3]},pad_token_id=0,eos_token_id=1),
                vision_config=dict(depth=1,embed_dim=32,hidden_size=32,mlp_ratio=2,num_heads=2,in_channels=3,
                patch_size=a.image_patch_size,spatial_merge_size=2,temporal_patch_size=2),image_token_id=16,vision_start_token_id=14,
                vision_end_token_id=15,pad_token_id=0,eos_token_id=1)
            config._attn_implementation='eager';config.text_config._attn_implementation='eager';config.vision_config._attn_implementation='eager'
            model=Qwen2VLForConditionalGeneration(config).to(device)
            refs={} if a.algorithm=='sft_vlm' else {'reference':Qwen2VLForConditionalGeneration(config).to(device)}
            models={'policy':model,**refs}
            result['parameter_names']={role:[n for n,_ in m.named_parameters()] for role,m in models.items()}
            result['buffer_names']={role:[n for n,_ in m.named_buffers()] for role,m in models.items()}
            physical_count=0
            def capture(key,value):
                nonlocal physical_count
                if isinstance(value,torch.Tensor):
                    if value.device.type!=device:raise RuntimeError('tensor is not CUDA: '+key)
                    if a.backend=='jittor':
                        import jittor as jt
                        value.sync()
                        if value.location()!='device' or jt.core.dispatch_context([value])[0] != ('acl' if a.device == 'ascend' else 'cuda'):raise RuntimeError('physical placement failed: '+key)
                    physical_count+=1;arrays[key]=value.detach().cpu().numpy().copy();metadata[key]=str(value.dtype)
                elif isinstance(value,Mapping):
                    for k,v in value.items():capture(key+'/'+str(k),v)
                elif isinstance(value,(tuple,list)):
                    for i,v in enumerate(value):capture(key+'/'+str(i),v)
                elif value is None or isinstance(value,(str,bool,int,float)):metadata[key]=value
                else:raise TypeError('unhandled capture '+str(type(value)))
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
            images=[Image.new('RGB',(side,side),(240,30,10)),Image.new('RGB',(side,side),(10,30,240))]
            rows=[]
            for i,img in enumerate(images):
                prompt=[{'role':'user','content':'What color?'}]
                chosen=[{'role':'assistant','content':'Red.' if i==0 else 'Blue.'}]
                rejected=[{'role':'assistant','content':'Blue.' if i==0 else 'Red.'}]
                rows.append({'image':img,**({'messages':prompt+chosen} if a.algorithm=='sft_vlm' else {'prompt':prompt,'chosen':chosen,'rejected':rejected})})
            common=dict(output_dir=str(out/'trainer'),max_steps=a.steps,learning_rate=1e-3,per_device_train_batch_size=2,
                gradient_accumulation_steps=1,gradient_checkpointing=False,bf16=False,fp16=False,tf32=False,
                optim='sgd',max_grad_norm=0.,save_strategy='no',report_to='none',dataloader_num_workers=0,
                disable_tqdm=True,logging_steps=1,seed=17,data_seed=17,lr_scheduler_type='constant',max_length=None,remove_unused_columns=False)
            optimizer=torch.optim.SGD(model.parameters(),lr=1e-3,momentum=.9)
            if a.algorithm=='sft_vlm':Config,Trainer=SFTConfig,SFTTrainer;kw={}
            else:
                Config,Trainer=DPOConfig,DPOTrainer;kw={'ref_model':refs['reference']}
                if a.algorithm=='mpo':common.update(loss_type=['sigmoid','bco_pair','sft'],loss_weights=[.8,.2,1.])
            trainer=Trainer(model=model,args=Config(**common),train_dataset=Dataset.from_list(rows),processing_class=processor,optimizers=(optimizer,None),**kw)
            result['trainer_class']=type(trainer).__module__+'.'+type(trainer).__qualname__
            from torch.utils.data import SequentialSampler
            trainer._get_train_sampler=lambda dataset=None:SequentialSampler(trainer.train_dataset if dataset is None else dataset)
            result.update(training_arguments=common,data_order='sequential',grouped_batch_order='not applicable',
                input_gradient_applicability='Integer token IDs and image-grid metadata are not differentiable. All policy pixel-value input gradients and parameter gradients are captured.')
            counts={role:0 for role in models};handles=[];pixels=[]
            for role,m in models.items():
                def pre(module,args,kwargs,role=role):
                    if role=='policy':
                        pixel=kwargs.get('pixel_values')
                        if pixel is None:raise RuntimeError('missing policy vision input')
                        pixel.requires_grad_(True);pixel.retain_grad();pixels.append((counts[role],pixel))
                    capture('forward/'+role+'/'+str(counts[role])+'/inputs',kwargs)
                def post(module,args,output,role=role):
                    capture('forward/'+role+'/'+str(counts[role])+'/logits',output.logits)
                    if getattr(output,'loss',None) is not None:capture('forward/'+role+'/'+str(counts[role])+'/loss',output.loss)
                    counts[role]+=1
                handles.extend([m.register_forward_pre_hook(pre,with_kwargs=True),m.register_forward_hook(post)])
            original_loss=trainer.compute_loss;loss_count=0
            def loss(*args,**kwargs):
                nonlocal loss_count
                if len(args)>1:capture('loss_inputs/'+str(loss_count),args[1])
                value=original_loss(*args,**kwargs);capture('loss/'+str(loss_count),value[0] if isinstance(value,tuple) else value);loss_count+=1;return value
            trainer.compute_loss=loss
            class Record(TrainerCallback):
                def on_pre_optimizer_step(self,args,state,control,**kw):
                    capture('step/'+str(state.global_step)+'/gradients',{n:p.grad for n,p in model.named_parameters()})
                    for call,pixel in pixels:
                        if pixel.grad is None:raise RuntimeError('missing image input gradient')
                        capture('input_gradients/'+str(call)+'/pixel_values',pixel.grad)
                    pixels.clear()
                def on_step_end(self,args,state,control,**kw):
                    capture('step/'+str(state.global_step)+'/parameters',tensors(model))
                    for n,p in model.named_parameters():capture('step/'+str(state.global_step)+'/optimizer/'+n,optimizer.state.get(p,{}))
                def on_log(self,args,state,control,logs=None,**kw):
                    for name,value in (logs or {}).items():
                        if isinstance(value,(int,float)) and not any(x in name for x in ('runtime','per_second','step_time','total_flos')):
                            key='metrics/'+str(state.global_step)+'/'+name;arrays[key]=np.asarray(value,dtype=np.float64);metadata[key]='scalar training metric'
            trainer.add_callback(Record());trained=trainer.train()
            for handle in handles:handle.remove()
            if trainer.state.global_step!=a.steps:raise RuntimeError('trajectory did not complete')
            if not any(not np.array_equal(arrays['initial/policy/'+n],arrays['step/'+str(a.steps)+'/parameters/'+n]) for n,_ in model.named_parameters()):raise RuntimeError('no policy update')
            for role,m in refs.items():capture('final/'+role,tensors(m))
            result.update(status='complete',identity=identity,physical_checks=physical_count,loss=float(trained.training_loss),forward_calls=counts)
        np.savez(out/'arrays.npz',**arrays);(out/'metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
        result['arrays_sha256']=hashlib.sha256((out/'arrays.npz').read_bytes()).hexdigest()
        result['harness_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except BaseException as e:result.update(status='failed',error=repr(e));raise
    finally:(out/'result.json').write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
