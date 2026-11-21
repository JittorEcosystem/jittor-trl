"""Run original SFTTrainer against a local model and JSONL text dataset."""
import argparse
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from _runtime import runtime_context,check_tensor_device,outside_output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',required=True)
    parser.add_argument('--dataset',required=True)
    parser.add_argument('--output',required=True)
    parser.add_argument('--backend',choices=['jittor','torch'],default='jittor')
    parser.add_argument('--device',choices=['cpu','cuda','ascend'],default='cpu')
    parser.add_argument('--steps',type=int,default=2)
    args=parser.parse_args()
    if args.steps<1:parser.error('--steps must be positive')
    model_path=Path(args.model).expanduser().resolve()
    data_path=Path(args.dataset).expanduser().resolve()
    if not (model_path/'config.json').is_file() or not data_path.is_file():
        parser.error('model and dataset must exist locally; no downloads')
    output=outside_output(args.output)
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_DATASETS_OFFLINE='1')
    with runtime_context(args.backend,args.device) as (torch,selected,identity):
        from datasets import load_dataset
        from transformers import AutoModelForCausalLM,AutoTokenizer
        from trl import SFTConfig,SFTTrainer
        tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:raise ValueError('tokenizer needs pad_token or eos_token')
            tokenizer.pad_token=tokenizer.eos_token
        model=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True,torch_dtype=torch.float32).to(selected)
        for parameter in model.parameters():check_tensor_device(parameter,selected)
        dataset=load_dataset('json',data_files=str(data_path),split='train')
        if 'text' not in dataset.column_names:raise ValueError('dataset requires text column')
        config=SFTConfig(output_dir=str(output),max_steps=args.steps,per_device_train_batch_size=1,
                         max_length=128,use_cpu=args.device=='cpu',bf16=False,fp16=False,
                         gradient_checkpointing=False,save_strategy='no',report_to='none',
                         optim='sgd',learning_rate=1e-4,dataset_text_field='text')
        trainer=SFTTrainer(model=model,args=config,train_dataset=dataset,processing_class=tokenizer)
        trainer.train()
        if trainer.state.global_step!=args.steps:raise RuntimeError('trainer did not execute requested steps')
        for parameter in model.parameters():check_tensor_device(parameter,selected)
        print('Completed original SFTTrainer steps:',trainer.state.global_step)
if __name__=='__main__':main()
