"""Benchmark original TRL training utility operations, not a full training loop."""
import argparse,json
from _runtime import runtime_context,synchronize,check_tensor_device,outside_output
from _measure import measure

def make_step(torch,selected,args):
    from trl.trainer.utils import selective_log_softmax,entropy_from_logits,pad
    if args.task=='pad':
        inputs=[torch.randn(args.sequence_length-i%4,device=selected) for i in range(args.batch_size)]
        operation=lambda:pad(inputs,padding_value=0,padding_side='right')
    else:
        logits=torch.randn(args.batch_size,args.sequence_length,args.vocab_size,device=selected)
        index=torch.randint(0,args.vocab_size,(args.batch_size,args.sequence_length),device=selected)
        operation=(lambda:selective_log_softmax(logits,index)) if args.task=='log-probs' else (lambda:entropy_from_logits(logits))
    def step():
        result=operation();check_tensor_device(result,selected);return result
    return step

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=['jittor','torch'],required=True)
    p.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    p.add_argument('--task',choices=['log-probs','entropy','pad'],default='log-probs')
    p.add_argument('--batch-size',type=int,default=2);p.add_argument('--sequence-length',type=int,default=128)
    p.add_argument('--vocab-size',type=int,default=4096);p.add_argument('--warmup',type=int,default=3)
    p.add_argument('--iterations',type=int,default=10);p.add_argument('--seed',type=int,default=7)
    p.add_argument('--output',required=True);args=p.parse_args()
    if min(args.batch_size,args.sequence_length,args.vocab_size,args.iterations)<1 or args.warmup<0 or args.sequence_length<4:p.error('positive sizes/iterations, sequence >=4, warmup >=0 required')
    output=outside_output(args.output);record=dict(configuration=vars(args),status='running',scope='Forward-only original TRL utility; not SFT/DPO/GRPO training or model throughput')
    try:
        with runtime_context(args.backend,args.device) as (torch,selected,identity):
            record['runtime']=identity;torch.manual_seed(args.seed)
            with torch.no_grad():
                step=make_step(torch,selected,args)
                result=measure(step,lambda:synchronize(torch,args.device),args.warmup,args.iterations)
            result['positions_per_second']=args.batch_size*args.sequence_length*args.iterations/result['total_seconds']
            record['measurement_result']=result
        record['status']='completed'
    except Exception as error:
        record.update(status='failed',error=type(error).__name__+': '+str(error));record.pop('measurement_result',None);raise
    finally:
        with output.open('x') as f:f.write(json.dumps(record,indent=2)+'\n')
if __name__=='__main__':main()
