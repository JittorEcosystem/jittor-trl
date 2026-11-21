"""Exercise the official pairwise judge API against an actual native vLLM server.

This is CPU client integration, not Jittor GPU inference or judge-quality proof.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from importlib import metadata
from upstream_inventory import check

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--backend',choices=('torch','jittor'),required=True)
    p.add_argument('--endpoint',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.backend=='jittor':
        import torch,jittor_trl,jittor_deepspeed
        jittor_trl.arm();jittor_deepspeed.arm()
    from _runtime import runtime_context
    with runtime_context(a.backend,'cpu') as (_,device,identity):
        import requests
        from trl.experimental.judges import OpenAIPairwiseJudge
        prompts=['What is two plus three? Answer briefly.','What is the capital of France? Answer briefly.']
        reference=['Five.','Paris.'];generated=[]
        for prompt in prompts:
            response=requests.post(a.endpoint+'/v1/chat/completions',json=dict(model='qwen3-local-judge',
                messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=32),timeout=120)
            response.raise_for_status();value=response.json()['choices'][0]['message']['content']
            if not value or not value.strip():raise RuntimeError('empty actual model generation')
            generated.append(value)
        previous={k:os.environ.get(k) for k in ('OPENAI_BASE_URL','OPENAI_API_KEY')}
        try:
            os.environ['OPENAI_BASE_URL']=a.endpoint+'/v1';os.environ['OPENAI_API_KEY']='local-service-placeholder'
            judge=OpenAIPairwiseJudge('qwen3-local-judge')
            pairs=[[r,g] for r,g in zip(reference,generated)]
            winners=judge.judge(prompts,pairs,shuffle_order=False)
        finally:
            for key,value in previous.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value
        if len(winners)!=2 or any(x not in (0,1) for x in winners):raise RuntimeError('invalid judge protocol result')
        lock,_=check();source='examples/scripts/evals/judge_tldr.py'
        result=dict(kind='judge-api',status='passed',device='cpu',identity=identity,source=source,
            source_sha256=lock['files'][source],upstream_commit=lock['commit'],
            judge_class=type(judge).__module__+'.'+type(judge).__qualname__,
            client_versions={name:metadata.version(name) for name in ('openai','httpx','jiter')},
            prompts=prompts,pairs=pairs,winners=winners,model_win_rate=sum(x==1 for x in winners)/len(winners),
            service='explicit native vLLM OpenAI service; no Jittor GPU inference claim',
            harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
