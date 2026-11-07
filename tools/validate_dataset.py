"""Run the original UltraFeedback transformation on an offline boundary fixture.

This is CPU data preparation, not evidence of CUDA tensor execution.
"""
import argparse
import hashlib
import json
from pathlib import Path
import runpy
from importlib import metadata
from upstream_inventory import ROOT, check


def transform():
    lock,_=check()
    source='examples/datasets/ultrafeedback.py'
    namespace=runpy.run_path(str(ROOT/'upstream/trl'/source),run_name='trl_dataset_fixture')
    from datasets import Dataset
    target='gpt-3.5-turbo'
    rows=[]
    for i in range(20):
        rows.append(dict(instruction='Question '+str(i),models=[target,'other'],source='fixture',
            completions=[dict(response='Answer '+str(i),annotations={'helpfulness':{'Rating':str(i%10+1)}}),
                         dict(response='Distractor',annotations={'helpfulness':{'Rating':'1'}})],
            correct_answers=[],incorrect_answers=[]))
    data=Dataset.from_list(rows)
    selected=data.filter(lambda x:target in x['models'])
    result=selected.map(namespace['to_unpaired_preference'],remove_columns=data.column_names,
        fn_kwargs=dict(model_name=target,aspect='helpfulness'))
    for i,row in enumerate(result):
        assert row==dict(prompt=[dict(role='user',content='Question '+str(i))],
                        completion=[dict(role='assistant',content='Answer '+str(i))],label=i%10+1>=5)
    split=result.train_test_split(test_size=0.05,seed=42)
    assert len(split['train'])==19 and len(split['test'])==1
    payload={k:v.to_list() for k,v in split.items()}
    return dict(kind='data-preparation',status='passed',source=source,source_sha256=lock['files'][source],
        upstream_commit=lock['commit'],device='cpu',accelerator_applicability='No tensor operations in selected data transformation',
        versions={p:metadata.version(p) for p in ('datasets','transformers','trl')},
        rows=20,negative_labels=8,positive_labels=12,payload=payload)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--backend',choices=('torch','jittor'),required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if a.backend=='jittor':
        import torch,jittor_trl,jittor_deepspeed
        jittor_trl.arm();jittor_deepspeed.arm()
    from _runtime import runtime_context
    with runtime_context(a.backend,'cpu') as (_,device,identity):
        result=transform();result['identity']=identity
    result['harness_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result['payload_sha256']=hashlib.sha256(json.dumps(result['payload'],sort_keys=True).encode()).hexdigest()
    a.output.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
