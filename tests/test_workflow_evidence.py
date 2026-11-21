"""CPU data evidence must not be promoted into accelerator acceptance."""
import copy
import hashlib
import json
import pytest
from test_training_evidence import evidence, ROOT
import workflow_evidence as we
import support_matrix as sm

def fixture():
    seed,config,lock=evidence()
    rows=[dict(prompt=[dict(role='user',content='Question '+str(i))],
               completion=[dict(role='assistant',content='Answer '+str(i))],label=i%10+1>=5) for i in range(20)]
    payload={'train':rows[:19],'test':rows[19:]}
    candidate=dict(kind='data-preparation',status='passed',source='examples/datasets/ultrafeedback.py',
        source_sha256=lock['files']['examples/datasets/ultrafeedback.py'],device='cpu',rows=20,negative_labels=8,positive_labels=12,
        payload=payload,payload_sha256=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest(),
        harness_sha256=hashlib.sha256((ROOT/'tools/validate_dataset.py').read_bytes()).hexdigest(),identity=seed['candidate']['identity'])
    candidate['identity']['device']='cpu'
    reference=copy.deepcopy(candidate);reference['identity']['backend']='torch'
    return dict(kind='dataset-transform-pair',task=candidate['source'],candidate=candidate,reference=reference,limitations='host fixture only'),config,lock

def test_cpu_protocol_cannot_grant_cuda_acceptance():
    record,config,lock=fixture();we.validate(record,config,lock)
    case=dict(id='official:example:'+record['task'],official_paths=[],backends={d:{'status':'unverified'} for d in sm.DEVICES})
    case['backends']['cuda']=dict(status='workflow_bounded_pass',run_id='data',hardware=record['candidate']['identity']['hardware'])
    with pytest.raises(ValueError,match='hardware differs'):
        sm.validate({'cases':[case]},dict(official_runs={},workflow_runs={'data':record}),lock)

@pytest.mark.parametrize('failure',['source','device','digest','boundary','split','backend','framework','fallback'])
def test_reject_mismatched_data(failure):
    record,config,lock=fixture();c=record['candidate'];i=c['identity']
    if failure=='source':c['source_sha256']='bad'
    elif failure=='device':i['device']='cuda'
    elif failure=='digest':c['payload_sha256']='bad'
    elif failure=='boundary':c['positive_labels']=13
    elif failure=='split':c['payload']['test']=[]
    elif failure=='backend':i['backend']='torch'
    elif failure=='framework':i['framework_source_commit']='bad'
    elif failure=='fallback':i['fallback_after']=1
    with pytest.raises(ValueError):we.validate(record,config,lock)

def judge_fixture():
    seed,config,lock=evidence();source='examples/scripts/evals/judge_tldr.py'
    candidate=dict(kind='judge-api',status='passed',source=source,source_sha256=lock['files'][source],device='cpu',
        harness_sha256=hashlib.sha256((ROOT/'tools/validate_judge.py').read_bytes()).hexdigest(),identity=seed['candidate']['identity'],
        judge_class='trl.experimental.judges.OpenAIPairwiseJudge',prompts=['q1','q2'],pairs=[['a','b'],['c','d']],
        winners=[0,1],model_win_rate=.5,service='host-test fixture',client_versions={'openai':'1.109.1'})
    candidate['identity']['device']='cpu';reference=copy.deepcopy(candidate);reference['identity']['backend']='torch'
    return dict(kind='judge-api-pair',task=source,candidate=candidate,reference=reference,limitations='host-test fixture'),config,lock

def test_judge_protocol_accepts_only_matching_cpu_client_runs():
    record,config,lock=judge_fixture();we.validate(record,config,lock)

@pytest.mark.parametrize('failure',['winner','aggregate','source','harness','pairs','device','fallback','class','service'])
def test_judge_protocol_rejects_false_claims(failure):
    record,config,lock=judge_fixture();c=record['candidate']
    if failure=='winner':c['winners']=[-1,1]
    elif failure=='aggregate':c['model_win_rate']=1.
    elif failure=='source':c['source_sha256']='wrong'
    elif failure=='harness':c['harness_sha256']='wrong'
    elif failure=='pairs':c['pairs'][0][0]=''
    elif failure=='device':c['identity']['device']='cuda'
    elif failure=='fallback':c['identity']['fallback_after']=1
    elif failure=='class':c['judge_class']='custom.OpenAIPairwiseJudge'
    elif failure=='service':c['service']='different backend'
    with pytest.raises(ValueError):we.validate(record,config,lock)
