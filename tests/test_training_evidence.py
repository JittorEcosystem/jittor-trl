"""Negative contracts for the separately scoped API evidence importer."""
import copy
import hashlib
import json
import sys
from pathlib import Path
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import training_evidence as te
import support_matrix as sm
import validation_report as vr

def evidence():
    config=json.loads((ROOT/'compatibility.json').read_text())
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    identity=dict(backend='jittor',device='cuda',hardware='test-only CUDA fixture',
        framework_source_commit=config['framework_source']['commit'],upstream_commit=lock['commit'],
        upstream_files_sha256={p:h for p,h in lock['files'].items() if p.startswith('trl/')},
        runtime_files_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')},
        versions={config['upstream']['package']:config['upstream']['default_version'],**config['companions']},
        fallback_before=0,fallback_after=0)
    candidate=dict(status='complete',algorithm='sft',trainer_class='trl.trainer.sft_trainer.SFTTrainer',steps=3,identity=identity,physical_checks=12,
        harness_sha256=hashlib.sha256((ROOT/'tools/training_parity.py').read_bytes()).hexdigest(),
        initial_sha256='fixture',parameter_names={'policy':['weight']},buffer_names={'policy':[]},
        training_arguments={'dtype':'float32'},scope='unit fixture only',forward_calls={'policy':3})
    reference=copy.deepcopy(candidate);reference['identity']['backend']='torch'
    comparison=dict(status='passed',algorithm='sft',steps=3,failed_elements=0,atol=1e-5,rtol=1e-4,
        tensor_count=1,elements=1,items=[dict(key='fixture',elements=1,failed=0,max_abs=0)],max_abs=0)
    return dict(kind='trainer-api-trajectory',task=te.TASKS['sft'],candidate=candidate,
        reference=reference,comparison=comparison,limitations='Synthetic host-test fixture only'),config,lock

def test_api_protocol_is_explicit_and_scoped():
    record,config,lock=evidence();te.validate(record,config,lock)
    case=dict(id='official:example:'+record['task'],official_paths=[],backends={d:{'status':'unverified'} for d in sm.DEVICES})
    case['backends']['cuda']=dict(status='api_bounded_pass',run_id='api',hardware=record['candidate']['identity']['hardware'])
    sm.validate({'cases':[case]},dict(official_runs={},training_runs={'api':record}),lock)
    assert vr.status([case],'cuda',False)=='部分验证'
    assert vr.status([case],'ascend',False)=='未验证'
    with pytest.raises(ValueError):sm.validate({'cases':[case]},dict(official_runs={'api':record}),lock)

@pytest.mark.parametrize('failure',['backend','device','hardware','source','fallback','harness','steps','tolerance','items','task','initial','scope','runtime','status','trainer'])
def test_api_protocol_rejects_incomplete_or_mismatched_evidence(failure):
    record,config,lock=evidence();c=record['candidate'];i=c['identity'];comparison=record['comparison']
    if failure=='backend':i['backend']='torch'
    elif failure=='device':i['device']='cpu'
    elif failure=='hardware':i['hardware']='different device'
    elif failure=='source':i['framework_source_commit']='wrong'
    elif failure=='fallback':i['fallback_after']=1
    elif failure=='harness':c['harness_sha256']='wrong'
    elif failure=='steps':c['steps']=1
    elif failure=='tolerance':comparison['atol']=1
    elif failure=='items':comparison['items']=[]
    elif failure=='task':record['task']=te.TASKS['dpo']
    elif failure=='initial':c['initial_sha256']='different'
    elif failure=='scope':c['scope']='different configuration'
    elif failure=='runtime':i['runtime_files_sha256']={}
    elif failure=='status':c['status']='failed'
    elif failure=='trainer':c['trainer_class']='trl.trainer.grpo_trainer.GRPOTrainer'
    with pytest.raises(ValueError):te.validate(record,config,lock)


@pytest.mark.parametrize('mutation', ['missing', 'empty', 'drift', 'duplicate'])
def test_import_rejects_incomplete_multimodal_trajectory(mutation):
    record, config, lock = evidence()
    record['task'] = te.TASKS['dpo_vlm']
    for side in ('reference', 'candidate'):
        record[side].update(algorithm='dpo_vlm', trainer_class='trl.trainer.dpo_trainer.DPOTrainer',
                            harness_sha256=hashlib.sha256(te.harness('dpo_vlm').read_bytes()).hexdigest())
    comparison = record['comparison']
    comparison['algorithm'] = 'dpo_vlm'
    keys = []
    for step in range(3):
        keys.extend((f'loss_inputs/{step}/pixel_values', f'forward/policy/{step}/inputs/pixel_values',
                     f'forward/policy/{step}/logits', f'input_gradients/{step}/pixel_values'))
    comparison['items'] = [dict(key=key, elements=1, failed=0, max_abs=0) for key in keys]
    comparison['tensor_count'] = comparison['elements'] = len(keys)
    te.validate(record, config, lock)

    if mutation == 'missing':
        comparison['items'][3]['key'] = 'unrelated'
    elif mutation == 'empty':
        comparison['items'][3]['elements'] = 0
        comparison['elements'] -= 1
    elif mutation == 'drift':
        comparison['items'][0]['max_abs'] = 1e-7
    else:
        comparison['items'][3]['key'] = comparison['items'][0]['key']
    with pytest.raises(ValueError, match={'missing': 'missing multimodal tensor',
                                         'empty': 'missing multimodal tensor',
                                         'drift': 'trainer loss inputs differ',
                                         'duplicate': 'duplicate tensor evidence'}[mutation]):
        te.validate(record, config, lock)
