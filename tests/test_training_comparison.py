import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from compare_training import compare


def fixture_pair(tmp_path):
    paths=[]
    for backend in ('torch','jittor'):
        path=tmp_path/backend;path.mkdir();paths.append(path)
        np.savez(path/'arrays.npz', **{'initial/policy/w':np.array([1.],dtype='float32'),
            'step/0/gradients/w':np.array([0.1],dtype='float32'),
            'loss/0':np.array([1.],dtype='float32'),
            'step/1/parameters/w':np.array([0.9],dtype='float32'),
            'step/1/optimizer/w/momentum_buffer':np.array([0.1],dtype='float32')})
        (path/'metadata.json').write_text('{}')
        report=dict(status='complete',algorithm='test',trainer_class='test.Fixture',steps=1,scope='fixture',initial_sha256='initial',
            harness_sha256='harness',training_arguments={},forward_calls={'policy':1},physical_checks=1,
            parameter_names={'policy':['w']},buffer_names={'policy':[]},
            identity=dict(backend=backend,hardware='fixture',device='cuda',upstream_commit='upstream',
                upstream_files_sha256={},versions={'trl':'0.29.1','torch':backend},fallback_before=0,fallback_after=0),
            arrays_sha256=hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest())
        (path/'result.json').write_text(json.dumps(report))
    return paths


def test_equal_trajectories(tmp_path):
    assert compare(*fixture_pair(tmp_path))['status']=='passed'


@pytest.mark.parametrize('kind',['missing','optimizer','initial','nonfinite'])
def test_invalid_array_evidence(tmp_path,kind):
    left,right=fixture_pair(tmp_path)
    with np.load(right/'arrays.npz') as z: arrays=dict(z)
    if kind=='missing':arrays.pop('step/1/parameters/w')
    elif kind=='optimizer':arrays['step/1/optimizer/w/momentum_buffer']+=1
    elif kind=='initial':arrays['initial/policy/w']+=1e-6
    else:arrays['step/1/parameters/w'][:]=np.nan
    np.savez(right/'arrays.npz',**arrays)
    report=json.loads((right/'result.json').read_text())
    report['arrays_sha256']=hashlib.sha256((right/'arrays.npz').read_bytes()).hexdigest()
    (right/'result.json').write_text(json.dumps(report))
    if kind in ('missing','nonfinite'):
        with pytest.raises(ValueError):compare(left,right)
    else:assert compare(left,right)['status']=='failed'


@pytest.mark.parametrize('field',['fallback_after','hardware','upstream_commit'])
def test_identity_mismatch(tmp_path,field):
    left,right=fixture_pair(tmp_path)
    report=json.loads((right/'result.json').read_text())
    report['identity'][field]=1
    (right/'result.json').write_text(json.dumps(report))
    with pytest.raises(ValueError):compare(left,right)


def test_missing_gradient_semantics(tmp_path):
    left,right=fixture_pair(tmp_path)
    (right/'metadata.json').write_text('{"gradient":null}')
    with pytest.raises(ValueError):compare(left,right)

@pytest.mark.parametrize('statistic_count',[1,2])
def test_only_declared_singleton_ppo_variance_can_be_nan(tmp_path,statistic_count):
    paths=fixture_pair(tmp_path)
    for path in paths:
        with np.load(path/'arrays.npz') as data:arrays=dict(data)
        arrays['metrics/1/val/ratio_var']=np.asarray(float('nan'))
        np.savez(path/'arrays.npz',**arrays)
        report=json.loads((path/'result.json').read_text())
        report.update(algorithm='ppo',training_arguments=dict(num_ppo_epochs=statistic_count,num_mini_batches=1,gradient_accumulation_steps=1))
        report['arrays_sha256']=hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest()
        (path/'result.json').write_text(json.dumps(report))
    if statistic_count==1:
        result=compare(*paths);assert result['status']=='passed'
        assert any('nonfinite_reason' in i for i in result['items'])
    else:
        with pytest.raises(ValueError):compare(*paths)

@pytest.mark.parametrize('mutation', ['trace', 'digest', 'count', 'source', 'helper'])
def test_environment_evidence_cannot_be_replaced_after_capture(tmp_path, mutation):
    paths = fixture_pair(tmp_path)
    for path in paths:
        trace = [{'reward': [1.0, -1.0], 'actions': [[10], [11]]}]
        (path/'environment-trajectories.json').write_text(json.dumps(trace))
        report = json.loads((path/'result.json').read_text())
        report.update(algorithm='openenv', environment_source_commit='source',
            environment_harness_sha256={'worker.py': 'helper'},
            environment_trajectory_sha256=hashlib.sha256(json.dumps(trace, sort_keys=True).encode()).hexdigest())
        (path/'result.json').write_text(json.dumps(report))
    assert compare(*paths)['status'] == 'passed'
    candidate = paths[1]
    report = json.loads((candidate/'result.json').read_text())
    if mutation == 'trace':
        (candidate/'environment-trajectories.json').write_text('[{"reward": [0.0, 0.0]}]')
    elif mutation == 'digest':
        report['environment_trajectory_sha256'] = 'different'
    elif mutation == 'count':
        # Even matching empty transcripts cannot certify a training step.
        for path in paths:
            r = json.loads((path/'result.json').read_text())
            r['environment_trajectory_sha256'] = hashlib.sha256(b'[]').hexdigest()
            (path/'environment-trajectories.json').write_text('[]')
            (path/'result.json').write_text(json.dumps(r))
        report['environment_trajectory_sha256'] = hashlib.sha256(b'[]').hexdigest()
    elif mutation == 'source':
        report['environment_source_commit'] = 'changed'
    else:
        report['environment_harness_sha256'] = {}
    (candidate/'result.json').write_text(json.dumps(report))
    with pytest.raises(ValueError, match='environment'):
        compare(*paths)


@pytest.mark.parametrize('missing', [
    'forward/policy/0/logits',
    'forward/policy/0/inputs/pixel_values',
    'input_gradients/0/pixel_values',
    'loss_inputs/0/pixel_values',
    None,
])
def test_multimodal_comparison_requires_trajectory_observations(tmp_path, missing):
    paths = fixture_pair(tmp_path)
    for path in paths:
        with np.load(path/'arrays.npz') as data:
            arrays = dict(data)
        for key in ('loss_inputs/0/pixel_values', 'forward/policy/0/inputs/pixel_values',
                    'forward/policy/0/logits', 'input_gradients/0/pixel_values'):
            if key != missing:
                arrays[key] = np.array([1.0], dtype=np.float32)
        if missing is None and path == paths[1]:
            arrays['loss_inputs/0/pixel_values'] += 1e-6
        np.savez(path/'arrays.npz', **arrays)
        report = json.loads((path/'result.json').read_text())
        report.update(algorithm='dpo_vlm', arrays_sha256=hashlib.sha256((path/'arrays.npz').read_bytes()).hexdigest())
        (path/'result.json').write_text(json.dumps(report))

    if missing is not None:
        with pytest.raises(ValueError, match='missing multimodal tensor'):
            compare(*paths)
    else:
        result = compare(*paths)
        changed, = (item for item in result['items'] if item['failed'])
        assert changed['key'] == 'loss_inputs/0/pixel_values'
        assert changed['exact'] and result['status'] == 'failed'
