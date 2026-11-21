"""Negative gates for source integrity, evidence and synchronized measurement."""
from contextlib import contextmanager
import copy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import _measure
import _runtime
import upstream_inventory
import run_upstream_tests
import support_matrix


def test_snapshot_and_catalog_are_current():
    lock,catalog=upstream_inventory.check()
    assert lock['files'] and catalog['entries']
    for nodes in json.loads((ROOT/'support/upstream-suites.json').read_text())['suites'].values():
        run_upstream_tests.select_nodes(lock,'smoke',nodes)


def test_changed_official_bytes_are_rejected(tmp_path,monkeypatch):
    upstream=tmp_path/'upstream';snapshot=upstream/'fake';snapshot.mkdir(parents=True)
    (snapshot/'test.py').write_text('modified')
    (upstream/'lock.json').write_text(json.dumps({'snapshot':'fake','files':{'test.py':hashlib.sha256(b'original').hexdigest()}}))
    monkeypatch.setattr(upstream_inventory,'ROOT',tmp_path)
    with pytest.raises(ValueError,match='snapshot bytes'):
        upstream_inventory.check()


def test_static_registry_discovery_does_not_execute_upstream(tmp_path):
    path=tmp_path/'trl/trainer.py';path.parent.mkdir()
    path.write_text('class AlphaTrainer: pass\nclass AlphaConfig: pass\nraise RuntimeError("must not execute")\n')
    catalog=upstream_inventory.derive(tmp_path,{'repository':'https://example.invalid/lib','commit':'a'*40,'files':{'trl/trainer.py':'unused'}})
    assert {row['name'] for row in catalog['entries']}=={'AlphaTrainer','AlphaConfig'}


def test_backend_identity_rejects_native_oracle_as_candidate():
    class Var:pass
    class Tensor:pass
    native=SimpleNamespace(Tensor=Tensor)
    candidate=SimpleNamespace(Tensor=type('Candidate',(Var,),{}))
    jt=SimpleNamespace(Var=Var)
    with pytest.raises(RuntimeError):_runtime.require_identity(native,'jittor',jt)
    with pytest.raises(RuntimeError):_runtime.require_identity(candidate,'torch',jt)
    _runtime.require_identity(candidate,'jittor',jt)
    _runtime.require_identity(native,'torch',None)


def test_jittor_cpu_measurement_flushes_lazy_work(monkeypatch):
    events=[]
    class Var:pass
    jt=SimpleNamespace(Var=Var,sync_all=lambda:events.append('flush'))
    monkeypatch.setitem(sys.modules,'jittor',jt)
    _runtime.synchronize(SimpleNamespace(Tensor=Var),'cpu')
    assert events==['flush']


def test_measurement_counts_warmup_and_waits_after_each_step(monkeypatch):
    events=[];clock=iter([0.,2.,4.,7.])
    monkeypatch.setattr(_measure.time,'perf_counter',lambda:next(clock))
    result=_measure.measure(lambda:events.append('step'),lambda:events.append('sync'),1,2)
    assert result['latency_seconds']==[2.,3.] and result['total_seconds']==5.
    assert events==['step','sync','sync','step','sync','sync','step','sync']
    with pytest.raises(ValueError):_measure.measure(lambda:None,lambda:None,0,0)


def test_runtime_context_sets_device_and_rejects_fallback(monkeypatch):
    events=[];counts=iter([0,1])
    class Var:pass
    @contextmanager
    def scope(**kwargs):
        events.append(kwargs)
        yield
        events.append('closed')
    jt=SimpleNamespace(Var=Var,runtime=SimpleNamespace(scope=scope),sync_all=lambda:None,
                       core=SimpleNamespace(backend_fallback_count=lambda:next(counts)))
    torch=SimpleNamespace(Tensor=Var)
    monkeypatch.setitem(sys.modules,'jittor',jt);monkeypatch.setitem(sys.modules,'torch',torch)
    monkeypatch.setattr(_runtime,'prepare',lambda *args:(torch,'cpu',{}))
    with pytest.raises(RuntimeError,match='fallback occurred'):
        with _runtime.runtime_context('jittor','cpu'):pass
    assert events[0]=={'use_cuda':0,'backend_fallback':'error'}


def test_unimplemented_device_is_rejected_before_import():
    with pytest.raises(ValueError,match='CPU/CUDA'):
        with _runtime.runtime_context('jittor','rocm'):pass


def passing_record():
    config=json.loads((ROOT/'compatibility.json').read_text())
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    case=next(row for row in json.loads((ROOT/'support/scope.json').read_text())['upstream_features'] if row['id']=='official:test:tests/test_utils.py')
    node=case['official_paths'][0]+'::TestPad::test_example'
    record=dict(evidence_scope='node-device-verified',node_devices={node:'cpu'},backend='jittor',device='cpu',upstream_commit=lock['commit'],exit_code=0,
                placement_scope=support_matrix.PAD_SCOPE,
                node_observations={node:[dict(kind=kind,device='cpu',physical_location='cpu',dispatch_backend='cpu') for kind in ('tensor','pad_input','pad_output')]},
                collection_errors=[],fallback_before=0,fallback_after=0,collected=[node],
                versions={config['package']:config['version'],'jittor':config['framework_source']['version'],'jittor-compat':config['framework_source']['version']},tensor_device='cpu',hardware='test CPU',
                runtime_files_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')},
                framework_source_commit=config['framework_source']['commit'],
                upstream_files_sha256={p:h for p,h in lock['files'].items() if p.startswith('trl/')},
                reports=[dict(nodeid=node,when=stage,outcome='passed',wasxfail=None) for stage in ('setup','call','teardown')])
    record['versions'].update({config['upstream']['package']:config['upstream']['default_version'],**config['companions']})
    return record,case,lock


@pytest.mark.parametrize('fault',['skip','xfail','teardown','collect-only','fallback','device','source','version'])
def test_incomplete_or_foreign_evidence_cannot_grant_support(fault):
    record,case,lock=passing_record()
    if fault=='skip':record['reports'][1]['outcome']='skipped'
    elif fault=='xfail':record['reports'][1]['wasxfail']='expected'
    elif fault=='teardown':record['reports'][2]['outcome']='failed'
    elif fault=='collect-only':record['reports']=[]
    elif fault=='fallback':record['fallback_after']=1
    elif fault=='device':record['device']='cuda'
    elif fault=='source':record['upstream_commit']='b'*40
    elif fault=='version':record['versions']={}
    with pytest.raises(ValueError):support_matrix.validate_evidence(record,case,'cpu',lock)


def test_complete_evidence_is_bounded_to_executed_nodes():
    record,case,lock=passing_record()
    assert support_matrix.validate_evidence(record,case,'cpu',lock)==record['collected']

@pytest.mark.parametrize('fault',['no_scope','no_events','missing_kind','wrong_location','wrong_dispatch'])
def test_physical_pad_observations_are_required(fault):
    record,case,lock=passing_record()
    events=record['node_observations'][record['collected'][0]]
    if fault=='no_scope':record.pop('placement_scope')
    elif fault=='no_events':events.clear()
    elif fault=='missing_kind':events.pop()
    elif fault=='wrong_location':events[0]['physical_location']='device'
    else:events[0]['dispatch_backend']='cuda'
    with pytest.raises(ValueError):support_matrix.validate_evidence(record,case,'cpu',lock)

def test_pad_placement_protocol_cannot_claim_an_unimplemented_backend():
    record,case,lock=passing_record()
    record['device']='rocm'
    with pytest.raises(ValueError,match='only CPU, CUDA and Ascend'):
        support_matrix.validate_evidence(record,case,'rocm',lock)

def test_repository_evidence_redacts_path_and_preserves_raw_digest():
    record,case,lock=passing_record()
    record['torch_file']='/home/example/private/site-packages/torch/__init__.py'
    raw=json.dumps(record).encode()
    result=support_matrix.repository_evidence(record,raw)
    assert result['torch_file']=='<local path redacted>'
    assert result['torch_file_redacted'] is True
    assert result['raw_sha256']==hashlib.sha256(raw).hexdigest()
    assert '/home/example/private' not in json.dumps(result)
    assert record['torch_file'].startswith('/home/example/private')
    assert support_matrix.validate_evidence(result,case,'cpu',lock)==record['collected']


def test_nested_training_paths_are_redacted_without_mutating_evidence():
    record={'candidate':{'identity':{'torch_file':'/private/torch/__init__.py'},
                         'training_arguments':{'output_dir':'/private/output'}},
            'history':[{'raw_sha256':'retained-original-digest','torch_file':'/private/old.py'}]}
    raw=json.dumps(record).encode()
    result=support_matrix.repository_evidence(record,raw)
    assert '/private/' not in json.dumps(result)
    assert result['history'][0]['raw_sha256']=='retained-original-digest'
    assert result['raw_sha256']==hashlib.sha256(raw).hexdigest()
    assert record['candidate']['training_arguments']['output_dir']=='/private/output'


def test_result_paths_cannot_overwrite_or_pollute_checkout(tmp_path):
    path=tmp_path/'result.json';path.write_text('{}')
    with pytest.raises(FileExistsError):_runtime.outside_output(path)
    with pytest.raises(ValueError):_runtime.outside_output(ROOT/'result.json')


def test_unknown_official_path_is_rejected():
    lock=json.loads((ROOT/'upstream/lock.json').read_text())
    with pytest.raises(ValueError):run_upstream_tests.select_nodes(lock,'smoke',['../tests/test_contracts.py'])


def test_lazy_results_survive_until_synchronization():
    import weakref
    refs=[]
    class Lazy:pass
    def step():
        result=Lazy();refs.append(weakref.ref(result));return result
    def sync():
        if refs and len(refs)>seen[0]:
            assert refs[-1]() is not None
            seen[0]=len(refs)
    seen=[0]
    _measure.measure(step,sync,2,3)
    assert seen==[5] and all(ref() is None for ref in refs)

@pytest.mark.parametrize('outcome,xfail',[('skipped',None),('passed','expected'),('failed',None)])
def test_runner_rejects_all_skip_or_xfail(outcome,xfail):
    assert not run_upstream_tests.has_passing_call([dict(when='setup',outcome='passed'),dict(when='call',outcome=outcome,wasxfail=xfail)])


def test_missing_teardown_cannot_grant_support():
    record,case,lock=passing_record();record['reports'].pop()
    with pytest.raises(ValueError,match='teardown'):
        support_matrix.validate_evidence(record,case,'cpu',lock)

@pytest.mark.parametrize('fault',['placement','hardware','core-version','runtime-hash'])
def test_device_source_and_framework_identity_are_bound(fault):
    record,case,lock=passing_record()
    if fault=='placement':record['tensor_device']='cuda:0'
    elif fault=='hardware':record['hardware']=''
    elif fault=='core-version':record['versions']['jittor']='wrong'
    elif fault=='runtime-hash':record['runtime_files_sha256']={}
    with pytest.raises(ValueError):support_matrix.validate_evidence(record,case,'cpu',lock)


def test_official_capabilities_refresh_without_promoting_or_erasing():
    import feature_inventory
    _,catalog=upstream_inventory.check()
    scope=json.loads((ROOT/'support/scope.json').read_text())
    fresh=feature_inventory.refresh(scope,catalog)
    assert fresh==scope and len(fresh['upstream_features'])==len(feature_inventory.discover(catalog))
    row=fresh['upstream_features'][0]
    row['limitations']='Explicitly reviewed limitation'
    row['backends']['cpu']={'status':'bounded_pass','run_id':'keep-me'}
    updated=feature_inventory.refresh(fresh,catalog)
    assert updated['upstream_features'][0]['backends']['cpu']['run_id']=='keep-me'
    assert updated['upstream_features'][0]['limitations']==row['limitations']
    fresh['upstream_features'].pop()
    restored=feature_inventory.refresh(fresh,catalog)
    assert all(c['status']=='unverified' for c in restored['upstream_features'][-1]['backends'].values())
    assert restored!=fresh


def test_disappearing_capability_needs_explicit_review():
    import feature_inventory
    _,catalog=upstream_inventory.check()
    scope=json.loads((ROOT/'support/scope.json').read_text())
    scope['upstream_features'].append(dict(id='upstream:removed'))
    with pytest.raises(ValueError,match='disappeared'):
        feature_inventory.refresh(scope,catalog)


def test_official_capability_claim_uses_existing_evidence_gate():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,_=upstream_inventory.check()
    scope['upstream_features'][0]['backends']['cpu']={'status':'bounded_pass','run_id':'invented'}
    with pytest.raises(ValueError,match='execution record'):
        support_matrix.validate(scope,results,lock)


def test_generated_matrix_displays_capability_limitations():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,catalog=upstream_inventory.check()
    next(row for row in scope['upstream_features'] if row['group']=='examples')['limitations']='requires explicit review'
    for english in (False,True):
        assert 'requires explicit review' in support_matrix.validation_report.render(scope,results,lock,english)


@pytest.mark.parametrize('field',['sources','discovery_ids'])
def test_accepted_capability_source_changes_require_evidence_review(field):
    import feature_inventory
    _,catalog=upstream_inventory.check()
    scope=json.loads((ROOT/'support/scope.json').read_text())
    row=scope['upstream_features'][0]
    row['backends']['cpu']={'status':'bounded_pass','run_id':'existing'}
    row[field]=['previous source identity']
    with pytest.raises(ValueError,match='Accepted capability sources changed'):
        feature_inventory.refresh(scope,catalog)


@pytest.mark.parametrize('status',['unsupported','partial','supported','invented'])
def test_unknown_capability_status_cannot_render_as_unverified(status):
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,_=upstream_inventory.check()
    scope['upstream_features'][0]['backends']['cpu']={'status':status}
    with pytest.raises(ValueError,match='invalid support status'):
        support_matrix.validate(scope,results,lock)

@pytest.mark.parametrize('fault',['source','version','companion'])
def test_installed_upstream_identity_is_bound(fault):
    record,case,lock=passing_record()
    if fault=='source':record['upstream_files_sha256']={}
    elif fault=='version':record['versions']['trl']='0.21.0'
    else:record['versions']['transformers']='5.9.0'
    with pytest.raises(ValueError):support_matrix.validate_evidence(record,case,'cpu',lock)


def test_parent_probe_cannot_grant_official_device_support():
    record,case,lock=passing_record()
    record['evidence_scope']='host-execution'
    with pytest.raises(ValueError,match='dedicated placement harness'):
        support_matrix.validate_evidence(record,case,'cpu',lock)


def test_missing_node_placement_cannot_grant_support():
    record,case,lock=passing_record();record['node_devices']={}
    with pytest.raises(ValueError,match='placement'):
        support_matrix.validate_evidence(record,case,'cpu',lock)


def test_cuda_cannot_be_backed_by_hip_build():
    jt=SimpleNamespace(capability=SimpleNamespace(accelerator=lambda name:SimpleNamespace(evidence={'build_backend':'rocm'})))
    with pytest.raises(RuntimeError,match='native CUDA build'):
        _runtime.require_platform('jittor','cuda',jt)


def test_payload_inventory_includes_extra_native_and_data_files(tmp_path):
    package=tmp_path/'trl';package.mkdir()
    (package/'__init__.py').write_text('')
    before=_runtime.payload_hashes(package)
    (package/'extra.so').write_bytes(b'extra');(package/'config.json').write_text('{}')
    after=_runtime.payload_hashes(package)
    assert set(after)-set(before)=={'trl/extra.so','trl/config.json'}
    (package/'ghost.pyc').write_bytes(b'bytecode')
    with pytest.raises(RuntimeError,match='sourceless'):_runtime.payload_hashes(package)


@pytest.mark.parametrize('english',[False,True])
def test_matrix_starts_with_tests_and_defines_acceptance_depth(english):
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,catalog=upstream_inventory.check()
    text=support_matrix.render(scope,results,lock,catalog,english)
    suffix='.en' if english else ''
    label='[Unit tests](testing.en.md)' if english else '[单测](testing.md)'
    assert '## ' not in text and 'L2' not in text
    assert text.count('| '+label+' |')==1
    assert 'testing'+suffix+'.md#acceptance-criteria' in text
    assert '/tests/test_utils.py)' not in text
    assert text.index(label)<text.index('/examples/scripts/sft_gemma3.py)')
    criteria=(ROOT/('docs/testing'+suffix+'.md')).read_text()
    for required in ('L1','L2','L3','L4','atol/rtol','NaN/Inf','bounded_pass','fallback'):
        assert required in criteria


def test_support_targets_exclude_internal_symbols_and_nonrunnable_examples():
    import feature_inventory
    entries=[dict(id=k,kind=k,source='trl/internal.py') for k in ('function','trainer','config','documentation')]
    entries += [dict(id='helper',kind='example',source='examples/helper.py',runnable=False),
                dict(id='yaml',kind='example',source='examples/config.yaml',runnable=False),
                dict(id='a',kind='example',source='examples/a/run.py',runnable=True),
                dict(id='b',kind='example',source='examples/b/run.py',runnable=True),
                dict(id='test',kind='test_module',source='tests/test_utils.py')]
    rows=feature_inventory.discover({'entries':entries})
    assert len(rows)==3 and len({row['id'] for row in rows})==3
    assert {row['sources'][0] for row in rows}=={'examples/a/run.py','examples/b/run.py','tests/test_utils.py'}


def test_only_explicit_script_entries_are_discovered_as_runnable(tmp_path):
    root=tmp_path/'examples';root.mkdir()
    (root/'run.py').write_text('if __name__ == "__main__":\n    print("run")\n')
    (root/'helper.py').write_text('def main():\n    pass\n')
    (root/'train.py').write_text('trainer.train()\n')
    catalog=upstream_inventory.derive(tmp_path,{'repository':'https://example.invalid','commit':'a'*40,'files':{'examples/run.py':'unused','examples/helper.py':'unused','examples/train.py':'unused'}})
    flags={entry['source']:entry['runnable'] for entry in catalog['entries']}
    assert flags=={'examples/run.py':True,'examples/helper.py':False,'examples/train.py':True}


def test_utils_has_one_official_target_without_duplicate_contract_rows():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    assert scope['cases']==[]
    utils=[row for row in scope['upstream_features'] if row['sources']==['tests/test_utils.py']]
    assert len(utils)==1 and utils[0]['official_paths']==['tests/test_utils.py']
    targets={row['sources'][0] for row in scope['upstream_features']}
    assert {'trl/scripts/sft.py','trl/scripts/dpo.py'} <= targets
    assert not {'examples/scripts/sft.py','examples/scripts/dpo.py'} & targets


@pytest.mark.parametrize('english',[False,True])
def test_test_summary_does_not_promote_bounded_nodes(english):
    import copy
    import feature_inventory
    scope=json.loads((ROOT/'support/scope.json').read_text())
    lock,_=upstream_inventory.check()
    label='[Unit tests](testing.en.md)' if english else '[单测](testing.md)'
    text='\n'.join(feature_inventory.sections(scope,lock,english))
    assert ('[Unverified]' if english else '[未验证]') in text
    assert 'validation'+('.en' if english else '')+'.md#unit-tests' in text
    scope=copy.deepcopy(scope)
    for row in scope['upstream_features']:
        if row['group']=='tests':row['backends']['cuda']['status']='bounded_pass'
    text='\n'.join(feature_inventory.sections(scope,lock,english))
    assert ('[Partially verified]' if english else '[部分验证]') in text


def test_examples_group_tasks_without_losing_script_variants():
    import feature_inventory
    scope=json.loads((ROOT/'support/scope.json').read_text())
    rows=[row for row in scope['upstream_features'] if row['group']=='examples']
    groups=dict(feature_inventory.example_groups(rows))
    assert sum(map(len,groups.values()))==sum(r['sources'][0].startswith('examples/') for r in rows)
    assert 'examples/scripts' not in groups
    assert len(groups['examples/scripts/sft_gemma3.py'])>1
    assert len(groups['examples/scripts/openenv'])>1
    assert not any(r['sources'][0].startswith('trl/scripts/') for members in groups.values() for r in members)
    lock,_=upstream_inventory.check()
    text='\n'.join(feature_inventory.sections(scope,lock,False))
    assert text.count('| [监督微调（SFT）](')==1
    assert '/tree/'+lock['commit']+'/examples/scripts/openenv)' in text
    assert '/trl/scripts/' not in text
    assert 'sft_vlm_gemma3.py)' not in text



@pytest.mark.parametrize('english',[False,True])
def test_generated_validation_links_and_reference_scope(english):
    import re
    scope=json.loads((ROOT/'support/scope.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    lock,catalog=upstream_inventory.check()
    report=support_matrix.validation_report
    matrix=support_matrix.render(scope,results,lock,catalog,english)
    ledger=report.render(scope,results,lock,english)
    anchors=re.findall(r'<a id="([^"]+)"',ledger)
    targets=re.findall(r'validation(?:\.en)?\.md#([^)]+)',matrix)
    assert len(anchors)==len(set(anchors))
    assert set(targets)<set(anchors)
    assert len(targets)==3*len(report.tasks(scope,lock))
    assert '9' in ledger and '2.11.0+cpu' in ledger
    assert ('Native CPU baseline' if english else '原生 CPU 基线') in ledger
    has_bounded=any(claim['status'] in ('bounded_pass','api_bounded_pass','workflow_bounded_pass') for case in scope['cases']+scope['upstream_features'] for claim in case['backends'].values())
    assert (('Partially verified' if english else '部分验证') in ledger)==has_bounded
    assert not re.search(r'\]\([^)]*\.json',matrix+ledger)


@pytest.mark.parametrize('fault',['missing','extra','status'])
def test_task_name_metadata_cannot_change_support(fault,tmp_path,monkeypatch):
    report=support_matrix.validation_report
    names=json.loads((ROOT/'support/tasks.json').read_text())
    key=next(iter(names))
    if fault=='missing':names.pop(key)
    elif fault=='extra':names['invented']={'zh':'新项','en':'Invented'}
    else:names[key]['status']='supported'
    (tmp_path/'support').mkdir()
    (tmp_path/'support/tasks.json').write_text(json.dumps(names))
    monkeypatch.setattr(report,'ROOT',tmp_path)
    scope=json.loads((ROOT/'support/scope.json').read_text());lock,_=upstream_inventory.check()
    with pytest.raises(ValueError):report.tasks(scope,lock)


def test_validation_does_not_hide_failed_or_planned_selection():
    scope=json.loads((ROOT/'support/scope.json').read_text());lock,_=upstream_inventory.check()
    row=next(r for r in scope['upstream_features'] if r['group']=='examples')
    row['backends']['cuda']['selection']={'reason':'Small representative model'}
    row['backends']['cuda']['run_id']='failure'
    row['limitations']='Memory exhausted'
    results=json.loads((ROOT/'support/results.json').read_text())
    results['official_runs']['failure']={'backend':'jittor','device':'cuda','exit_code':1,'failed':1}
    text=support_matrix.validation_report.render(scope,results,lock,True)
    assert 'Small representative model' in text and 'Memory exhausted' in text
    assert 'Failed run; Memory exhausted' in text


def test_manual_validation_edit_is_rejected_by_generator(tmp_path,monkeypatch):
    import shutil
    for name in ('support','docs'):shutil.copytree(ROOT/name,tmp_path/name)
    shutil.copy(ROOT/'compatibility.json',tmp_path/'compatibility.json')
    module=json.loads((ROOT/'compatibility.json').read_text())['module']
    shutil.copytree(ROOT/module,tmp_path/module)
    lock,catalog=upstream_inventory.check()
    monkeypatch.setattr(support_matrix,'ROOT',tmp_path)
    monkeypatch.setattr(support_matrix,'check',lambda:(lock,catalog))
    monkeypatch.setattr(sys,'argv',['support_matrix.py'])
    support_matrix.main()
    path=tmp_path/'docs/validation.md';path.write_text(path.read_text()+'\nManual status change\n')
    with pytest.raises(ValueError,match='validation page is stale'):support_matrix.main()


def test_legacy_test_selection_remains_visible():
    scope=json.loads((ROOT/'support/scope.json').read_text());lock,_=upstream_inventory.check()
    case=copy.deepcopy(scope['upstream_features'][0]);case['id']='manual-selection'
    case['backends']['cpu']['selection']={'reason':'Retain manually selected nodes'}
    scope['cases']=[case]
    results=json.loads((ROOT/'support/results.json').read_text())
    ledger=support_matrix.validation_report.render(scope,results,lock,True)
    assert 'Retain manually selected nodes' in ledger


def test_notebooks_and_shell_launchers_are_discovered_within_task_directories():
    lock,catalog=upstream_inventory.check()
    import feature_inventory
    groups=dict(feature_inventory.example_groups(feature_inventory.discover(catalog)))
    assert 'examples/notebooks' not in groups
    assert sum(row['sources'][0].endswith('.ipynb') for group in groups.values() for row in group)==12
    assert any(row['sources']==['examples/scripts/nemo_gym/submit.sh'] for row in groups['examples/scripts/nemo_gym'])
    assert not any(row['sources'][0] in {'examples/scripts/dpo.py','examples/scripts/sft.py'} for group in groups.values() for row in group)


def test_empty_notebook_and_comment_only_shell_are_not_tasks(tmp_path):
    notebook=tmp_path/'empty.ipynb';notebook.write_text('{"cells":[{"cell_type":"markdown","source":["text"]}]}')
    shell=tmp_path/'empty.sh';shell.write_text('# python run.py\n')
    assert not upstream_inventory.runnable_example(notebook)
    assert not upstream_inventory.runnable_example(shell)


def test_flat_algorithms_keep_independent_evidence_and_real_links():
    import feature_inventory
    import validation_report
    scope=json.loads((ROOT/'support/scope.json').read_text())
    lock,_=upstream_inventory.check()
    tasks=validation_report.tasks(scope,lock)
    groups={row['id']:row for row in tasks}
    assert 'examples/scripts' not in groups and 'examples/notebooks' not in groups
    for key in feature_inventory.FLAT_TASKS:
        path='examples/scripts/'+key+'.py'
        assert groups[path]['url']==lock['repository']+'/blob/'+lock['commit']+'/'+path
        assert path in lock['files']
    sft=groups['examples/scripts/sft_gemma3.py']['cases']
    assert all(Path(row['sources'][0]).stem.startswith('sft_') for row in sft)
    gkd_before=validation_report.status(groups['examples/scripts/gkd.py']['cases'],'cuda',True)
    sft[0]['backends']['cuda']={'status':'bounded_pass','run_id':'selected-sft'}
    assert validation_report.status(groups['examples/scripts/gkd.py']['cases'],'cuda',True)==gkd_before
    for path in ['examples/scripts/new_algorithm.py','examples/notebooks/new_algorithm.ipynb']:
        with pytest.raises(ValueError,match='Unclassified'):
            feature_inventory.example_groups([{'sources':[path]}])
