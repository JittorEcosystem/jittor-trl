"""Render one bilingual support table from source-bound execution records."""
import argparse
import hashlib
import json
from pathlib import Path
from upstream_inventory import check, ROOT
from feature_inventory import refresh, sections
import validation_report
from _runtime import framework_source_for_device

DEVICES=('cpu','cuda','rocm','ascend')
PAD_SCOPE='TestPad tensor factories and pad inputs/outputs only; no trainer or worker coverage'

def repository_evidence(record, raw):
    """Keep a verifiable digest without publishing machine-specific paths."""
    result=redact_machine_paths(record)
    result['raw_sha256']=hashlib.sha256(raw).hexdigest()
    return result


def redact_machine_paths(value):
    """Cover nested trainer/workflow records without changing raw digests."""
    if isinstance(value,list):
        return [redact_machine_paths(item) for item in value]
    if not isinstance(value,dict):
        return value
    result={key:redact_machine_paths(item) for key,item in value.items()}
    for key in ('torch_file','output_dir'):
        if result.get(key):
            result[key]='<local path redacted>'
            result[key+'_redacted']=True
    return result

def validate_evidence(record, case, device, lock):
    if record.get('backend')!='jittor' or record.get('device')!=device:
        raise ValueError('evidence backend/device differs from claim')
    if record.get('upstream_commit')!=lock['commit']:
        raise ValueError('evidence has a different upstream commit')
    if record.get('evidence_scope')!='node-device-verified':
        raise ValueError('Official execution is not node-level device acceptance; a dedicated placement harness is required')
    if device not in ('cpu','cuda','ascend'):
        raise ValueError('TestPad placement protocol supports only CPU, CUDA and Ascend')
    if any(record.get('node_devices',{}).get(node)!=device for node in record.get('collected',[])):
        raise ValueError('Missing verified placement for each node')
    selected=record.get('collected',[])
    if record.get('placement_scope')!=PAD_SCOPE or any(not n.startswith('tests/test_utils.py::TestPad::') for n in selected):
        raise ValueError('no recognized per-node physical placement protocol')
    for node in selected:
        events=record.get('node_observations',{}).get(node,[])
        if not {'tensor','pad_input','pad_output'}.issubset({e.get('kind') for e in events}):
            raise ValueError('missing tensor, pad input or pad output observations')
        location='device' if device!='cpu' else 'cpu'
        tensor_type='npu' if device=='ascend' else device
        dispatch='acl' if device=='ascend' else device
        if any(e.get('device')!=tensor_type or e.get('physical_location')!=location or e.get('dispatch_backend')!=dispatch for e in events):
            raise ValueError('physical placement or dispatch differs from claim')
    config=json.loads((ROOT/'compatibility.json').read_text(encoding='utf-8'))
    if record.get('framework_source_commit')!=framework_source_for_device(config, device)['commit']:
        raise ValueError('framework source differs from the declared integration')
    if record.get('versions',{}).get(config['package'])!=config['version']:
        raise ValueError('integration package version differs')
    for name in ('jittor','jittor-compat'):
        if record.get('versions',{}).get(name)!=framework_source_for_device(config, device)['version']:
            raise ValueError('framework package version differs')
    expected={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')}
    if record.get('runtime_files_sha256')!=expected:
        raise ValueError('integration source hashes differ')
    if record.get('tensor_device','').split(':')[0]!=('npu' if device=='ascend' else device) or not record.get('hardware'):
        raise ValueError('measured device or hardware identity differs')
    expected_upstream={p:h for p,h in lock['files'].items() if p.startswith('trl/')}
    if record.get('upstream_files_sha256')!=expected_upstream:
        raise ValueError('upstream installed source inventory differs')
    expected_versions={config['upstream']['package']:config['upstream']['default_version'],**config.get('companions',{})}
    if any(record.get('versions',{}).get(n)!=v for n,v in expected_versions.items()):
        raise ValueError('upstream or companion version differs')
    if record.get('exit_code')!=0 or record.get('collection_errors'):
        raise ValueError('evidence did not complete successfully')
    if record.get('fallback_before') is None or record.get('fallback_after')!=record['fallback_before']:
        raise ValueError('evidence has no verified zero-fallback interval')
    if any(r['outcome']!='passed' or r.get('wasxfail') for r in record.get('reports',[])):
        raise ValueError('skips, failures and expected failures cannot grant acceptance')
    calls={r['nodeid'] for r in record.get('reports',[]) if r['when']=='call' and r['outcome']=='passed'}
    selected=set(selected)
    if not selected or calls!=selected:
        raise ValueError('collected and passing nodes differ')
    for node in selected:
        phases=[r['when'] for r in record['reports'] if r['nodeid']==node]
        if sorted(phases)!=['call','setup','teardown']:
            raise ValueError('each node requires successful setup, call and teardown')
    prefixes=case['official_paths']
    if not prefixes or any(not any(n.split('::',1)[0]==p for p in prefixes) for n in selected):
        raise ValueError('executed nodes do not belong to this scenario')
    if not record.get('versions') or not record.get('tensor_device'):
        raise ValueError('runtime identity is missing')
    return sorted(calls)

def validate(scope, results, lock):
    for case in scope['cases']+scope.get('upstream_features',[]):
        if any(path not in lock['files'] or not path.startswith('tests/') for path in case['official_paths']):
            raise ValueError('Unknown original test mapping')
        if set(case['backends'])!=set(DEVICES):
            raise ValueError('scenario must list every hardware backend')
        for device,claim in case['backends'].items():
            if claim['status'] not in ('unverified','bounded_pass','api_bounded_pass','workflow_bounded_pass'):
                raise ValueError('invalid support status')
            if claim['status']=='workflow_bounded_pass':
                from workflow_evidence import validate as validate_workflow
                run=results.get('workflow_runs',{}).get(claim.get('run_id'))
                if run is None:raise ValueError('workflow acceptance has no execution record')
                validate_workflow(run,json.loads((ROOT/'compatibility.json').read_text()),lock)
                identity=run['candidate']['identity']
                if case['id']!='official:example:'+run['task'] or device!=identity['device'] or claim.get('hardware')!=identity['hardware']:
                    raise ValueError('workflow task or hardware differs')
            if claim['status']=='bounded_pass':
                run=results['official_runs'].get(claim.get('run_id'))
                if run is None:
                    raise ValueError('accepted claim has no execution record')
                nodes=validate_evidence(run,case,device,lock)
                if nodes!=claim.get('test_nodes') or claim.get('hardware')!=run['hardware']:
                    raise ValueError('claim exceeds evidence or hardware identity is missing')
            if claim['status']=='api_bounded_pass':
                from training_evidence import validate as validate_training
                run=results.get('training_runs',{}).get(claim.get('run_id'))
                if run is None:raise ValueError('API acceptance has no trajectory record')
                validate_training(run,json.loads((ROOT/'compatibility.json').read_text()),lock)
                identity=run['candidate']['identity']
                if case['id']!='official:example:'+run['task'] or device!=identity['device'] or claim.get('hardware')!=identity['hardware']:
                    raise ValueError('API acceptance task or hardware differs')


def render(scope, results, lock, catalog, english=False):
    suffix='.en' if english else ''
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'',
           '[中文](support.md) · [English](support.en.md)', '', ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'),'',
           ('Click a device status to see selected configurations and results.' if english else '点击芯片状态查看已测配置与结果。'),'',
           ('[Validation records](validation.en.md) · [Acceptance and reproduction](testing.en.md#acceptance-criteria)' if english else '[验证记录](validation.md) · [验收标准与复现](testing.md#acceptance-criteria)'),'']
    lines += sections(scope,lock,english)
    return '\n'.join(lines)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update',action='store_true')
    parser.add_argument('--record',type=Path,help='import one completed external evidence JSON')
    parser.add_argument('--training-record',type=Path,help='import separately scoped API trajectory evidence')
    parser.add_argument('--workflow-record',type=Path,help='import source-bound CPU workflow evidence')
    parser.add_argument('--case')
    parser.add_argument('--device',choices=DEVICES)
    parser.add_argument('--hardware',help='concrete measured chip/model, not a vendor family')
    args=parser.parse_args()
    lock,catalog=check()
    scope_path=ROOT/'support/scope.json';results_path=ROOT/'support/results.json'
    scope=json.loads(scope_path.read_text(encoding='utf-8'));results=json.loads(results_path.read_text(encoding='utf-8'))
    refreshed=refresh(scope,catalog)
    if not args.update and not args.record and not args.training_record and not args.workflow_record and refreshed!=scope:
        raise ValueError('Official capability rows missing or stale; regenerate and review')
    scope=refreshed
    if sum(bool(x) for x in (args.record,args.training_record,args.workflow_record))>1:
        parser.error('choose one evidence protocol per invocation')
    if args.workflow_record:
        from workflow_evidence import validate as validate_workflow
        raw=args.workflow_record.read_bytes();record=json.loads(raw)
        validate_workflow(record,json.loads((ROOT/'compatibility.json').read_text()),lock)
        identity=record['candidate']['identity'];device=identity['device']
        case=next(c for c in scope['upstream_features'] if c['id']=='official:example:'+record['task'])
        run_id='workflow:'+record['task']+':'+device
        results.setdefault('workflow_runs',{})[run_id]=repository_evidence(record,raw)
        selection=case['backends'][device].get('selection',{})
        case['backends'][device]=dict(status='workflow_bounded_pass',run_id=run_id,hardware=identity['hardware'],selection=selection)
        case['limitations']=record['limitations']
        validate(scope,results,lock)
        scope_path.write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
        results_path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    if args.training_record:
        if args.record:parser.error('choose one evidence protocol per invocation')
        from training_evidence import validate as validate_training
        raw=args.training_record.read_bytes();record=json.loads(raw)
        validate_training(record,json.loads((ROOT/'compatibility.json').read_text()),lock)
        identity=record['candidate']['identity'];device=identity['device']
        case=next(c for c in scope['upstream_features'] if c['id']=='official:example:'+record['task'])
        run_id='trainer-api:'+record['candidate']['algorithm']+':'+device
        results.setdefault('training_runs',{})[run_id]=repository_evidence(record,raw)
        selection=case['backends'][device].get('selection',{})
        case['backends'][device]=dict(status='api_bounded_pass',run_id=run_id,hardware=identity['hardware'],selection=selection)
        case['limitations']=record['limitations']
        validate(scope,results,lock)
        scope_path.write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
        results_path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    if args.record:
        if not args.case or not args.device or not args.hardware:
            parser.error('--record needs --case, --device and --hardware')
        case=next(c for c in scope['cases']+scope['upstream_features'] if c['id']==args.case)
        raw=args.record.read_bytes();record=json.loads(raw)
        nodes=validate_evidence(record,case,args.device,lock)
        if args.hardware!=record['hardware']:
            raise ValueError('hardware label must equal measured hardware identity')
        run_id=case['id']+':'+args.device
        record=repository_evidence(record,raw)
        results['official_runs'][run_id]=record
        case['backends'][args.device]=dict(status='bounded_pass',run_id=run_id,hardware=args.hardware,test_nodes=nodes)
        validate(scope,results,lock)
        scope_path.write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
        results_path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    validate(scope,results,lock)
    if args.update:
        scope_path.write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n',encoding='utf-8',newline='\n')
    for english in (False,True):
        path=ROOT/'docs'/('support.en.md' if english else 'support.md')
        content=render(scope,results,lock,catalog,english)
        if args.update or args.record or args.training_record or args.workflow_record:path.write_text(content,encoding='utf-8',newline='\n')
        elif path.read_text(encoding='utf-8')!=content:raise ValueError('support page is stale; regenerate with --update')
    for english in (False,True):
        path=ROOT/'docs'/('validation.en.md' if english else 'validation.md')
        content=validation_report.render(scope,results,lock,english)
        if args.update or args.record or args.training_record or args.workflow_record:path.write_text(content,encoding='utf-8',newline='\n')
        elif not path.exists() or path.read_text(encoding='utf-8')!=content:
            raise ValueError('validation page is stale; regenerate with --update')
    print('Support source/evidence/table consistency verified')

if __name__=='__main__':main()
