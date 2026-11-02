"""Render one bilingual support table from source-bound execution records."""
import argparse
import hashlib
import json
from pathlib import Path
from upstream_inventory import check, ROOT
from feature_inventory import refresh, sections
import validation_report

DEVICES=('cpu','cuda','rocm','ascend')

def validate_evidence(record, case, device, lock):
    if record.get('backend')!='jittor' or record.get('device')!=device:
        raise ValueError('evidence backend/device differs from claim')
    if record.get('upstream_commit')!=lock['commit']:
        raise ValueError('evidence has a different upstream commit')
    if record.get('evidence_scope')!='node-device-verified':
        raise ValueError('Official execution is not node-level device acceptance; a dedicated placement harness is required')
    if any(record.get('node_devices',{}).get(node)!=device for node in record.get('collected',[])):
        raise ValueError('Missing verified placement for each node')
    config=json.loads((ROOT/'compatibility.json').read_text())
    if record.get('framework_source_commit')!=config['framework_source']['commit']:
        raise ValueError('framework source differs from the declared integration')
    if record.get('versions',{}).get(config['package'])!=config['version']:
        raise ValueError('integration package version differs')
    for name in ('jittor','jittor-compat'):
        if record.get('versions',{}).get(name)!=config['framework_source']['version']:
            raise ValueError('framework package version differs')
    expected={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/config['module']).rglob('*.py')}
    if record.get('runtime_files_sha256')!=expected:
        raise ValueError('integration source hashes differ')
    if record.get('tensor_device','').split(':')[0]!=device or not record.get('hardware'):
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
    selected=set(record.get('collected',[]))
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
            if claim['status'] not in ('unverified','bounded_pass'):
                raise ValueError('invalid support status')
            if claim['status']=='bounded_pass':
                run=results['official_runs'].get(claim.get('run_id'))
                if run is None:
                    raise ValueError('accepted claim has no execution record')
                nodes=validate_evidence(run,case,device,lock)
                if nodes!=claim.get('test_nodes') or claim.get('hardware')!=run['hardware']:
                    raise ValueError('claim exceeds evidence or hardware identity is missing')


def render(scope, results, lock, catalog, english=False):
    suffix='.en' if english else ''
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'',
           '[中文](support.md) · [English](support.en.md)','',
           ('Partially verified covers recorded configurations only; unverified means insufficient evidence. Click a chip status for details. Choose representative examples; running every script is not required.' if english else '部分验证仅覆盖已记录配置；未验证表示暂无充分证据。点击芯片状态查看详情。示例选取代表配置，不要求跑完所有脚本。'),'',
           ('[Validation records](validation.en.md) · [Acceptance and reproduction](testing.en.md#acceptance-criteria)' if english else '[验证记录](validation.md) · [验收标准与复现](testing.md#acceptance-criteria)'),'']
    lines += sections(scope,lock,english)
    return '\n'.join(lines)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update',action='store_true')
    parser.add_argument('--record',type=Path,help='import one completed external evidence JSON')
    parser.add_argument('--case')
    parser.add_argument('--device',choices=DEVICES)
    parser.add_argument('--hardware',help='concrete measured chip/model, not a vendor family')
    args=parser.parse_args()
    lock,catalog=check()
    scope_path=ROOT/'support/scope.json';results_path=ROOT/'support/results.json'
    scope=json.loads(scope_path.read_text());results=json.loads(results_path.read_text())
    refreshed=refresh(scope,catalog)
    if not args.update and not args.record and refreshed!=scope:
        raise ValueError('Official capability rows missing or stale; regenerate and review')
    scope=refreshed
    if args.record:
        if not args.case or not args.device or not args.hardware:
            parser.error('--record needs --case, --device and --hardware')
        case=next(c for c in scope['cases']+scope['upstream_features'] if c['id']==args.case)
        raw=args.record.read_bytes();record=json.loads(raw)
        nodes=validate_evidence(record,case,args.device,lock)
        if args.hardware!=record['hardware']:
            raise ValueError('hardware label must equal measured hardware identity')
        run_id=case['id']+':'+args.device
        record['raw_sha256']=hashlib.sha256(raw).hexdigest()
        results['official_runs'][run_id]=record
        case['backends'][args.device]=dict(status='bounded_pass',run_id=run_id,hardware=args.hardware,test_nodes=nodes)
        validate(scope,results,lock)
        scope_path.write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n')
        results_path.write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    validate(scope,results,lock)
    if args.update:
        scope_path.write_text(json.dumps(scope,indent=2,ensure_ascii=False)+'\n')
    for english in (False,True):
        path=ROOT/'docs'/('support.en.md' if english else 'support.md')
        content=render(scope,results,lock,catalog,english)
        if args.update or args.record:path.write_text(content)
        elif path.read_text()!=content:raise ValueError('support page is stale; regenerate with --update')
    for english in (False,True):
        path=ROOT/'docs'/('validation.en.md' if english else 'validation.md')
        content=validation_report.render(scope,results,lock,english)
        if args.update or args.record:path.write_text(content)
        elif not path.exists() or path.read_text()!=content:
            raise ValueError('validation page is stale; regenerate with --update')
    print('Support source/evidence/table consistency verified')

if __name__=='__main__':main()
