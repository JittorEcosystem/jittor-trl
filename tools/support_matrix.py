"""Render one bilingual support table from source-bound execution records."""
import argparse
import hashlib
import json
from pathlib import Path
from upstream_inventory import check, ROOT
from feature_inventory import refresh, sections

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
    heading='Feature and hardware support' if english else '功能与芯片支持'
    lines=['# '+heading,'','[中文](support.md) · [English](support.en.md)','',
           ('Hardware acceptance requires real execution. Host fixture contracts and discovered features do not grant numerical support.' if english else '硬件支持需要真实执行；host fixture 契约和自动发现的功能不授予数值支持。'),'',
           ('Current official candidate runs: '+str(len(results['official_runs'])) if english else '当前官方候选端执行记录：'+str(len(results['official_runs']))),'',
           '| '+('Scenario' if english else '场景')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|']
    lines=lines[:-2]+sections(scope,lock,english)+lines[-2:]
    for case in scope['cases']:
        cells=[]
        for device in DEVICES:
            claim=case['backends'][device]
            if claim['status']=='bounded_pass':
                cells.append(('Passed listed nodes only' if english else '仅列出节点通过')+'<br>'+claim['hardware'])
            else:cells.append('Unverified' if english else '未验证')
        title=case['title']['en' if english else 'zh']
        if case.get('limitations'):title+='<br>'+case['limitations'].replace('|','/').replace('\n',' ')
        lines.append('| '+title+' | '+' | '.join(cells)+' |')
    host=results.get('host',{})
    lines+=['','## '+('Host contracts' if english else 'Host 契约'),'',
            (str(host.get('passed',0))+' passed; '+str(host.get('skipped',0))+' skipped. Controlled fixtures, package/import boundaries and tool negative tests only.' if english else str(host.get('passed',0))+' 项通过，'+str(host.get('skipped',0))+' 项跳过。仅受控 fixtures、打包/导入边界与工具负向测试。'),'',
            '## '+('Discovering feature breadth' if english else '发现功能范围'),'']
    counts={}
    for item in catalog['entries']:counts[item['kind']]=counts.get(item['kind'],0)+1
    lines += [('Pinned upstream discovery: ' if english else '固定上游自动发现：')+', '.join(k+'='+str(v) for k,v in sorted(counts.items())), '',
              ('The [catalog](../upstream/catalog.json) is generated from original test paths, documentation and available static registry declarations. Entries overlap; they are neither collected pytest cases nor a support percentage. See [official tests](testing'+suffix+'.md) for runnable selections.' if english else '[目录](../upstream/catalog.json) 来自原始测试路径、官方文档及可用的静态注册表声明。条目可能重叠，不是实际收集的 pytest 节点，也不能计算支持率。可执行选择见[测试说明](testing'+suffix+'.md)。'),'',
              ('CPU/CUDA execution tools are available; ROCm/Ascend execution is not implemented and remains unverified. Even CPU/CUDA availability is not evidence until a real run is recorded.' if english else '执行工具目前接入 CPU/CUDA；ROCm/昇腾执行器尚未实现，保持未验证。CPU/CUDA 有执行入口也不等于已通过。'),'',
              ('Maintain scope/results under [support](../support/README'+suffix+'.md), then regenerate this page. Benchmarks are separate from correctness claims.' if english else '在 [support](../support/README'+suffix+'.md) 维护范围和结果，再生成本页。测速与正确性声明分开验收。'),'']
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
    print('Support source/evidence/table consistency verified')

if __name__=='__main__':main()
