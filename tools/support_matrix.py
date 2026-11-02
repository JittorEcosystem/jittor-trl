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

def acceptance_criteria(english=False):
    if english:
        return [
            '## Acceptance criteria and status meanings', '',
            '**Unverified** means matching evidence is absent or does not reach the required depth; it does not mean unsupported. **Failure** means an executed check violated its stated assertion. **Blocked** means a prerequisite prevented execution. **Not applicable** requires a scenario-specific reason (for example, no backward requirement for a pure inference claim). These definitions do not add achieved levels or new stored statuses.', '',
            '| Depth | Required evidence |', '|---|---|',
            '| Host | Tool, fixture, metadata and package contracts only; no numerical or device acceptance. |',
            '| L1: execution | The actual official API completes without errors on the claimed device. Import/collection alone is insufficient; successful execution does not establish numerical agreement. |',
            '| L2: numerical agreement | An independent native PyTorch reference uses the same upstream version, checkpoint, all parameters and buffers, inputs, seed, dtype and device. Compare forward outputs/logits/loss as applicable; metrics require outputs and accumulated state. Differentiable/training claims also compare all relevant input and parameter gradients, including matching None/zero/NaN/Inf semantics. Declare per-dtype atol/rtol; agreement need not be bitwise equality. Inference-only backward may be not applicable with a reason. |',
            '| L3: training | L2 plus multi-step loss, parameter and optimizer-state trajectories; include save/reload continuation wherever claimed. A single forward/backward or decreasing loss alone is insufficient. |',
            '| L4: performance | Correctness at the required depth plus realistic workload sizes, synchronized warm measurements, peak memory, independent baselines and declared acceptance thresholds. Merely recording timings is insufficient. |', '',
            '**Device placement and zero fallback are mandatory at every applicable level**, not a final badge. Compare CPU with native CPU; CUDA, ROCm and Ascend each need separate evidence on exact recorded hardware. A parent-process device probe cannot prove every node or subprocess placement. Host-only checks cannot claim any device level.', '',
            '`bounded_pass` means only the recorded nodes passed their official assertions. It is not automatically L2/L3, full model-family coverage or support for every configuration. Existing evidence keeps its original scope; the criteria above do not upgrade past results.', '',
        ]
    return [
        '## 验收标准与状态含义', '',
        '**未验证**表示没有匹配证据，或证据尚未达到所需深度，不等于不支持。**失败**表示实际执行违反了声明的断言；**阻塞**表示前置条件阻止执行；**不适用**必须写明场景理由（例如纯推理声明不要求反向）。这些定义不新增已达成等级或存储状态。', '',
        '| 深度 | 所需证据 |', '|---|---|',
        '| Host | 仅工具、fixture、元数据与打包契约，不是数值或设备验收。 |',
        '| L1：可执行 | 在声明设备上真实调用官方 API，完成且无错误。仅导入或收集测试不足；能运行不代表数值一致。 |',
        '| L2：数值一致 | 独立原生 PyTorch 参考使用相同上游版本、checkpoint、全部参数与 buffers、输入、seed、dtype 和设备。按场景比较前向输出/logits/loss；指标库比较输出与累积状态。可微或训练声明还必须比较全部相关输入梯度与参数梯度，包括 None/零/NaN/Inf 语义一致。逐 dtype 声明 atol/rtol，不要求逐位相等；纯推理的反向可注明理由后标为不适用。 |',
        '| L3：可训练 | 在 L2 基础上比较多步 loss、参数与优化器状态轨迹；声明保存/恢复能力时，还需验证 save/reload 后继续训练。单次前向反向或仅 loss 下降不足。 |',
        '| L4：性能验收 | 满足所需正确性深度，再用真实规模任务、同步预热测量、峰值内存、独立基线和预先声明的阈值验收；只有计时结果不足。 |', '',
        '**真实设备 placement 与零 fallback 是各适用等级的共同要求**，不是最后才补的标签。CPU 对比原生 CPU；CUDA、ROCm、Ascend 分别绑定具体实测硬件。父进程探针不能证明每个测试节点或子进程的设备；host 检查不能获得设备等级。', '',
        '`bounded_pass` 只表示记录中的节点通过其官方断言，不自动代表 L2/L3、完整模型族或所有配置支持。旧证据保持原有范围，不因补充上述标准而升级。', '',
    ]


def render(scope, results, lock, catalog, english=False):
    suffix='.en' if english else ''
    host=results.get('host',{})
    runs=results['official_runs']
    node_count=sum(len(set(run.get('collected',[]))) for run in runs.values())
    lines=['# '+('Feature and hardware support' if english else '功能与芯片支持'),'',
           '[中文](support.md) · [English](support.en.md)','',
           '## '+('Unit tests and current acceptance' if english else '单测与当前验收'),'',
           (f"Host: {host.get('passed',0)} passed, {host.get('skipped',0)} skipped. Controlled fixtures, package/import boundaries and tool negative tests only; no numerical or device acceptance." if english else f"Host：{host.get('passed',0)} 项通过、{host.get('skipped',0)} 项跳过。仅受控 fixtures、打包/导入边界与工具负向测试，不是数值或设备验收。"),'',
           (f'Official candidate records: {len(runs)}; recorded node executions: {node_count}. Counts retain each record’s original scope, not L2/L3 acceptance.' if english else f'官方候选端记录：{len(runs)} 份；记录内节点执行数：{node_count}。计数保留每份记录的原始范围，不等于 L2/L3 验收。'),'']
    if results.get('reference_checks'):
        ref=results['reference_checks']
        lines += [(f"Native reference only: {ref.get('passed',0)} official nodes passed; this does not grant candidate support." if english else f"仅原生参考：{ref.get('passed',0)} 个官方节点通过，不授予候选端支持。"),'']
    lines += [('Run `python tools/run_host_tests.py`; use [testing and reproduction commands](testing'+suffix+'.md) for official executions and their limits.' if english else '执行 `python tools/run_host_tests.py`；官方测试与复现命令及边界见[测试与验证](testing'+suffix+'.md)。'),'']
    lines += acceptance_criteria(english)
    lines += ['## '+('Adapter and tool contract checks' if english else 'Adapter 与工具契约检查'),'',
              ('These local scenarios are not the full upstream capability inventory.' if english else '以下本仓场景不是上游能力全集。'),'',
              '| '+('Scenario' if english else '场景')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|']
    for case in scope['cases']:
        cells=[]
        for device in DEVICES:
            claim=case['backends'][device]
            cells.append(('Passed listed nodes only' if english else '仅列出节点通过')+'<br>'+claim['hardware'] if claim['status']=='bounded_pass' else ('Unverified' if english else '未验证'))
        title=case['title']['en' if english else 'zh']
        if case.get('limitations'):title+='<br>'+case['limitations'].replace('|','/').replace('\n',' ')
        lines.append('| '+title+' | '+' | '.join(cells)+' |')
    lines += ['']+sections(scope,lock,english)
    counts={}
    for item in catalog['entries']:counts[item['kind']]=counts.get(item['kind'],0)+1
    lines += ['## '+('Discovery and maintenance' if english else '发现目录与维护'),'',
              ('Pinned upstream discovery: ' if english else '固定上游自动发现：')+', '.join(k+'='+str(v) for k,v in sorted(counts.items())), '',
              ('The [catalog](../upstream/catalog.json) contains overlapping source declarations, documents and test modules, not executed pytest nodes or a support percentage.' if english else '[目录](../upstream/catalog.json) 包含可能重叠的源码声明、文档与测试模块，不是已执行 pytest 节点或支持率。'),'',
              ('CPU/CUDA execution tools exist; ROCm/Ascend runners are not implemented and remain unverified. Tool availability alone is not device acceptance.' if english else '目前有 CPU/CUDA 执行工具；ROCm/Ascend 执行器尚未实现，保持未验证。工具可用不等于设备验收。'),'',
              ('Maintain scope/evidence under [support](../support/README'+suffix+'.md), then regenerate this page. Performance claims need separate acceptance.' if english else '在 [support](../support/README'+suffix+'.md) 维护范围与证据，再生成本页。性能声明需要单独验收。'),'']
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
