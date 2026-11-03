"""Human-readable task evidence, generated from existing source-bound records."""
from collections import Counter
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
DEVICES = ('cpu', 'cuda', 'rocm', 'ascend')
SUPPORT_DEVICES = ('cuda', 'rocm', 'ascend')
DEVICE_NAMES = ('CPU', 'NVIDIA / CUDA', 'AMD / ROCm', 'Ascend')


def anchor(value):
    return re.sub('[^a-z0-9]+', '-', value.lower()).strip('-')


def text(value, empty='—'):
    if value is None or value == '' or value == [] or value == {}:
        return empty
    if isinstance(value, dict):
        value = '; '.join(str(k)+': '+str(v) for k, v in value.items())
    elif isinstance(value, list):
        value = ', '.join(str(v) for v in value)
    return str(value).replace('|', '/').replace('\n', ' ').replace('<', '&lt;')


def tasks(scope, lock):
    from feature_inventory import example_groups
    examples = [r for r in scope['upstream_features'] if r['group'] == 'examples']
    groups = example_groups(examples)
    names = json.loads((ROOT/'support/tasks.json').read_text())
    if set(names) != {key for key, _ in groups}:
        raise ValueError('task names differ from discovered task groups')
    tests = [r for r in scope['upstream_features'] if r['group']=='tests']
    by_id = {r['id']: r for r in tests}
    for case in scope.get('cases', []):
        if case['id'] in by_id and case != by_id[case['id']]:
            raise ValueError('duplicate test identity has conflicting records')
        if case['id'] not in by_id:
            tests.append(case)
            by_id[case['id']] = case
    rows = [dict(id='unit-tests', names={'zh':'单测', 'en':'Unit tests'}, url=None, cases=tests)]
    groups_by_key = dict(groups)
    for key in names:
        cases = groups_by_key[key]
        name = names[key]
        if set(name) != {'zh','en'} or any(not isinstance(v,str) or not v.strip() or len(v)>80
                or any(c in v for c in '\n|<>[]') for v in name.values()):
            raise ValueError('task names require concise bilingual plain text')
        source = next((r['sources'][0] for r in cases if r['sources'][0].startswith('trl/scripts/')), cases[0]['sources'][0])
        target = key if key.startswith('examples/') else source
        kind = 'blob' if Path(target).suffix in ('.py', '.sh', '.ipynb') else 'tree'
        rows.append(dict(id=key, names=name, cases=cases,
                         url=lock['repository']+'/'+kind+'/'+lock['commit']+'/'+target))
    ids = [anchor(r['id']) for r in rows]
    if len(set(ids)) != len(ids):raise ValueError('task anchors collide')
    return rows


def status(cases, device, english):
    passed = any(r['backends'][device]['status']=='bounded_pass' for r in cases)
    return ('Partially verified' if english else '部分验证') if passed else ('Unverified' if english else '未验证')


def registered(cases, device):
    return [r for r in cases if r['backends'][device]['status']=='bounded_pass'
            or r['backends'][device].get('run_id') or r['backends'][device].get('selection')]


def matrix(scope, lock, english):
    suffix = '.en' if english else ''
    lines = ['| '+('Item' if english else '项目')+' | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|']
    for task in tasks(scope, lock):
        title = task['names']['en' if english else 'zh']
        url = task['url'] or 'testing'+suffix+'.md'
        cells = ['['+status(task['cases'], d, english)+'](validation'+suffix+'.md#'+anchor(task['id'])+')' for d in SUPPORT_DEVICES]
        lines.append('| ['+title+']('+url+') | '+' | '.join(cells)+' |')
    return lines+['']


def render(scope, results, lock, english=False):
    suffix = '.en' if english else ''
    missing = 'Not recorded' if english else '未记录'
    runs = results['official_runs']
    run_anchors = ['execution-'+anchor(key) for key in runs]
    if len(set(run_anchors)) != len(run_anchors):raise ValueError('execution anchors collide')
    lines = ['# '+('Validation records' if english else '验证记录'), '',
             '[中文](validation.md) · [English](validation.en.md)', '', ('Unit tests first; then common workflows, extensions, scaling and specialized tasks.' if english else '单测优先；其余按常用核心任务、扩展、规模化及专项场景排序。'), '',
             ('Selected configurations, device results and execution evidence for each task.' if english else
              '各任务的选定配置、设备结果和执行证据。'), '',
             ('[Acceptance and reproduction](testing.en.md#acceptance-criteria) · [Execution summary](#execution-results) · [Template rules](../support/README.en.md#validation-template)' if english else
              '[验收与复现](testing.md#acceptance-criteria) · [执行摘要](#execution-results) · [模板约定](../support/README.md#validation-template)'), '']
    for task in tasks(scope, lock):
        lines += ['<a id="'+anchor(task['id'])+'"></a>', '', '## '+task['names']['en' if english else 'zh'], '']
        if task['url']:lines += ['['+('Official examples' if english else '官方示例')+']('+task['url']+')', '']
        lines += ['| '+('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围')+' |', '|---|---|---|---|---|']
        for device, label in zip(DEVICES, DEVICE_NAMES):
            chosen = registered(task['cases'], device)
            if device == 'cpu' and not chosen:
                continue
            ids = sorted({c['backends'][device]['run_id'] for c in chosen if c['backends'][device].get('run_id')})
            for key in ids:
                if key not in runs or runs[key].get('backend')!='jittor' or runs[key].get('device')!=device:
                    raise ValueError('task execution reference is missing or has a different backend/device')
            count = (str(len(chosen))+(' configurations' if english else ' 个配置')) if chosen else ('No selection recorded' if english else '尚未登记配置')
            links = '<br>'.join('['+('Execution result' if english else '执行结果')+'](#execution-'+anchor(key)+')' for key in ids) or '—'
            limits = sorted({c['limitations'] for c in task['cases'] if c.get('limitations')})
            lines.append('| '+label+' | '+count+' | '+status(task['cases'], device, english)+' | '+links+' | '+(text(limits) if limits else ('Unselected configurations' if english else '未选配置'))+' |')
        details = [(c,d,c['backends'][d]) for d in DEVICES for c in registered(task['cases'],d)]
        if details:
            lines += ['', '| '+('Configuration / device | Selection / scope | Result and limits' if english else '配置 / 设备 | 选择依据与范围 | 结果及限制')+' |', '|---|---|---|']
            for case, device, claim in details:
                run = runs.get(claim.get('run_id'), {})
                outcome = ('Failed run' if english else '运行失败') if run.get('exit_code',0)!=0 else status([case],device,english)
                selection = text(claim.get('selection') or claim.get('test_nodes'), missing)
                lines.append('| '+text(case['title']['en' if english else 'zh'])+' / '+device+' | '+selection+' | '+outcome+'; '+text(case.get('limitations'), missing)+' |')
            lines.append('')
        lines.append('')
    lines += ['<a id="execution-results"></a>', '', '## '+('Execution summary' if english else '执行摘要'), '',
              '| '+('Record | Passed | Failed | Skipped | Scope' if english else '记录 | 通过 | 失败 | 跳过 | 范围')+' |', '|---|---|---|---|---|']
    host = results.get('host',{})
    lines.append('| Host | '+str(host.get('passed',missing))+' | '+str(host.get('failed',missing))+' | '+str(host.get('skipped',missing))+' | '+('Tool and fixture contracts' if english else '工具与 fixture 契约')+' |')
    ref = results.get('reference_checks')
    if ref:
        lines.append('| '+('Native PyTorch reference' if english else '原生 PyTorch 参考')+' | '+str(ref.get('passed',missing))+' | '+str(ref.get('failed',missing))+' | '+str(ref.get('skipped',missing))+' | '+('Native CPU baseline' if english else '原生 CPU 基线')+' |')
    lines += ['', (f'Jittor official execution records: {len(runs)}.' if english else f'Jittor 官方执行记录：{len(runs)} 份。'), '']
    all_runs = [('reference',ref)] if ref else []
    all_runs += list(runs.items())
    for key, run in all_runs:
        # Prefix reference separately to avoid collision with candidate IDs.
        run_anchor = 'native-reference' if key=='reference' and run is ref else 'execution-'+anchor(key)
        lines += ['<a id="'+run_anchor+'"></a>', '', '### '+('Native reference' if english else '原生参考') if run is ref else '### '+('Candidate execution' if english else '候选端执行'), '']
        lines += [('Device: ' if english else '设备：')+text(run.get('hardware'), missing)+'; '+text(run.get('device'),missing), '',
                  ('Versions: ' if english else '版本：')+text(run.get('versions'), missing), '',
                  '| '+('Passed | Failed | Skipped | Exit code' if english else '通过 | 失败 | 跳过 | 退出码')+' |', '|---|---|---|---|',
                  '| '+' | '.join(str(run.get(k,missing)) for k in ('passed','failed','skipped','exit_code'))+' |', '']
        files = Counter(n.split('::',1)[0] for n in set(run.get('collected',[])))
        if files:
            lines += ['| '+('Original tests | Selected nodes' if english else '官方测试 | 选定节点数')+' |','|---|---|']
            commit = run.get('upstream_commit')
            for path,count in sorted(files.items()):
                link = '['+path+']('+lock['repository']+'/blob/'+commit+'/'+path+')' if commit else path
                lines.append('| '+link+' | '+str(count)+' |')
        lines.append('')
    lines += [('Reproduce with [testing](testing.en.md). Machine records and external artifact digests are documented in the [maintainer guide](../support/README.en.md).' if english else '复现方式见[测试说明](testing.md)。机器记录和仓外产物摘要供维护者核查，见[维护说明](../support/README.md)。'), '']
    return '\n'.join(lines).rstrip()+'\n'
