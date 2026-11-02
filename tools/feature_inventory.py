from pathlib import Path
LIBRARY='trl'
"""Derive reviewable capability rows from hash-verified official inputs only."""
import copy
from collections import defaultdict

BACKENDS=('cpu','cuda','rocm','ascend')

def discover(catalog):
    rows=[]
    for entry in catalog['entries']:
        source=entry['source']
        if entry['kind']=='test_module':
            group='tests';kind='test';paths=[source]
        elif entry['kind']=='example' and entry.get('runnable') and source.endswith('.py'):
            group='examples';kind='example';paths=[]
        else:continue
        name=source.rsplit('/',1)[-1].removesuffix('.py')
        label=name+' — '+source
        rows.append(dict(id='official:'+kind+':'+source,group=group,
                         title={'zh':label,'en':label},sources=[source],
                         discovery_ids=[entry['id']],official_paths=paths))
    return sorted(rows,key=lambda row:(row['group']!='tests',row['sources'][0]))

def refresh(scope,catalog):
    discovered=discover(catalog)
    existing=scope.get('upstream_features',[])
    old={row['id']:row for row in existing}
    if len(old)!=len(existing):raise ValueError('Duplicate capability rows')
    wanted={row['id'] for row in discovered}
    if set(old)-wanted:raise ValueError('Official capabilities disappeared; explicitly review and remove stale rows')
    result=copy.deepcopy(scope);rows=[]
    for feature in discovered:
        row=copy.deepcopy(old.get(feature['id'],dict(backends={d:dict(status='unverified') for d in BACKENDS},limitations='')))
        if any(claim['status']=='bounded_pass' for claim in row['backends'].values()):
            if any(row.get(field)!=feature[field] for field in ('sources','discovery_ids')):
                raise ValueError('Accepted capability sources changed; explicitly review evidence before refreshing')
        # Explicit test mappings belong to maintenance evidence; discovery never erases them.
        paths=row.get('official_paths',[])
        row.update(feature)
        row['official_paths']=sorted(set(paths)|set(feature['official_paths']))
        rows.append(row)
    result['upstream_features']=rows
    return result

def example_groups(rows):
    """Prefer task directories; merge flat trainer variants by public task."""
    groups={}
    families=('online_dpo','reward_modeling','sft','dpo','grpo','gspo','rloo','kto')
    for row in rows:
        source=row['sources'][0]
        parts=source.split('/')
        if source.startswith('examples/datasets/'):
            task='examples/datasets'
        elif source.startswith('examples/scripts/') and len(parts)>3:
            task='/'.join(parts[:3])
        else:
            stem=Path(source).stem
            family=next((name for name in families if stem==name or stem.startswith(name+'_')),stem)
            if family=='reward_modeling':family='reward'
            task=family
        groups.setdefault(task,[]).append(row)
    return sorted(groups.items())


def sections(scope,lock,english):
    tests=[row for row in scope['upstream_features'] if row['group']=='tests']
    examples=[row for row in scope['upstream_features'] if row['group']=='examples']
    suffix='.en' if english else ''
    lines=['## '+('Support matrix' if english else '支持表'),'',
           ('Unit tests are one aggregate item; follow the link for nodes and execution scope. Selected passing nodes mean partial coverage, not a full-suite pass. Examples are grouped by task directory. Flat trainer scripts are grouped by training task, with model/environment variants retained in the source records.' if english else '单测合并为一项，具体节点与执行范围见测试说明；选定节点通过只表示部分覆盖，不表示全套单测通过。example 按任务目录汇总；平铺的训练脚本按训练任务归组，模型与环境变体保留在源码记录中。'),'',
           ('Example tasks are accepted against representative configurations selected before execution, not every script in the directory. Record the script, model, precision and chip. Unselected or hardware-unavailable configurations remain unverified and do not block acceptance of the selected configuration. Partial describes coverage, not failure of the representative configuration; results do not extend to other models or chips.' if english else '示例任务按事先选定的代表配置验收，不要求目录下所有脚本都运行。记录实际脚本、模型、精度和芯片；未选配置或硬件不足的配置保留未验证，不阻塞已选配置验收。表中的“部分”描述覆盖范围，不等于代表配置验收失败，已测结果也不外推到其他模型或芯片。'),'',
           '| '+('Item' if english else '项目')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|']
    cells=[]
    for device in BACKENDS:
        passed=any(row['backends'][device]['status']=='bounded_pass' for row in tests)
        cells.append(('Partial' if english else '部分') if passed else ('Unverified' if english else '未验证'))
    label='['+('Unit tests' if english else '单测')+'](testing'+suffix+'.md)'
    lines.append('| '+label+' | '+' | '.join(cells)+' |')
    for task,rows in example_groups(examples):
        # Directory groups link to their tree; flat task families prefer the
        # official CLI entry, retaining all variant evidence in the source rows.
        source=next((row['sources'][0] for row in rows if row['sources'][0].startswith('trl/scripts/')),rows[0]['sources'][0])
        target=task if task.startswith('examples/') else source
        kind='tree' if task.startswith('examples/') else 'blob'
        label='['+task+']('+lock['repository']+'/'+kind+'/'+lock['commit']+'/'+target+')'
        limits=sorted({row['limitations'] for row in rows if row.get('limitations')})
        if limits:label+='<br>'+'; '.join(limits).replace('|','/').replace('\n',' ')
        cells=[]
        for device in BACKENDS:
            passed=any(row['backends'][device]['status']=='bounded_pass' for row in rows)
            cells.append(('Partial' if english else '部分') if passed else ('Unverified' if english else '未验证'))
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines.append('')
    return lines
