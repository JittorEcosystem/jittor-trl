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

def sections(scope,lock,english):
    tests=[row for row in scope['upstream_features'] if row['group']=='tests']
    examples=[row for row in scope['upstream_features'] if row['group']=='examples']
    suffix='.en' if english else ''
    lines=['## '+('Support matrix' if english else '支持表'),'',
           ('Unit tests are one aggregate item; follow the link for nodes and execution scope. Selected passing nodes mean partial coverage, not a full-suite pass. Examples remain individual items.' if english else '单测合并为一项，具体节点与执行范围见测试说明；选定节点通过只表示部分覆盖，不表示全套单测通过。example 逐项列出。'),'',
           '| '+('Item' if english else '项目')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|']
    cells=[]
    for device in BACKENDS:
        passed=any(row['backends'][device]['status']=='bounded_pass' for row in tests)
        cells.append(('Partial' if english else '部分') if passed else ('Unverified' if english else '未验证'))
    label='['+('Unit tests' if english else '单测')+'](testing'+suffix+'.md)'
    lines.append('| '+label+' | '+' | '.join(cells)+' |')
    for row in examples:
        source=row['sources'][0]
        label='['+row['title']['en' if english else 'zh']+']('+lock['repository']+'/blob/'+lock['commit']+'/'+source+')'
        if '/experimental/' in source:label+=' ('+('experimental' if english else '实验性')+')'
        if row.get('limitations'):label+='<br>'+row['limitations'].replace('|','/').replace('\n',' ')
        cells=[]
        for device in BACKENDS:
            claim=row['backends'][device]
            cells.append(('Listed nodes only: ' if english else '仅列出节点：')+claim.get('hardware','') if claim['status']=='bounded_pass' else ('Unverified' if english else '未验证'))
        lines.append('| '+label+' | '+' | '.join(cells)+' |')
    lines.append('')
    return lines
