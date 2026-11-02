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
    lines=[]
    for group in ('tests','examples'):
        rows=[row for row in scope['upstream_features'] if row['group']==group]
        title=('Official tests' if english else '官方测试') if group=='tests' else ('Official examples' if english else '官方示例')
        lines+=['## '+title,'']
        if group=='tests':
            lines += [(f'{len(rows)} original test modules. A row is a test target; it does not mean every parameterized node or device has passed.' if english else f'{len(rows)} 个原始测试模块。每行是可选择的测试目标，不表示其中每个参数化节点或设备均已通过。'),'']
        else:
            lines += [(f'{len(rows)} official Python scripts with a main entry point or top-level trainer execution. These include training, data preparation and integrations; dependencies, local assets and launch requirements follow their original sources. Configuration files and helpers are not standalone acceptance rows.' if english else f'{len(rows)} 个带 main 入口或顶层训练调用的官方 Python 脚本，包含训练、数据准备与集成示例；依赖、本地资源与启动方式以原件为准。配置文件和辅助模块不单列为可运行验收项。'),'']
        lines += ['| '+('Test / example and original path' if english else '测试 / 示例及原始路径')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|']
        for row in rows:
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
