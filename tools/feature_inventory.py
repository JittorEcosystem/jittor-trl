LIBRARY='trl'
"""Derive reviewable capability rows from hash-verified official inputs only."""
import copy
from collections import defaultdict

BACKENDS=('cpu','cuda','rocm','ascend')

def discover(catalog):
    buckets=defaultdict(list)
    for entry in catalog['entries']:
        source=entry['source'];name=entry.get('name',source.split('/')[-1].rsplit('.',1)[0])
        prefix='experimental-' if '/experimental/' in source else ''
        key=(prefix+entry['kind'],name)
        buckets[key].append(entry)
    rows=[]
    for (group,name),entries in sorted(buckets.items()):
        rows.append(dict(id='upstream:'+group+':'+name,group=group,title={'zh':name,'en':name},
                         sources=sorted({x['source'] for x in entries}),
                         discovery_ids=sorted({x['id'] for x in entries}),
                         official_paths=sorted({x['source'] for x in entries if x['kind']=='test_module'})))
    return rows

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
    rows=scope['upstream_features'];groups=defaultdict(list)
    for row in rows:groups[row['group']].append(row)
    lines=['## '+('Official capability inventory' if english else '官方能力范围'),'',
           (f'{len(groups)} groups / {len(rows)} source-backed review entries. Counts overlap and are not a support percentage or an exhaustive behavioral specification.' if english else f'{len(groups)} 类、{len(rows)} 个官方来源验收条目。存在交叉，不是支持率分母，也不是所有行为的完整规格。'),'',
           ('Official registries (where available), guides and test modules are separate discovery dimensions. A pending row means no Jittor acceptance; it does not mean upstream lacks that feature. Expand each group for the complete inventory and source links.' if english else '官方注册表（如有）、指南与测试模块是不同的发现维度。待验收表示尚无 Jittor 证据，不代表上游没有该功能。展开分组可查看完整目录和固定来源。'),'',
           '| '+('Group / entries' if english else '能力分组 / 条目数')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|']
    for group,items in groups.items():
        cells=[]
        for device in BACKENDS:
            passed=sum(row['backends'][device]['status']=='bounded_pass' for row in items)
            cells.append((f'{passed} bounded / {len(items)} entries' if english else f'{passed} 项有节点证据 / {len(items)} 项'))
        lines.append('| '+group+' ('+str(len(items))+') | '+' | '.join(cells)+' |')
    for group,items in groups.items():
        lines+=['','<details>','<summary>'+group+' ('+str(len(items))+')</summary>','',
                '| '+('Capability / fixed official source' if english else '能力 / 固定官方依据')+' | CPU | CUDA | ROCm | Ascend |','|---|---|---|---|---|']
        for row in items:
            title=row['title']['en' if english else 'zh']
            source=row['sources'][0]
            label='['+title+']('+lock['repository']+'/blob/'+lock['commit']+'/'+source+')'
            if row.get('limitations'):label+='<br>'+row['limitations'].replace('|','/').replace('\n',' ')
            cells=[]
            for device in BACKENDS:
                claim=row['backends'][device]
                cells.append(('Listed nodes only: ' if english else '仅列出节点：')+claim.get('hardware','') if claim['status']=='bounded_pass' else ('Unverified' if english else '待验收'))
            lines.append('| '+label+' | '+' | '.join(cells)+' |')
        lines+=['','</details>','']
    lines+=['## '+('Adapter and tool contract appendix' if english else 'Adapter 与工具契约附表'),'',
            ('The local scenarios below are not the complete official capability inventory. Host fixtures do not establish device support.' if english else '以下本仓场景不是官方能力全集；host fixture 不授予设备支持。'),'']
    return lines
