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
        elif entry['kind']=='example' and entry.get('runnable') and source.endswith(('.py','.sh','.ipynb')):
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
    """Group official examples by task directory; CLI modules stay in navigation."""
    groups = {}
    for row in rows:
        source = row['sources'][0]
        if not source.startswith('examples/'):
            continue
        parts = source.split('/')
        task = '/'.join(parts[:3]) if source.startswith('examples/scripts/') and len(parts)>3 else '/'.join(parts[:2])
        groups.setdefault(task, []).append(row)
    return sorted(groups.items())


def sections(scope,lock,english):
    from validation_report import matrix
    return matrix(scope,lock,english)
