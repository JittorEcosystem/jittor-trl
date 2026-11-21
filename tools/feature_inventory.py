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
        if any(claim['status'] in ('bounded_pass','api_bounded_pass','workflow_bounded_pass') for claim in row['backends'].values()):
            if any(row.get(field)!=feature[field] for field in ('sources','discovery_ids')):
                raise ValueError('Accepted capability sources changed; explicitly review evidence before refreshing')
        # Explicit test mappings belong to maintenance evidence; discovery never erases them.
        paths=row.get('official_paths',[])
        row.update(feature)
        row['official_paths']=sorted(set(paths)|set(feature['official_paths']))
        rows.append(row)
    result['upstream_features']=rows
    return result

# Flat upstream layouts are grouped by algorithm, never by the container folder.
# Keys are real representative examples, not invented upstream directories.
FLAT_TASKS = {
    'sft_gemma3': ('sft_gemma3', 'sft_gpt_oss', 'sft_tiny_aya_tool_calling',
                   'sft_video_llm', 'sft_vlm', 'sft_vlm_gemma3'),
    'grpo_agent': ('grpo_2048', 'grpo_agent', 'grpo_vlm'),
    'dpo_vlm': ('dpo_vlm',),
    'gkd': ('gkd',),
    'reward_modeling': ('reward_modeling',),
    'prm': ('prm',),
    'kto': ('kto',),
    'rloo': ('rloo', 'rloo_vlm'),
    'online_dpo': ('online_dpo', 'online_dpo_vlm'),
    'gspo': ('gspo', 'gspo_vlm'),
    'bco': ('bco',), 'cpo': ('cpo',), 'orpo': ('orpo',),
    'mpo_vlm': ('mpo_vlm',), 'nash_md': ('nash_md',), 'xpo': ('xpo',),
}
SCRIPT_TASK = {name: 'examples/scripts/' + representative + '.py'
               for representative, variants in FLAT_TASKS.items() for name in variants}
NOTEBOOK_TASK = {
    'grpo_agent': SCRIPT_TASK['grpo_agent'],
    'grpo_functiongemma_browsergym_openenv': 'examples/scripts/openenv',
    'grpo_ministral3_vl': SCRIPT_TASK['grpo_agent'],
    'grpo_qwen3_vl': SCRIPT_TASK['grpo_agent'],
    'grpo_rnj_1_instruct': SCRIPT_TASK['grpo_agent'],
    'grpo_trl_lora_qlora': SCRIPT_TASK['grpo_agent'],
    'openenv_sudoku_grpo': 'examples/scripts/openenv',
    'openenv_wordle_grpo': 'examples/scripts/openenv',
    'sft_ministral3_vl': SCRIPT_TASK['sft_gemma3'],
    'sft_qwen_vl': SCRIPT_TASK['sft_gemma3'],
    'sft_tool_calling': SCRIPT_TASK['sft_gemma3'],
    'sft_trl_lora_qlora': SCRIPT_TASK['sft_gemma3'],
}


def example_groups(rows):
    """Keep task directories, with explicit semantic ownership for flat examples."""
    from task_sources import TASK_SOURCES
    reviewed = {source: task for task, sources in TASK_SOURCES.items() for source in sources}
    groups = {}
    for row in rows:
        source = row['sources'][0]
        if not source.startswith('examples/'):
            continue
        parts = source.split('/')
        if len(parts) == 3 and parts[1] in ('scripts', 'notebooks'):
            mapping = SCRIPT_TASK if parts[1] == 'scripts' else NOTEBOOK_TASK
            stem = Path(source).stem
            if stem not in mapping:
                raise ValueError('Unclassified official example task: ' + source)
            task = mapping[stem]
        else:
            task = '/'.join(parts[:3]) if source.startswith('examples/scripts/') and len(parts)>3 else '/'.join(parts[:2])
        if reviewed.get(source) != task:
            raise ValueError('Unclassified official example task: ' + source)
        groups.setdefault(task, []).append(row)
    return sorted(groups.items())


def sections(scope,lock,english):
    from validation_report import matrix
    return matrix(scope,lock,english)
