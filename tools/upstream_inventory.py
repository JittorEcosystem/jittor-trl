"""Verify byte-preserved upstream inputs and regenerate a discovery catalog."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def derive(snapshot, lock):
    entries=[];url=lock['repository']+'/blob/'+lock['commit']+'/'
    for relative in sorted(lock['files']):
        path=Path(relative)
        if relative.startswith('tests/') and path.name.startswith('test_') and path.suffix=='.py':
            entries.append(dict(id=relative,kind='test_module',source=relative,url=url+relative))
        elif relative.startswith('docs/') and path.suffix=='.md':
            entries.append(dict(id=relative,kind='documentation',source=relative,url=url+relative))
        elif relative.startswith('examples/') and path.suffix in ('.py','.yaml','.yml'):
            entries.append(dict(id=relative,kind='example',source=relative,url=url+relative))
        elif relative.startswith('trl/') and path.suffix=='.py':
            for node in ast.parse((snapshot/relative).read_text()).body:
                if isinstance(node,ast.ClassDef) and node.name.endswith(('Trainer','Config')):
                    entries.append(dict(id=relative+':'+node.name,kind='trainer' if node.name.endswith('Trainer') else 'config',source=relative,name=node.name,url=url+relative))
                elif isinstance(node,(ast.FunctionDef,ast.AsyncFunctionDef)) and not node.name.startswith('_'):
                    entries.append(dict(id=relative+':'+node.name,kind='function',source=relative,name=node.name,url=url+relative))
    return dict(schema_version=1,upstream_commit=lock['commit'],interpretation='Static discovery axes overlap; not collected tests or numerical acceptance.',entries=entries)

def check(update=False):
    lock = json.loads((ROOT/'upstream/lock.json').read_text())
    snapshot = ROOT/'upstream'/lock['snapshot']
    actual = {p.relative_to(snapshot).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in snapshot.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts}
    if actual != lock['files']:
        raise ValueError('upstream snapshot bytes differ from the pinned lock')
    compat = json.loads((ROOT/'compatibility.json').read_text())
    if compat['upstream']['default_version'] != lock['version']:
        raise ValueError('snapshot version differs from installation default')
    catalog = derive(snapshot, lock)
    path = ROOT/'upstream/catalog.json'
    if update:
        path.write_text(json.dumps(catalog, indent=2)+'\n')
    elif json.loads(path.read_text()) != catalog:
        raise ValueError('discovery catalog is stale; regenerate with --update')
    return lock, catalog

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', action='store_true')
    args = parser.parse_args()
    lock, catalog = check(args.update)
    counts = {}
    for row in catalog['entries']:
        counts[row['kind']] = counts.get(row['kind'], 0)+1
    print(json.dumps(dict(snapshot_files=len(lock['files']), discovery=counts, executed_tests=False)))

if __name__ == '__main__':
    main()
