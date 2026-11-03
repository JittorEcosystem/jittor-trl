"""Verify byte-preserved upstream inputs and regenerate a discovery catalog."""
import argparse
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

def has_script_entry(tree):
    for node in tree.body:
        if isinstance(node,ast.If) and isinstance(node.test,ast.Compare):
            values=[node.test.left,*node.test.comparators]
            if (len(node.test.ops)==1 and isinstance(node.test.ops[0],ast.Eq)
                and any(isinstance(v,ast.Name) and v.id=='__name__' for v in values)
                and any(isinstance(v,ast.Constant) and v.value=='__main__' for v in values)):
                return True
        if isinstance(node,ast.Expr) and isinstance(node.value,ast.Call):
            function=node.value.func
            if isinstance(function,ast.Name) and function.id=='main':return True
            if (isinstance(function,ast.Attribute) and function.attr=='train'
                and isinstance(function.value,ast.Name) and 'trainer' in function.value.id.lower()):return True
    return False


def runnable_example(path):
    if path.suffix=='.py':return has_script_entry(ast.parse(path.read_text()))
    if path.suffix=='.ipynb':
        notebook=json.loads(path.read_text())
        return any(cell.get('cell_type')=='code' and ''.join(cell.get('source',[])).strip() for cell in notebook.get('cells',[]))
    if path.suffix=='.sh':return bool(re.search(r'(?m)^\s*(?:exec\s+)?(?:srun|python[0-9.]*|torchrun|accelerate|bash|sh)\s+',path.read_text()))
    return False


def derive(snapshot, lock):
    entries=[];url=lock['repository']+'/blob/'+lock['commit']+'/'
    for relative in sorted(lock['files']):
        path=Path(relative)
        tree=ast.parse((snapshot/relative).read_text()) if path.suffix=='.py' else None
        if relative.startswith('tests/') and path.name.startswith('test_') and path.suffix=='.py':
            entries.append(dict(id=relative,kind='test_module',source=relative,url=url+relative))
        elif relative.startswith('docs/') and path.suffix=='.md':
            entries.append(dict(id=relative,kind='documentation',source=relative,url=url+relative))
        if relative.startswith(('examples/','trl/scripts/')) and path.suffix in ('.py','.sh','.ipynb','.yaml','.yml'):
            entries.append(dict(id=relative,kind='example',source=relative,url=url+relative,
                                runnable=runnable_example(snapshot/relative)))
        if relative.startswith('trl/') and tree is not None:
            for node in tree.body:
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
