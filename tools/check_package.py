"""Check source-pinned integration package boundaries and source distribution completeness."""
import argparse,configparser,json,tarfile,tomllib,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('artifacts',nargs='?',type=Path);args=p.parse_args()
config=tomllib.loads((ROOT/'pyproject.toml').read_text())
assert config['project']['name']=='jittor-trl'
assert config['project'].get('entry-points') == {'jittor.module_patches': {'jittor_trl': 'jittor_trl:register'}}
if args.artifacts:
    wheel,=args.artifacts.glob('*.whl')
    with zipfile.ZipFile(wheel) as archive:
        files=archive.namelist()
        assert {x for x in files if x.endswith('.py')}=={'jittor_trl/__init__.py', 'jittor_trl/_gfpo.py', 'jittor_trl_cuda/_scope.py', 'jittor_trl_cuda/__init__.py', 'jittor_trl_cuda/_cuda.py', 'jittor_trl_cuda/_cuda_ops.py', 'jittor_trl_cuda/_sft.py', 'jittor_trl_cuda/_grpo.py', 'jittor_trl_cuda/padding.py', 'jittor_trl_cuda/data.py', 'jittor_trl_cuda/critic.py', 'jittor_trl_cuda/prefix.py', 'jittor_trl_cuda/metrics.py', 'jittor_trl_cuda/overlap.py', 'jittor_trl_cuda/suffix.py', 'jittor_trl_cuda/_state.py', 'jittor_trl_cuda/training.py','jittor_trl_cuda/paired.py','jittor_trl_cuda/online_memory.py','jittor_trl_cuda/ppo_rows.py'}
        entry,= [x for x in files if x.endswith('.dist-info/entry_points.txt')]
        parsed=configparser.ConfigParser(); parsed.read_string(archive.read(entry).decode())
        assert dict(parsed['jittor.module_patches'])=={'jittor_trl':'jittor_trl:register'}
    sdist,=args.artifacts.glob('*.tar.gz')
    with tarfile.open(sdist) as archive:
        files={'/'.join(x.split('/')[1:]) for x in archive.getnames()}
        for directory in ('tools','tests','docs','support','upstream','examples','requirements'):
            for path in (ROOT/directory).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts:
                    assert path.relative_to(ROOT).as_posix() in files,path
print('Source-pinned adapter and artifact boundaries verified')
