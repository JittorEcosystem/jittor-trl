"""Check validation-only package boundaries and source distribution completeness."""
import argparse,json,tarfile,tomllib,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__);p.add_argument('artifacts',nargs='?',type=Path);args=p.parse_args()
config=tomllib.loads((ROOT/'pyproject.toml').read_text())
assert config['project']['name']=='jittor-trl'
assert not config['project'].get('entry-points'), 'No verified patch need; no fake adapter registration'
if args.artifacts:
    wheel,=args.artifacts.glob('*.whl')
    with zipfile.ZipFile(wheel) as archive:
        files=archive.namelist()
        assert {x for x in files if x.endswith('.py')}=={'jittor_trl/__init__.py'}
    sdist,=args.artifacts.glob('*.tar.gz')
    with tarfile.open(sdist) as archive:
        files={'/'.join(x.split('/')[1:]) for x in archive.getnames()}
        for directory in ('tools','tests','docs','support','upstream','examples','requirements'):
            for path in (ROOT/directory).rglob('*'):
                if path.is_file() and '__pycache__' not in path.parts:
                    assert path.relative_to(ROOT).as_posix() in files,path
print('Validation-only package and artifact boundaries verified')
