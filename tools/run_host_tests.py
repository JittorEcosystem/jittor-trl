"""Run offline contracts without native Jittor or third-party pytest plugins."""
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parents[1]
env = dict(os.environ, PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1",
           PYTHONPATH=os.pathsep.join((str(root), str(root / "tests"))))
for key in ("PYTEST_ADDOPTS", "PYTEST_PLUGINS", "JITTOR_TORCH_SHIM", "JITTOR_TRANSFORMERS_MATERIALIZED_INIT"):
    env.pop(key, None)
raise SystemExit(subprocess.call([sys.executable, "-m", "pytest", "-q", "tests", "--ignore=tests/runtime", *sys.argv[1:]], cwd=root, env=env))
