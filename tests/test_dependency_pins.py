"""Keep installable, source-bound framework requirements for uv and pip."""
import json
import re
from pathlib import Path
import tomllib
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def test_framework_archive_requirements_are_installable_and_pinned():
    config = json.loads((ROOT / "compatibility.json").read_text())
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    requirements = {}
    for requirement in project["project"]["dependencies"]:
        if " @ " in requirement:
            name, url = requirement.split(" @ ", 1)
            requirements[name] = urlsplit(url)
    core = requirements["jittor"]
    compat = requirements["jittor-compat"]
    commit = config["framework_source"]["commit"]
    repository = urlsplit(config["framework_source"]["repository"])
    assert repository.scheme == "https" and repository.netloc == "github.com"
    assert re.fullmatch(r"/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository.path)
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert core.scheme == "https" and core.netloc == "github.com"
    assert core.path == repository.path + "/archive/" + commit + ".tar.gz"
    assert not core.fragment
    assert compat._replace(fragment="") == core
    assert parse_qs(compat.fragment) == {"subdirectory": ["compat"]}
    assert "trl==" + config["upstream"]["default_version"] in project["project"]["dependencies"]
