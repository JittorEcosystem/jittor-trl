"""Task priorities are editorial, shared by both languages and both pages."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import validation_report as vr
import support_matrix as sm


def test_task_priority_controls_both_languages_and_pages(monkeypatch, tmp_path):
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    names = json.loads((ROOT / 'support/tasks.json').read_text())
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    original = vr.tasks(scope, lock)
    (tmp_path / 'support').mkdir()
    (tmp_path / 'support/tasks.json').write_text(json.dumps(dict(reversed(list(names.items())))))
    monkeypatch.setattr(vr, 'ROOT', tmp_path)
    reordered = vr.tasks(scope, lock)
    ids = [task['id'] for task in original]
    assert ids[0] == 'unit-tests'
    assert ids[1:] == [key for key in names if key in ids]
    assert [task['id'] for task in reordered] == ['unit-tests', *reversed(ids[1:])]
    for suffix in ('', '.en'):
        support = (ROOT / ('docs/support' + suffix + '.md')).read_text()
        validation = (ROOT / ('docs/validation' + suffix + '.md')).read_text()
        rows = [line for line in support.splitlines() if line.startswith('| [')]
        assert len(rows) == len(ids)
        for row, key in zip(rows, ids):
            assert '(validation' + suffix + '.md#' + vr.anchor(key) + ')' in row
        positions = [validation.index('<a id="' + vr.anchor(key) + '"></a>') for key in ids]
        assert positions == sorted(positions)


def test_support_display_keeps_cpu_evidence_validation():
    assert vr.SUPPORT_DEVICES == ('cuda', 'rocm', 'ascend')
    assert vr.DEVICES == ('cpu', 'cuda', 'rocm', 'ascend')
    for suffix in ('', '.en'):
        matrix = (ROOT / ('docs/support' + suffix + '.md')).read_text()
        ledger = (ROOT / ('docs/validation' + suffix + '.md')).read_text()
        assert '| CPU |' not in matrix
        assert '| NVIDIA / CUDA | AMD / ROCm | Ascend |' in matrix
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    results = json.loads((ROOT / 'support/results.json').read_text())
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    scope['upstream_features'][0]['backends']['cpu']['status'] = 'bounded_pass'
    import pytest
    with pytest.raises(ValueError, match='execution record'):
        sm.validate(scope, results, lock)


def test_cpu_selection_is_visible_without_empty_cpu_placeholders():
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    results = json.loads((ROOT / 'support/results.json').read_text())
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    for english in (False, True):
        assert '| CPU |' not in vr.render(scope, results, lock, english)
    case = scope['upstream_features'][0]
    case['backends']['cpu']['selection'] = {'reason': 'small CPU reference configuration'}
    for english in (False, True):
        text = vr.render(scope, results, lock, english)
        assert '| CPU |' in text
        assert 'small CPU reference configuration' in text
