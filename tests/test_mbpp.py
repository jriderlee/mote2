import ast
from pathlib import Path

import pytest

from mote.evalkit import mbpp

ROOT = Path(__file__).resolve().parents[1]
ENGINE_FILE = ROOT / "research/milestone8_mote_v2_eval.py"


def _fn_dump(path: Path, name: str) -> str:
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.dump(node)
    raise AssertionError(f"{name} not found in {path}")


@pytest.mark.parametrize("name", ["extract_python_code", "run_unit_tests"])
def test_grader_is_identical_to_engine_script(name):
    """The harness must grade exactly like milestone8 did, or old numbers aren't comparable."""
    assert _fn_dump(Path(mbpp.__file__), name) == _fn_dump(ENGINE_FILE, name)


def test_extract_python_code_fenced_and_unfenced():
    assert mbpp.extract_python_code("x\n```python\ndef f():\n    return 1\n```\ny") == "def f():\n    return 1"
    assert mbpp.extract_python_code("  def f(): pass  ") == "def f(): pass"


def test_run_unit_tests_pass_fail_timeout():
    good = "def add(a, b):\n    return a + b"
    bad = "def add(a, b):\n    return a - b"
    hang = "def add(a, b):\n    while True:\n        pass"
    tests = ["assert add(1, 2) == 3"]
    assert mbpp.run_unit_tests(good, [], tests) is True
    assert mbpp.run_unit_tests(bad, [], tests) is False
    assert mbpp.run_unit_tests(hang, [], tests, timeout_sec=0.5) is False
    assert mbpp.run_unit_tests("", [], tests) is False


def test_run_unit_tests_uses_imports():
    code = "def root(x):\n    return math.sqrt(x)"
    assert mbpp.run_unit_tests(code, ["import math"], ["assert root(9) == 3"]) is True


def test_assert_disjoint():
    mbpp.assert_disjoint([{"task_id": 1}, {"task_id": 2}], [{"task_id": 3}])
    with pytest.raises(AssertionError, match="2"):
        mbpp.assert_disjoint([{"task_id": 1}, {"task_id": 2}], [{"task_id": 2}])


def test_unknown_pool_rejected():
    with pytest.raises(ValueError):
        mbpp.load_problems("dev")


@pytest.mark.network
def test_real_splits_sizes_order_and_disjointness():
    pytest.importorskip("datasets")
    tune = mbpp.load_problems("tune")
    test = mbpp.load_problems("test")
    assert len(test) == 257
    assert len(tune) == 170  # sanitized train 120 + validation 43 + prompt 7
    mbpp.assert_disjoint(tune, test)
    # Same first 50 problems (same order) as milestone8's `test[:50]`.
    assert [p["task_id"] for p in mbpp.load_problems("test", limit=3)] == [p["task_id"] for p in test[:3]]
    assert all(p["split"] == "test" for p in test)
