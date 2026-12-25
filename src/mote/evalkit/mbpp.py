"""MBPP (sanitized) problem pools and grading.

Pools:
- "tune": sanitized train + validation + prompt (170 problems). Choose configs here.
- "test": sanitized test (257 problems). Run once per final config.

The grader functions below are verbatim copies of milestone8's; a test asserts
their ASTs are identical so harness numbers stay comparable with older runs.
"""
from __future__ import annotations

import re
import subprocess
import sys
from typing import Any, Iterable, Optional

DATASET = "google-research-datasets/mbpp"
CONFIG = "sanitized"
POOLS: dict[str, tuple[str, ...]] = {
    "tune": ("train", "validation", "prompt"),
    "test": ("test",),
}


def load_problems(pool: str, limit: Optional[int] = None) -> list[dict[str, Any]]:
    """Problems in dataset order, each tagged with its source split."""
    if pool not in POOLS:
        raise ValueError(f"unknown pool {pool!r}; expected one of {sorted(POOLS)}")
    from datasets import load_dataset  # lazy: keeps unit tests light

    out: list[dict[str, Any]] = []
    for split in POOLS[pool]:
        for ex in load_dataset(DATASET, CONFIG, split=split):
            row = dict(ex)
            row["split"] = split
            out.append(row)
    return out[:limit] if limit else out


def assert_disjoint(a: Iterable[dict[str, Any]], b: Iterable[dict[str, Any]]) -> None:
    overlap = {int(p["task_id"]) for p in a} & {int(p["task_id"]) for p in b}
    assert not overlap, f"tune/test overlap on task_ids: {sorted(overlap)}"


def extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()

def run_unit_tests(code: str, test_imports: list[str], test_list: list[str], timeout_sec: float = 3.0) -> bool:
    if not code:
        return False
    imports_block = "\n".join(test_imports) if test_imports else ""
    tests_block = "\n".join(test_list)
    full_script = f"{imports_block}\n\n{code}\n\n{tests_block}\n"
    try:
        proc = subprocess.run([sys.executable, "-c", full_script], capture_output=True, timeout=timeout_sec)
        return proc.returncode == 0
    except Exception:
        return False
