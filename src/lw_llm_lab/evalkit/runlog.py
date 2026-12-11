"""Crash-safe, resumable JSONL run log.

Line 1 is a `meta` record: {"config": ..., "env": ..., "config_hash": ...}.
Then `problem` and `probe` records, one per line, fsync'd as they are written.

`config` is everything that changes results (split, arms, reps, seed, model,
engine file hash...). Reopening a log with a different config is refused, so
results from different code or settings can never be silently mixed.
`env` (chip, power source, versions) is recorded but may differ on resume.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Union

PathLike = Union[str, Path]


def config_hash(config: dict[str, Any]) -> str:
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def _read_lines(path: Path) -> list[dict[str, Any]]:
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break  # torn final line from a crash; everything before it is valid
    return records


def read_runlog(path: PathLike) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """(meta, problems, probes). Problems keep first-seen order; a re-run task keeps its last record."""
    records = _read_lines(Path(path))
    if not records or records[0].get("type") != "meta":
        raise ValueError(f"{path} does not start with a meta record")
    problems: dict[int, dict[str, Any]] = {}
    probes = []
    for r in records[1:]:
        if r.get("type") == "problem":
            problems[int(r["task_id"])] = r
        elif r.get("type") in ("probe", "cooldown"):
            probes.append(r)
    return records[0], list(problems.values()), probes


class RunLog:
    def __init__(self, path: PathLike, meta: dict[str, Any]):
        self.path = Path(path)
        want = config_hash(meta["config"])
        if self.path.exists() and self.path.stat().st_size > 0:
            existing, _, _ = read_runlog(self.path)
            if existing.get("config_hash") != want:
                raise RuntimeError(
                    f"{self.path} was written with a different config "
                    f"({existing.get('config_hash')} != {want}); use a new --out file"
                )
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._write({"type": "meta", **meta, "config_hash": want})

    def _write(self, record: dict[str, Any]) -> None:
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def append(self, record: dict[str, Any]) -> None:
        self._write(record)

    def done_task_ids(self) -> set[int]:
        _, problems, _ = read_runlog(self.path)
        return {int(r["task_id"]) for r in problems}
