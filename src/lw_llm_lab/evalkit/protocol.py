"""How each problem is run. Engine-agnostic: the model is behind `generate_fn`.

Timing protocol (to keep thermal drift and run order from biasing speedups):
- Arm order is shuffled per problem with a seeded RNG (recorded in the log).
- Each problem runs `reps` rounds; every round runs every arm once, in that
  order, so slow drift within a problem hits all arms equally.
- Elapsed time per arm = median over reps. Token IDs come from rep 0, and
  `reps_consistent` records whether every rep produced identical IDs.
- A fixed greedy "probe" prompt is timed every `probe_every` problems. Its
  tok/s is independent of problem content, so a trend in it means the
  machine got slower (thermal throttling, power state), not the prompts.
"""
from __future__ import annotations

import random
import time
from statistics import median
from typing import Any, Callable, Iterable, Optional, Sequence

from .runlog import RunLog
from .stats import first_divergence

GenerateFn = Callable[..., dict]
COUNTER_KEYS = ("gear2", "gear3", "gear3_cuts", "drafted", "accepted", "overturns")


class ThermalGate:
    """Before every `every`-th problem, time the fixed probe. If it runs more than `threshold`
    below the reference (the first probe of the run), sleep `wait_s` and re-probe, up to
    `max_wait_s`. A fanless laptop then runs every arm at roughly the same clock, so absolute
    tok/s and cross-run speedups become comparable, not just within-problem ratios."""

    def __init__(self, probe_fn: Callable[[], dict], threshold: float = 0.03, every: int = 5,
                 wait_s: float = 10.0, max_wait_s: float = 300.0, sleep: Callable[[float], None] = time.sleep):
        self.probe_fn, self.threshold, self.every = probe_fn, threshold, every
        self.wait_s, self.max_wait_s, self.sleep = wait_s, max_wait_s, sleep
        self.reference: Optional[float] = None
        self.calls = 0

    def __call__(self, i: int) -> Optional[dict]:
        first = self.reference is None
        self.calls += 1
        if not first and (self.calls - 1) % self.every:
            return None
        tok_s = [float(self.probe_fn()["tok_s"])]
        if first:
            self.reference = tok_s[0]
            return {"type": "cooldown", "before_idx": i, "reference": self.reference,
                    "probes": tok_s, "waited_s": 0, "recovered": True}
        floor = self.reference * (1 - self.threshold)
        waited = 0.0
        while tok_s[-1] < floor and waited < self.max_wait_s:
            self.sleep(self.wait_s)
            waited += self.wait_s
            tok_s.append(float(self.probe_fn()["tok_s"]))
        return {"type": "cooldown", "before_idx": i, "reference": self.reference, "probes": tok_s,
                "waited_s": waited, "recovered": tok_s[-1] >= floor}


def arm_order(task_id: int, names: Sequence[str], seed: int) -> list[str]:
    order = list(names)
    random.Random(f"{seed}:{task_id}").shuffle(order)
    return order


def run_problem(
    task_id: int,
    inp: Any,
    arms: dict[str, dict],
    generate_fn: GenerateFn,
    reps: int,
    seed: int,
) -> tuple[list[str], dict[str, dict]]:
    order = arm_order(task_id, list(arms), seed)
    runs: dict[str, list[dict]] = {n: [] for n in arms}
    for _ in range(reps):
        for name in order:
            runs[name].append(generate_fn(inp, **arms[name]))

    out: dict[str, dict] = {}
    for name in arms:
        first = runs[name][0]
        elapsed = [float(r["elapsed"]) for r in runs[name]]
        rec = {
            "ids": [int(t) for t in first["ids"]],
            "text": first["text"],
            "tokens": int(first["tokens"]),
            "elapsed_reps": elapsed,
            "elapsed": median(elapsed),
            "reps_consistent": all(list(r["ids"]) == list(first["ids"]) for r in runs[name]),
        }
        for k in COUNTER_KEYS:
            if k in first:
                rec[k] = int(first[k])
        if "draft_sec" in first:
            rec["draft_sec"] = median(float(r["draft_sec"]) for r in runs[name])
        if "trace" in first:
            rec["trace"] = first["trace"]
        out[name] = rec
    return order, out


def run_eval(
    problems: Iterable[dict],
    *,
    arms: dict[str, dict],
    generate_fn: GenerateFn,
    make_input: Callable[[dict], Any],
    check_pass: Callable[[dict, str], bool],
    runlog: RunLog,
    reps: int,
    seed: int,
    baseline: str,
    lossless_arms: Sequence[str] = (),
    equivalences: Optional[dict[str, str]] = None,
    diagnose_fn: Optional[Callable[[Any, dict, dict, int, dict], dict]] = None,
    probe_fn: Optional[Callable[[], dict]] = None,
    probe_every: int = 10,
    on_problem: Optional[Callable[[int, dict], None]] = None,
    after_problem: Optional[Callable[[int], None]] = None,
    before_problem: Optional[Callable[[int], Optional[dict]]] = None,
) -> None:
    if baseline not in arms:
        raise ValueError(f"baseline {baseline!r} is not one of the arms")
    # equivalences: arm -> the arm whose tokens it must reproduce (lossless_arms = shorthand for -> baseline)
    equiv = dict(equivalences or {})
    for n in lossless_arms:
        if n != baseline:
            equiv.setdefault(n, baseline)
    for a, r in equiv.items():
        if a not in arms or r not in arms:
            raise ValueError(f"equivalence {a!r} -> {r!r} names an arm not in this run")
    done = runlog.done_task_ids()

    def probe(tag: str) -> None:
        if probe_fn is not None:
            runlog.append({"type": "probe", "tag": tag, "t_wall": time.time(), **probe_fn()})

    probe("start")
    completed = 0
    for idx, item in enumerate(problems):
        task_id = int(item["task_id"])
        if task_id in done:
            continue
        if before_problem is not None:
            gate_rec = before_problem(idx)
            if gate_rec is not None:
                runlog.append({**gate_rec, "t_wall": time.time()})
        inp = make_input(item)
        order, res = run_problem(task_id, inp, arms, generate_fn, reps, seed)
        for rec in res.values():
            rec["pass"] = bool(check_pass(item, rec["text"]))

        base_ids = res[baseline]["ids"]
        for name, rec in res.items():
            if name != baseline:
                rec["diverges_at"] = first_divergence(base_ids, rec["ids"])
        for name, ref in equiv.items():
            rec = res[name]
            pos = first_divergence(res[ref]["ids"], rec["ids"])
            rec["equiv_ref"] = ref
            rec["equiv_diverges_at"] = pos
            if pos is not None and diagnose_fn is not None:
                rec["divergence"] = diagnose_fn(inp, res[ref], rec, pos, arms[name])

        record = {
            "type": "problem", "idx": idx, "task_id": task_id, "split": item.get("split"),
            "arm_order": order, "t_wall": time.time(), "arms": res,
        }
        runlog.append(record)
        completed += 1
        if on_problem:
            on_problem(idx, record)
        if after_problem:
            after_problem(completed)
        if probe_every and completed % probe_every == 0:
            probe(f"after_{completed}")
    probe("end")
