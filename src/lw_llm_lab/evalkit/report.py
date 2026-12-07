"""Turn a run log into numbers and Stage 0 goalpost verdicts.

Goalposts:
  G0-1 determinism   every arm produced identical token IDs on every rep
  G0-2 lossless      each lossless arm matches the baseline token-for-token,
                     except divergences where the baseline's top-2 logit gap
                     was below `near_tie` (an FP16 rounding tie, not a bug)
  G0-3 thermal       probe tok/s in the last third of the run is within
                     `drift_tol` of the first third
  G0-4 reference     baseline pass/fail and token counts reproduce an older
                     results file on the overlapping task IDs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Optional

from .runlog import read_runlog
from .stats import bootstrap_speedup_ci, mcnemar_exact, paired_flips


def load_reference(path: str | Path, arm: str) -> dict[int, dict[str, Any]]:
    """Old milestone results file -> {task_id: {"pass": bool, "tokens": int|None}}."""
    data = json.loads(Path(path).read_text())
    out = {}
    for row in data:
        rec = row[arm]
        ok = rec["pass"] if "pass" in rec else rec["ok"]
        out[int(row["task_id"])] = {"pass": bool(ok), "tokens": rec.get("tokens")}
    return out


def _pair_is_top2(d: dict[str, Any]) -> Optional[bool]:
    """True if the two disagreeing tokens are exactly the re-scored top-2 (in either order).

    The re-score is a third kernel path, so it may side with either greedy or the arm;
    what matters is that the disagreement is between the same two near-tied tokens."""
    keys = ("base_tok", "arm_tok", "top1_tok", "top2_tok")
    if all(k in d for k in keys):
        return {d["base_tok"], d["arm_tok"]} == {d["top1_tok"], d["top2_tok"]}
    return d.get("arm_tok_is_runner_up")


def _goal(name: str, status: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def summarize(
    path: str | Path,
    baseline: Optional[str] = None,
    near_tie: float = 0.25,
    drift_tol: float = 0.03,
    reference: Optional[dict[int, dict[str, Any]]] = None,
    n_boot: int = 10_000,
) -> dict[str, Any]:
    meta, problems, probes = read_runlog(path)
    problems.sort(key=lambda r: r["idx"])
    cfg = meta.get("config", {})
    baseline = baseline or cfg.get("baseline", "Greedy")
    # The baseline is trivially lossless w.r.t. itself; only audit the other arms.
    lossless = [n for n in cfg.get("lossless_arms", []) if n != baseline]
    names = list(problems[0]["arms"]) if problems else []
    base = [p["arms"][baseline] for p in problems]

    arms: dict[str, dict[str, Any]] = {}
    for name in names:
        recs = [p["arms"][name] for p in problems]
        a: dict[str, Any] = {
            "n": len(recs),
            "passes": sum(r["pass"] for r in recs),
            "tok_s": sum(r["tokens"] for r in recs) / sum(r["elapsed"] for r in recs),
            "nondeterministic": [p["task_id"] for p, r in zip(problems, recs) if not r["reps_consistent"]],
        }
        a["pass_rate"] = a["passes"] / a["n"]
        g2 = sum(r.get("gear2", 0) for r in recs)
        drafted = sum(r.get("drafted", 0) for r in recs)
        accepted = sum(r.get("accepted", 0) for r in recs)
        a["gear2_bursts"] = g2
        a["gear3_per_problem"] = sum(r.get("gear3", 0) for r in recs) / a["n"]
        a["tau_g2"] = (g2 + accepted) / g2 if g2 else None
        a["accept_rate"] = accepted / drafted if drafted else None
        a["draft_ms"] = 1000 * sum(r.get("draft_sec", 0.0) for r in recs) / g2 if g2 else None
        if name != baseline:
            a["speedup"] = bootstrap_speedup_ci(
                [r["tokens"] for r in recs], [r["elapsed"] for r in recs],
                [r["tokens"] for r in base], [r["elapsed"] for r in base], n_boot=n_boot,
            )
            a["fixed"], a["broke"] = paired_flips([r["pass"] for r in base], [r["pass"] for r in recs])
            a["mcnemar_p"] = mcnemar_exact(a["fixed"], a["broke"])
            a["exact_matches"] = sum(1 for r in recs if r.get("diverges_at") is None)
            a["divergences"] = [
                {"task_id": p["task_id"], "pos": r["diverges_at"],
                 "top2_gap": r.get("divergence", {}).get("top2_gap"),
                 "pair_is_top2": _pair_is_top2(r.get("divergence", {}))}
                for p, r in zip(problems, recs) if r.get("diverges_at") is not None
            ]
        arms[name] = a

    goals = []
    nondet = {n: a["nondeterministic"] for n, a in arms.items() if a["nondeterministic"]}
    reps = cfg.get("reps")
    if reps is not None and reps < 2:
        goals.append(_goal("G0-1 determinism", "SKIP",
                           "reps=1, nothing to compare (cross-run determinism is what G0-4 checks)"))
    else:
        goals.append(_goal("G0-1 determinism", "FAIL" if nondet else "PASS",
                           f"non-identical reps: {nondet}" if nondet else f"all {reps or 'repeated'} reps identical"))

    if not lossless:
        goals.append(_goal("G0-2 lossless", "SKIP", "no lossless arms in this run"))
    else:
        bad = {n: [d for d in arms[n]["divergences"]
                   if d["top2_gap"] is None or d["top2_gap"] >= near_tie or not d["pair_is_top2"]]
               for n in lossless if n in arms}
        bad = {n: v for n, v in bad.items() if v}
        counts = ", ".join(f"{n}: {arms[n]['exact_matches']}/{arms[n]['n']} exact" for n in lossless if n in arms)
        goals.append(_goal("G0-2 lossless", "FAIL" if bad else "PASS",
                           f"{counts}; unexplained divergences: {bad}" if bad
                           else f"{counts}; every divergence is a two-way tie between greedy's and the arm's "
                                f"token (they are the top-2, gap < {near_tie})"))

    tok = [p["tok_s"] for p in probes]
    thermal: dict[str, Any] = {"probe_tok_s": tok}
    if len(tok) >= 3:
        k = max(1, len(tok) // 3)
        first, last = mean(tok[:k]), mean(tok[-k:])
        thermal.update(first=first, last=last, drift=last / first - 1)
        thermal["worst_dip"] = min(tok) / first - 1
        ok = abs(thermal["drift"]) <= drift_tol
        goals.append(_goal("G0-3 thermal", "PASS" if ok else "FAIL",
                           f"probe {first:.1f} -> {last:.1f} tok/s ({thermal['drift']:+.1%}, tol {drift_tol:.0%}); "
                           f"worst single probe {min(tok):.1f} ({thermal['worst_dip']:+.1%}, informational)"))
    else:
        goals.append(_goal("G0-3 thermal", "SKIP", f"only {len(tok)} probes"))

    if reference is None:
        goals.append(_goal("G0-4 reference", "SKIP", "no --reference given"))
    else:
        shared = [p for p in problems if p["task_id"] in reference]
        mism = [p["task_id"] for p in shared
                if p["arms"][baseline]["pass"] != reference[p["task_id"]]["pass"]
                or (reference[p["task_id"]]["tokens"] is not None
                    and p["arms"][baseline]["tokens"] != reference[p["task_id"]]["tokens"])]
        status = "FAIL" if mism or not shared else "PASS"
        n_pass = sum(p["arms"][baseline]["pass"] for p in shared)
        n_ref = sum(reference[p["task_id"]]["pass"] for p in shared)
        goals.append(_goal("G0-4 reference", status,
                           f"{baseline} {n_pass}/{len(shared)} vs reference {n_ref}/{len(shared)}; "
                           f"mismatched pass or token count on: {mism}"))

    return {"meta": meta, "baseline": baseline, "n_problems": len(problems),
            "arms": arms, "thermal": thermal, "goalposts": goals}


def _fmt(x: Optional[float], spec: str) -> str:
    return "—" if x is None else format(x, spec)


def format_report(s: dict[str, Any]) -> str:
    env = s["meta"].get("env", {})
    cfg = s["meta"].get("config", {})
    lines = [
        f"Run: {s['n_problems']} problems | pool={cfg.get('pool')} | reps={cfg.get('reps')} | seed={cfg.get('seed')}",
        f"Machine: {env.get('chip', '?')} | power: {env.get('power', '?')} | torch {env.get('torch', '?')}",
        "",
        f"{'Arm':<20} {'pass@1':>12} {'tok/s':>7} {'speedup [95% CI]':>22} {'+fix/-brk':>10} {'p':>6} "
        f"{'exact':>7} {'tau_G2':>7} {'acc%':>6} {'draft ms':>8} {'G3/Q':>5}",
    ]
    for name, a in s["arms"].items():
        if name == s["baseline"]:
            sp, flips, p, exact = "baseline", "—", "—", "—"
        else:
            pt, lo, hi = a["speedup"]
            sp = f"{pt:.2f}x [{lo:.2f}, {hi:.2f}]"
            flips = f"+{a['fixed']}/-{a['broke']}"
            p = f"{a['mcnemar_p']:.3f}"
            exact = f"{a['exact_matches']}/{a['n']}"
        acc = None if a["accept_rate"] is None else 100 * a["accept_rate"]
        lines.append(
            f"{name:<20} {a['passes']:>3}/{a['n']:<3} ({100*a['pass_rate']:4.1f}%) {a['tok_s']:>7.1f} {sp:>22} "
            f"{flips:>10} {p:>6} {exact:>7} {_fmt(a['tau_g2'], '.2f'):>7} {_fmt(acc, '.1f'):>6} "
            f"{_fmt(a['draft_ms'], '.2f'):>8} {a['gear3_per_problem']:>5.1f}"
        )
    lines += ["", "Goalposts:"]
    for g in s["goalposts"]:
        lines.append(f"  [{g['status']:<4}] {g['name']}: {g['detail']}")
    return "\n".join(lines)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Summarize a harness run log.")
    ap.add_argument("runlog")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--near-tie", type=float, default=0.25,
                    help="top-2 logit gap below which a lossless divergence counts as an FP16 tie")
    ap.add_argument("--drift-tol", type=float, default=0.03)
    ap.add_argument("--reference", default=None, help="older results JSON to reproduce (e.g. results_1_5b_mote_v2_mbpp.json)")
    ap.add_argument("--reference-arm", default="Greedy")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--json", default=None, help="also write the summary as JSON here")
    args = ap.parse_args(argv)
    ref = load_reference(args.reference, args.reference_arm) if args.reference else None
    s = summarize(args.runlog, args.baseline, args.near_tie, args.drift_tol, ref, args.n_boot)
    print(format_report(s))
    if args.json:
        Path(args.json).write_text(json.dumps(s, indent=2, default=str))
    return 0 if all(g["status"] != "FAIL" for g in s["goalposts"]) else 1
