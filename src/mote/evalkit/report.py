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
  G1-1 fidelity      every arm also present in --reference-run produced the
                     same token IDs on every shared problem (engine port check)
  G1-2 equivalence   every arm that must equal a non-baseline arm (fixed
                     Unified -> G3-only) does, except classified FP16 ties
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any, Optional

from .runlog import read_runlog
from .divergence import EXPLAINED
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


def _explained(div: dict[str, Any], near_tie: float) -> bool:
    kind = div.get("kind")
    if kind in EXPLAINED - {"argmax_tie"}:
        return True
    if kind in (None, "argmax_tie", "argmax_mismatch"):      # None = Stage 0 log
        gap = div.get("top2_gap")
        return gap is not None and gap < near_tie and bool(_pair_is_top2(div))
    return False


def _goal(name: str, status: str, detail: str) -> dict[str, str]:
    return {"name": name, "status": status, "detail": detail}


def summarize(
    path: str | Path,
    baseline: Optional[str] = None,
    near_tie: float = 0.25,
    drift_tol: float = 0.03,
    reference: Optional[dict[int, dict[str, Any]]] = None,
    n_boot: int = 10_000,
    reference_run: Optional[str | Path] = None,
) -> dict[str, Any]:
    meta, problems, probes = read_runlog(path)
    problems.sort(key=lambda r: r["idx"])
    cfg = meta.get("config", {})
    baseline = baseline or cfg.get("baseline", "Greedy")
    # The baseline is trivially lossless w.r.t. itself; only audit the other arms.
    if "equivalences" in cfg:
        equiv = dict(cfg["equivalences"])
    else:  # Stage 0 logs: lossless arms must equal the baseline
        equiv = {n: baseline for n in cfg.get("lossless_arms", []) if n != baseline}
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
        a["gear3_cuts"] = sum(r.get("gear3_cuts", 0) for r in recs)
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
        if name in equiv:
            key = "equiv_diverges_at" if "equiv_diverges_at" in recs[0] else "diverges_at"
            a["equiv_ref"] = equiv[name]
            a["equiv_exact"] = sum(1 for r in recs if r.get(key) is None)
            a["equiv_divergences"] = [
                {"task_id": p["task_id"], "pos": r[key],
                 "kind": r.get("divergence", {}).get("kind"),
                 "top2_gap": r.get("divergence", {}).get("top2_gap"),
                 "pair_is_top2": _pair_is_top2(r.get("divergence", {})),
                 "explained": _explained(r.get("divergence", {}), near_tie)}
                for p, r in zip(problems, recs) if r.get(key) is not None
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

    def equiv_goal(name: str, members: list[str], ok_text: str) -> None:
        if not members:
            goals.append(_goal(name, "SKIP", "no arms claim this equivalence in this run"))
            return
        bad = {n: [d for d in arms[n]["equiv_divergences"] if not d["explained"]] for n in members}
        bad = {n: v for n, v in bad.items() if v}
        counts = "; ".join(
            f"{n} vs {arms[n]['equiv_ref']}: {arms[n]['equiv_exact']}/{arms[n]['n']} exact"
            + (f" (ties: {_kinds(arms[n]['equiv_divergences'])})" if arms[n]["equiv_divergences"] else "")
            for n in members)
        goals.append(_goal(name, "FAIL" if bad else "PASS",
                           f"{counts}; UNEXPLAINED: {bad}" if bad else f"{counts}; {ok_text}"))

    present = [n for n in equiv if n in arms]
    equiv_goal("G0-2 lossless", [n for n in present if equiv[n] == baseline],
               f"every divergence is an FP16 tie (top-2 pair, gap < {near_tie})")

    cool = [p for p in probes if p.get("type") == "cooldown"]
    probes = [p for p in probes if p.get("type") != "cooldown"]
    tok = [p["tok_s"] for p in probes]
    thermal: dict[str, Any] = {"probe_tok_s": tok}
    if cool:
        thermal["cooldown"] = {"checks": len(cool), "waits": sum(1 for c in cool if c["waited_s"] > 0),
                               "waited_s": sum(c["waited_s"] for c in cool),
                               "unrecovered": sum(1 for c in cool if not c["recovered"])}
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

    equiv_goal("G1-2 equivalence", [n for n in present if equiv[n] != baseline],
               "every divergence is a classified FP16 tie")

    if reference_run is None:
        goals.append(_goal("G1-1 fidelity", "SKIP", "no --reference-run given"))
    else:
        _, ref_probs, _ = read_runlog(reference_run)
        ref_by = {int(p["task_id"]): p for p in ref_probs}
        shared_arms = [n for n in names if ref_probs and n in ref_probs[0]["arms"]]
        compared, mism = 0, []
        for p in problems:
            rp = ref_by.get(int(p["task_id"]))
            if rp is None:
                continue
            for n in shared_arms:
                compared += 1
                if p["arms"][n]["ids"] != rp["arms"][n]["ids"]:
                    mism.append((p["task_id"], n))
        status = "FAIL" if mism or not compared else "PASS"
        goals.append(_goal("G1-1 fidelity", status,
                           f"{compared - len(mism)}/{compared} (problem, arm) pairs token-identical to "
                           f"{Path(reference_run).name} over arms {shared_arms}; mismatches: {mism[:20]}"))

    return {"meta": meta, "baseline": baseline, "n_problems": len(problems),
            "arms": arms, "thermal": thermal, "goalposts": goals}


def _kinds(divs: list[dict[str, Any]]) -> str:
    out: dict[str, int] = {}
    for d in divs:
        k = d["kind"] or "argmax"
        out[k] = out.get(k, 0) + 1
    return ", ".join(f"{k} x{v}" for k, v in sorted(out.items()))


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
        f"{'exact':>7} {'tau_G2':>7} {'acc%':>6} {'draft ms':>8} {'G3/Q':>5} {'cuts':>5}",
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
            f"{_fmt(a['draft_ms'], '.2f'):>8} {a['gear3_per_problem']:>5.1f} {a['gear3_cuts']:>5d}"
        )
    cd = s["thermal"].get("cooldown")
    if cd:
        lines += ["", f"Cool-down: {cd['checks']} checks, paused {cd['waits']} times for {cd['waited_s']:.0f} s total"
                      f"; {cd['unrecovered']} checks gave up before recovering"]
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
    ap.add_argument("--reference", default=None, help="older results JSON to reproduce (e.g. research/results/results_1_5b_mote_v2_mbpp.json)")
    ap.add_argument("--reference-arm", default="Greedy")
    ap.add_argument("--reference-run", default=None,
                    help="earlier run log; arms with the same name must have identical token IDs (G1-1)")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--json", default=None, help="also write the summary as JSON here")
    args = ap.parse_args(argv)
    ref = load_reference(args.reference, args.reference_arm) if args.reference else None
    s = summarize(args.runlog, args.baseline, args.near_tie, args.drift_tol, ref, args.n_boot, args.reference_run)
    print(format_report(s))
    if args.json:
        Path(args.json).write_text(json.dumps(s, indent=2, default=str))
    return 0 if all(g["status"] != "FAIL" for g in s["goalposts"]) else 1
