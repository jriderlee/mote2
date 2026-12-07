"""Explain why two runs that should be identical produced different tokens.

Each engine trace has one record per gated token position (see mote/engine.py):
  [pos, gear, entropy, margin]                                gear 1, 2 or 4
  [pos, 3, entropy, margin, winner, score_gap, first_tok]     Gear-3 fork

The first differing *token* can come after the decision that caused it (a fork
that picked a different branch whose first tokens happen to agree), so we walk
both traces in position order up to the token divergence and find the first
*decision* that differs:

  gate_tie          Gear 3 fired in one run but not the other, and entropy or
                    margin sat within eps of its threshold (FP16 noise can flip it)
  gate_mismatch     same, but far from the thresholds -> unexplained (a bug)
  branch_score_tie  both forked, chose different winners, and the winner's
                    score lead was within eps_score in either run
  branch_mismatch   same with a clear lead -> unexplained
  argmax            every decision agreed; the tokens themselves differ, so the
                    caller re-scores the prefix to check for a top-2 logit tie
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

EXPLAINED = {"argmax_tie", "gate_tie", "branch_score_tie"}


def _near(rec: Sequence, cfg: dict, eps_h: float, eps_m: float) -> bool:
    return abs(rec[2] - cfg["h_high"]) < eps_h or abs(rec[3] - cfg["beta_margin"]) < eps_m


def classify_decisions(
    ref_trace: Optional[list], arm_trace: Optional[list], pos: int, cfg: dict,
    eps_h: float = 0.02, eps_m: float = 0.01, eps_score: float = 0.01,
) -> dict[str, Any]:
    if ref_trace is None or arm_trace is None:
        return {"kind": "no_trace"}
    ref = {int(r[0]): r for r in ref_trace if r[0] <= pos}
    arm = {int(r[0]): r for r in arm_trace if r[0] <= pos}
    for q in sorted(set(ref) & set(arm)):
        a, b = ref[q], arm[q]
        fa, fb = a[1] == 3, b[1] == 3
        if fa != fb:
            near = _near(a, cfg, eps_h, eps_m) or _near(b, cfg, eps_h, eps_m)
            return {"kind": "gate_tie" if near else "gate_mismatch", "decision_pos": q,
                    "ref": list(a[:4]), "arm": list(b[:4])}
        if fa and fb and (a[4] != b[4] or a[6] != b[6]):
            tie = min(a[5], b[5]) < eps_score
            return {"kind": "branch_score_tie" if tie else "branch_mismatch", "decision_pos": q,
                    "ref_score_gap": a[5], "arm_score_gap": b[5]}
    return {"kind": "argmax"}
