"""Paired statistics for comparing decoding arms on the *same* problems.

Every arm is run on identical problems, so comparisons are paired:
- pass@1 differences use the exact McNemar test (a binomial test on the
  discordant pairs: problems one arm fixed and the other broke).
- throughput ratios use a paired percentile bootstrap that resamples problems.
"""
from __future__ import annotations

import random
from math import comb
from typing import Optional, Sequence


def mcnemar_exact(fixed: int, broke: int) -> float:
    """Two-sided exact McNemar p-value.

    Under H0 (arms equally accurate) each discordant pair is a fair coin flip,
    so p = 2 * P(X <= min(fixed, broke)) with X ~ Binomial(fixed + broke, 1/2).
    """
    if fixed < 0 or broke < 0:
        raise ValueError("counts must be non-negative")
    n = fixed + broke
    if n == 0:
        return 1.0
    k = min(fixed, broke)
    tail = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2.0 * tail)


def paired_flips(baseline: Sequence[bool], arm: Sequence[bool]) -> tuple[int, int]:
    """(fixed, broke): problems the arm passes and baseline fails, and vice versa."""
    if len(baseline) != len(arm):
        raise ValueError("paired lists must have equal length")
    fixed = sum(1 for b, a in zip(baseline, arm) if a and not b)
    broke = sum(1 for b, a in zip(baseline, arm) if b and not a)
    return fixed, broke


def _check_lengths(*seqs: Sequence) -> int:
    n = len(seqs[0])
    if n == 0 or any(len(s) != n for s in seqs):
        raise ValueError("all sequences must be non-empty and the same length")
    return n


def speedup(
    arm_tokens: Sequence[float],
    arm_secs: Sequence[float],
    base_tokens: Sequence[float],
    base_secs: Sequence[float],
) -> float:
    """Ratio of token-weighted throughputs: (sum tok / sum s)_arm / (sum tok / sum s)_base."""
    _check_lengths(arm_tokens, arm_secs, base_tokens, base_secs)
    return (sum(arm_tokens) / sum(arm_secs)) / (sum(base_tokens) / sum(base_secs))


def bootstrap_speedup_ci(
    arm_tokens: Sequence[float],
    arm_secs: Sequence[float],
    base_tokens: Sequence[float],
    base_secs: Sequence[float],
    n_boot: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """(point, lo, hi) for the speedup, via a paired percentile bootstrap over problems."""
    n = _check_lengths(arm_tokens, arm_secs, base_tokens, base_secs)
    point = speedup(arm_tokens, arm_secs, base_tokens, base_secs)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        at = asec = bt = bsec = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            at += arm_tokens[i]
            asec += arm_secs[i]
            bt += base_tokens[i]
            bsec += base_secs[i]
        draws.append((at / asec) / (bt / bsec))
    draws.sort()
    lo = draws[int((alpha / 2) * n_boot)]
    hi = draws[max(0, int((1 - alpha / 2) * n_boot) - 1)]
    # Snap float noise so degenerate cases report exactly the point estimate.
    if abs(lo - point) < 1e-12:
        lo = point
    if abs(hi - point) < 1e-12:
        hi = point
    return point, lo, hi


def first_divergence(ref: Sequence[int], other: Sequence[int]) -> Optional[int]:
    """Index of the first differing token, or None if the sequences are identical.

    If one sequence is a strict prefix of the other, the divergence is at the
    shorter length (one arm stopped while the other kept generating).
    """
    for i, (x, y) in enumerate(zip(ref, other)):
        if x != y:
            return i
    if len(ref) != len(other):
        return min(len(ref), len(other))
    return None
