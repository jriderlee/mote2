import pytest

from lw_llm_lab.evalkit.stats import (
    bootstrap_speedup_ci,
    first_divergence,
    mcnemar_exact,
    paired_flips,
    speedup,
)


# --- McNemar exact (binomial test on discordant pairs) ---------------------

def test_mcnemar_matches_hand_calculation():
    # +3 / -1 was the "62% vs 58%" result: 2 * P(X <= 1 | n=4) = 2 * 5/16
    assert mcnemar_exact(3, 1) == pytest.approx(0.625)


def test_mcnemar_gsm8k_case():
    # +3 / -6: 2 * (1 + 9 + 36 + 84) / 512
    assert mcnemar_exact(3, 6) == pytest.approx(260 / 512)


def test_mcnemar_power_example_at_n257():
    # 15 vs 5 discordant pairs -> p ~= 0.041
    assert mcnemar_exact(15, 5) == pytest.approx(2 * 21700 / 2**20)


def test_mcnemar_is_symmetric_and_capped():
    assert mcnemar_exact(5, 15) == mcnemar_exact(15, 5)
    assert mcnemar_exact(1, 1) == 1.0
    assert mcnemar_exact(0, 0) == 1.0


def test_mcnemar_rejects_negative():
    with pytest.raises(ValueError):
        mcnemar_exact(-1, 2)


def test_paired_flips():
    base = [True, True, False, False, True]
    arm = [True, False, True, True, True]
    assert paired_flips(base, arm) == (2, 1)


def test_paired_flips_length_mismatch():
    with pytest.raises(ValueError):
        paired_flips([True], [True, False])


# --- Throughput ratio and its paired bootstrap CI -------------------------

def test_speedup_is_ratio_of_token_weighted_throughputs():
    # arm: 300 tok / 6 s = 50 tok/s; base: 300 tok / 10 s = 30 tok/s
    assert speedup([100, 200], [2.0, 4.0], [100, 200], [4.0, 6.0]) == pytest.approx(50 / 30)


def test_bootstrap_identical_arms_gives_degenerate_ci_at_one():
    tok, sec = [10, 20, 30], [1.0, 2.5, 2.0]
    assert bootstrap_speedup_ci(tok, sec, tok, sec, n_boot=500) == (1.0, 1.0, 1.0)


def test_bootstrap_constant_2x_gives_degenerate_ci_at_two():
    tok = [10, 20, 30, 40]
    point, lo, hi = bootstrap_speedup_ci(tok, [0.5, 1, 1.5, 2], tok, [1, 2, 3, 4], n_boot=500)
    assert (point, lo, hi) == pytest.approx((2.0, 2.0, 2.0))


def test_bootstrap_is_seeded_and_brackets_point():
    tok_a = [80, 120, 60, 200, 90, 150]
    sec_a = [2.0, 3.5, 1.4, 5.0, 2.6, 3.3]
    tok_b = [80, 120, 60, 200, 90, 150]
    sec_b = [2.6, 3.9, 2.1, 6.4, 2.7, 4.9]
    r1 = bootstrap_speedup_ci(tok_a, sec_a, tok_b, sec_b, n_boot=2000, seed=7)
    r2 = bootstrap_speedup_ci(tok_a, sec_a, tok_b, sec_b, n_boot=2000, seed=7)
    assert r1 == r2
    point, lo, hi = r1
    assert lo <= point <= hi
    assert lo < hi


def test_bootstrap_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        bootstrap_speedup_ci([1, 2], [1.0, 1.0], [1], [1.0])


# --- Token-ID divergence --------------------------------------------------

@pytest.mark.parametrize(
    "ref, other, expected",
    [
        ([1, 2, 3], [1, 2, 3], None),
        ([1, 2, 3], [1, 2, 4], 2),
        ([1, 2, 3], [9, 2, 3], 0),
        ([1, 2, 3], [1, 2], 2),        # other stopped early
        ([1, 2], [1, 2, 5], 2),        # other kept going
        ([], [], None),
    ],
)
def test_first_divergence(ref, other, expected):
    assert first_divergence(ref, other) == expected
