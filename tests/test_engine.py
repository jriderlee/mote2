"""Exact-equivalence tests for the Mote engine on a tiny FP32 CPU model.

These are the Stage 1 goalposts that do not need the real model:
  E1  cached greedy           == naive greedy
  E2  Gear 2 (any drafter)    == naive greedy                 (lossless)
  E3  Gear 3 (4D mask + KV)   == naive tree lookahead
  E4  bug reproduced: fix OFF => Unified != G3-only, with fewer forks
  E5  fix ON                  => Unified == G3-only, same forks
"""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tiny_model import PROMPTS, OracleDrafter, RandomDrafter, make_model, naive_decode  # noqa: E402

from lw_llm_lab.mote.engine import MoteEngine  # noqa: E402

MAX_NEW = 40
G3 = dict(h_high=1.6, beta_margin=0.5)            # ~ median entropy of this tiny model
EVERYWHERE_G2 = dict(h_low=1e9)                    # Gear 2 wherever Gear 3 does not fire


@pytest.fixture(scope="module")
def model():
    return make_model(0)


def ids(model, prompt, drafter=None, **cfg):
    eng = MoteEngine(model, eos_id=cfg.pop("eos_id", -1), drafter=drafter)
    return eng.generate(torch.tensor([prompt]), max_new_tokens=cfg.pop("max_new", MAX_NEW), trace=True, **cfg)


@pytest.mark.parametrize("prompt", PROMPTS)
def test_E1_cached_greedy_matches_naive(model, prompt):
    out = ids(model, prompt, enable_gear2=False, enable_gear3=False)
    assert out["ids"] == naive_decode(model, prompt, MAX_NEW)[0]


@pytest.mark.parametrize("prompt", PROMPTS)
@pytest.mark.parametrize("num_drafts", [1, 3, 4])
@pytest.mark.parametrize("wrong_from", [None, 0, 1, 2])
def test_E2_gear2_is_lossless(model, prompt, num_drafts, wrong_from):
    out = ids(model, prompt, OracleDrafter(model, wrong_from), enable_gear2=True, enable_gear3=False,
              num_drafts=num_drafts, **EVERYWHERE_G2)
    assert out["ids"] == naive_decode(model, prompt, MAX_NEW)[0]
    if wrong_from is None:
        assert out["accepted"] == out["drafted"] > 0, "oracle drafts must all be accepted"
    if wrong_from == 0:
        assert out["accepted"] == 0


@pytest.mark.parametrize("prompt", PROMPTS)
def test_E2_gear2_lossless_with_random_drafts(model, prompt):
    out = ids(model, prompt, RandomDrafter(1), enable_gear2=True, enable_gear3=False, num_drafts=4, **EVERYWHERE_G2)
    assert out["ids"] == naive_decode(model, prompt, MAX_NEW)[0]


@pytest.mark.parametrize("prompt", PROMPTS)
@pytest.mark.parametrize("K,D", [(2, 1), (2, 3), (2, 5), (3, 4)])
def test_E3_gear3_matches_naive_tree_lookahead(model, prompt, K, D):
    out = ids(model, prompt, enable_gear2=False, enable_gear3=True, num_branches=K, lookahead_depth=D, **G3)
    ref, ref_forks = naive_decode(model, prompt, MAX_NEW, gear3=True, h_high=G3["h_high"],
                                  beta=G3["beta_margin"], K=K, D=D)
    assert out["ids"] == ref
    assert [r[0] for r in out["trace"] if r[1] == 3] == ref_forks
    assert len(ref_forks) > 0, "scenario must actually fork"


REGIMES = {"fork_heavy": G3, "draft_heavy": dict(h_high=2.3, beta_margin=0.5)}


def _unified(model, prompt, fix, num_drafts, g3=G3):
    return ids(model, prompt, OracleDrafter(model), enable_gear2=True, enable_gear3=True,
               num_drafts=num_drafts, gear3_aware_acceptance=fix, **EVERYWHERE_G2, **g3)


def test_E4_bug_is_reproduced_without_fix(model):
    """With the old gating, accepted drafts skip Gear-3 positions: fewer forks, different output."""
    differs, fewer = 0, 0
    for prompt in PROMPTS:
        g3 = ids(model, prompt, enable_gear2=False, enable_gear3=True, **G3)
        old = _unified(model, prompt, fix=False, num_drafts=4)
        differs += old["ids"] != g3["ids"]
        fewer += old["gear3"] < g3["gear3"]
    assert differs > 0 and fewer > 0, "test scenario failed to exercise the bug"


@pytest.mark.parametrize("prompt", PROMPTS)
@pytest.mark.parametrize("num_drafts", [1, 2, 4])
@pytest.mark.parametrize("regime", list(REGIMES))
def test_E5_fix_makes_unified_equal_g3_only(model, prompt, num_drafts, regime):
    g3cfg = REGIMES[regime]
    g3 = ids(model, prompt, enable_gear2=False, enable_gear3=True, **g3cfg)
    new = _unified(model, prompt, fix=True, num_drafts=num_drafts, g3=g3cfg)
    assert new["ids"] == g3["ids"]
    assert [r[0] for r in new["trace"] if r[1] == 3] == [r[0] for r in g3["trace"] if r[1] == 3]


@pytest.mark.parametrize("regime", list(REGIMES))
def test_E5_scenarios_exercise_both_gears_and_the_cut(model, regime):
    """Guard against a vacuous E5: across prompts, Gear 2 must accept drafts,
    Gear 3 must fork, and the fix must actually trim at least one block."""
    outs = [_unified(model, p, fix=True, num_drafts=4, g3=REGIMES[regime]) for p in PROMPTS]
    assert sum(o["accepted"] for o in outs) > 0
    assert sum(o["gear3"] for o in outs) > 0
    assert sum(o["gear3_cuts"] for o in outs) > 0


@pytest.mark.parametrize("prompt", PROMPTS)
def test_E5_fix_with_imperfect_drafts(model, prompt):
    g3 = ids(model, prompt, enable_gear2=False, enable_gear3=True, **G3)
    new = ids(model, prompt, OracleDrafter(model, wrong_from=2), enable_gear2=True, enable_gear3=True,
              num_drafts=4, gear3_aware_acceptance=True, **EVERYWHERE_G2, **G3)
    assert new["ids"] == g3["ids"]


def test_trace_covers_each_position_exactly_once(model):
    """Every committed position outside a Gear-3 lookahead is gated exactly once,
    so G3-only and fixed Unified traces line up position by position."""
    for prompt in PROMPTS:
        for out in (ids(model, prompt, enable_gear2=False, enable_gear3=True, **G3),
                    _unified(model, prompt, fix=True, num_drafts=4)):
            covered = []
            for r in out["trace"]:
                covered += list(range(r[0], r[0] + 5)) if r[1] == 3 else [r[0]]
            # Gear-3 lookahead may be clipped by max_new_tokens at the end
            assert sorted(covered)[: out["tokens"]] == list(range(out["tokens"]))
            assert len(set(r[0] for r in out["trace"])) == len(out["trace"])


def test_eos_and_max_tokens(model):
    prompt = PROMPTS[0]
    greedy = naive_decode(model, prompt, MAX_NEW)[0]
    eos = greedy[11]
    ref = naive_decode(model, prompt, MAX_NEW, eos_id=eos)[0]
    assert ref[-1] == eos and len(ref) <= 12
    for cfg in (dict(enable_gear2=False, enable_gear3=False),
                dict(enable_gear2=True, enable_gear3=False, num_drafts=4, **EVERYWHERE_G2)):
        out = ids(model, prompt, OracleDrafter(model), eos_id=eos, **cfg)
        assert out["ids"] == ref
    g3 = ids(model, prompt, eos_id=eos, enable_gear2=False, enable_gear3=True, **G3)
    uni = ids(model, prompt, OracleDrafter(model), eos_id=eos, enable_gear2=True, enable_gear3=True,
              num_drafts=4, gear3_aware_acceptance=True, **EVERYWHERE_G2, **G3)
    assert uni["ids"] == g3["ids"]
    for n in (1, 2, 7):
        out = _unified(model, prompt, fix=True, num_drafts=4) if n == 7 else \
              ids(model, prompt, OracleDrafter(model), max_new=n, enable_gear2=True, enable_gear3=True,
                  num_drafts=4, gear3_aware_acceptance=True, **EVERYWHERE_G2, **G3)
        assert out["tokens"] <= max(n, MAX_NEW if n == 7 else n)


def test_gear2_requires_drafter(model):
    with pytest.raises(ValueError):
        MoteEngine(model, eos_id=-1).generate(torch.tensor([[1]]), enable_gear2=True)
