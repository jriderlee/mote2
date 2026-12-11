"""Tree verification: exact-equivalence tests on the tiny FP32 model."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tiny_model import (  # noqa: E402
    PROMPTS, OracleDrafter, RandomTreeDrafter, TreeOracle, make_model, naive_decode,
)

from lw_llm_lab.mote.core import TokenConditionedMTP, compact_kv_cache  # noqa: E402
from lw_llm_lab.mote.engine import DraftContext, MoteEngine, MTPDrafter  # noqa: E402
from lw_llm_lab.mote.tree import PRESETS, TreeSpec, chain  # noqa: E402

MAX_NEW = 40
G2 = dict(enable_gear2=True, enable_gear3=False, h_low=1e9)
G3 = dict(h_high=1.6, beta_margin=0.5)


@pytest.fixture(scope="module")
def model():
    return make_model(0)


def run(model, prompt, drafter, **cfg):
    eng = MoteEngine(model, eos_id=cfg.pop("eos_id", -1), drafter=drafter)
    return eng.generate(torch.tensor([prompt]), max_new_tokens=cfg.pop("max_new", MAX_NEW), trace=True, **cfg)


def test_chain4_tree_reproduces_chain_d4(model):
    for p in PROMPTS:
        a = run(model, p, TreeOracle(model), num_drafts=4, **G2)
        b = run(model, p, TreeOracle(model), tree="chain4", **G2)
        assert a["ids"] == b["ids"]
        assert (a["accepted"], a["drafted"], a["gear2"]) == (b["accepted"], b["drafted"], b["gear2"])


@pytest.mark.parametrize("tree", list(PRESETS))
@pytest.mark.parametrize("prompt", PROMPTS)
def test_tree_gear2_is_lossless(model, tree, prompt):
    out = run(model, prompt, TreeOracle(model), tree=tree, **G2)
    assert out["ids"] == naive_decode(model, prompt, MAX_NEW)[0]
    assert out["accepted"] > 0


@pytest.mark.parametrize("tree", ["w2d4", "w3d3"])
@pytest.mark.parametrize("prompt", PROMPTS)
def test_acceptance_through_second_branch(model, tree, prompt):
    """True token is the drafter's rank-1 guess at depth 1: accepted path uses non-contiguous slots."""
    out = run(model, prompt, TreeOracle(model, swap_depth1=True), tree=tree, **G2)
    assert out["ids"] == naive_decode(model, prompt, MAX_NEW)[0]
    assert out["accepted"] > 0, "second-branch acceptance must happen"


@pytest.mark.parametrize("prompt", PROMPTS)
def test_random_tree_drafts_lossless(model, prompt):
    out = run(model, prompt, RandomTreeDrafter(3), tree="w2d4", **G2)
    assert out["ids"] == naive_decode(model, prompt, MAX_NEW)[0]


@pytest.mark.parametrize("regime", [dict(h_high=1.6, beta_margin=0.5), dict(h_high=2.3, beta_margin=0.5)])
@pytest.mark.parametrize("prompt", PROMPTS)
def test_tree_unified_with_fix_equals_g3_only(model, prompt, regime):
    g3 = run(model, prompt, None, enable_gear2=False, enable_gear3=True, **regime)
    for drafter in (TreeOracle(model), TreeOracle(model, swap_depth1=True)):
        u = run(model, prompt, drafter, tree="w2d4", enable_gear2=True, enable_gear3=True, h_low=1e9,
                gear3_aware_acceptance=True, **regime)
        assert u["ids"] == g3["ids"]
        assert [r[0] for r in u["trace"] if r[1] == 3] == [r[0] for r in g3["trace"] if r[1] == 3]


def test_tree_eos_and_short_budgets(model):
    prompt = PROMPTS[0]
    eos = naive_decode(model, prompt, MAX_NEW)[0][9]
    ref = naive_decode(model, prompt, MAX_NEW, eos_id=eos)[0]
    assert run(model, prompt, TreeOracle(model), tree="w2d4", eos_id=eos, **G2)["ids"] == ref
    for n in (1, 2, 3, 5, 6):          # below max_depth+1 the engine falls back to the chain
        out = run(model, prompt, TreeOracle(model), tree="w2d4", max_new=n, **G2)
        assert out["ids"] == naive_decode(model, prompt, n)[0]


def test_tree_requires_tree_drafter(model):
    with pytest.raises(ValueError):
        run(model, PROMPTS[0], OracleDrafter(model).__call__, tree="w2d4", **G2)


def test_mtp_draft_tree_chain_equals_mtp_draft(model):
    torch.manual_seed(1)
    mtp = TokenConditionedMTP(64).eval()
    for p in mtp.parameters():
        p.data.normal_(0, 0.3)
    ids = torch.arange(256)
    d = MTPDrafter(mtp, model.model.embed_tokens, ids, model.lm_head.weight)
    h = torch.randn(64)
    with torch.inference_mode():
        ctx = DraftContext(torch.tensor([[1]]), [])
        assert d.draft_tree(h, 5, chain(4), ctx) == d(h, 5, 4, ctx)
        out = d.draft_tree(h, 5, PRESETS["w3d3"], ctx)
    assert len(out) == 7 and len({out[0], out[1], out[2]}) == 3      # distinct depth-1 siblings


def test_compact_kv_cache_moves_scattered_slots():
    class Layer:
        def __init__(self, t):
            self.keys, self.values = t.clone(), t.clone() + 100

    class Cache:
        def __init__(self, t):
            self.layers = [Layer(t), Layer(t)]

    t = torch.arange(10.0).view(1, 1, 10, 1)
    c = compact_kv_cache(Cache(t), keep_start=4, src_slots=[6, 9])
    assert c.layers[0].keys.flatten().tolist() == [0, 1, 2, 3, 6, 9]
    assert c.layers[1].values.flatten().tolist() == [100, 101, 102, 103, 106, 109]
    c = compact_kv_cache(Cache(t), keep_start=4, src_slots=[4, 5])          # contiguous: plain truncate
    assert c.layers[0].keys.flatten().tolist() == [0, 1, 2, 3, 4, 5]
    c = compact_kv_cache(Cache(t), keep_start=4, src_slots=[])
    assert c.layers[0].keys.flatten().tolist() == [0, 1, 2, 3]
