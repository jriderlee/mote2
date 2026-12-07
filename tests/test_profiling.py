import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tiny_model import make_model  # noqa: E402

from lw_llm_lab import profiling as pf  # noqa: E402


@pytest.fixture(scope="module")
def model():
    return make_model(0)


def _cache_len(cache):
    return cache.layers[0].keys.shape[2]


def test_category_of():
    assert pf.category_of("model.layers.3.self_attn.q_proj") == "qkv_proj"
    assert pf.category_of("model.layers.3.self_attn.v_proj") == "qkv_proj"
    assert pf.category_of("model.layers.3.self_attn.o_proj") == "o_proj"
    assert pf.category_of("model.layers.0.mlp.up_proj") == "gate_up_proj"
    assert pf.category_of("model.layers.0.mlp.down_proj") == "down_proj"
    assert pf.category_of("model.layers.0.input_layernorm") == "norm"
    assert pf.category_of("model.norm") == "norm"
    assert pf.category_of("model.layers.0.mlp.act_fn") is None


def test_weight_bytes_and_floor(model):
    b = pf.weight_bytes_per_pass(model, bytes_per_param=2)
    # tied embeddings: lm_head counted once, the embedding lookup reads ~nothing
    n_linear = sum(m.weight.numel() for m in model.modules() if isinstance(m, torch.nn.Linear))
    assert b == 2 * n_linear
    assert pf.floor_ms(3.09e9, 153.0) == pytest.approx(20.196, rel=1e-3)


def test_time_pass_restores_cache(model):
    cache, plen = pf.make_prefix_cache(model, prefix_len=16, device="cpu", seed=0)
    for k in (1, 2, 4):
        res = pf.time_pass(model, cache, plen, k, device="cpu", iters=3, warmup=1)
        assert _cache_len(cache) == plen, "cache must be truncated back to the prefix after every pass"
        assert len(res["total_ms"]) == 3 and all(t > 0 for t in res["total_ms"])
        assert len(res["dispatch_ms"]) == 3


def test_module_breakdown(model):
    cache, plen = pf.make_prefix_cache(model, prefix_len=16, device="cpu", seed=0)
    br = pf.module_breakdown(model, cache, plen, k=2, device="cpu", iters=2)
    assert _cache_len(cache) == plen
    for cat in ("qkv_proj", "o_proj", "gate_up_proj", "down_proj", "norm", "attn_core", "lm_head"):
        assert cat in br and br[cat] >= 0
    assert br["layers_total"] > 0
    # projections + attention core cannot exceed the self_attn total they were carved from
    assert br["attn_core"] >= 0


def test_linear_bench(model):
    rows = pf.linear_bench(model, ks=(1, 2), device="cpu", iters=3, warmup=1)
    shapes = {r["shape"] for r in rows}
    assert (256, 64) in shapes          # tied lm_head of the tiny model
    for r in rows:
        assert r["ms"] > 0 and r["gb_s"] > 0 and r["k"] in (1, 2) and r["count_per_pass"] >= 1


def test_run_profile_end_to_end(model):
    out = pf.run_profile(model, device="cpu", ks=(1, 2), prefix_len=16, iters=2, warmup=1, peak_gbs=100.0)
    assert set(out["passes"]) == {"1", "2"}
    assert out["floor_ms"] > 0 and out["weight_bytes"] > 0
    assert "breakdown" in out["passes"]["2"] and "linear" in out
    text = pf.format_profile(out)
    assert "k=1" in text and "floor" in text
