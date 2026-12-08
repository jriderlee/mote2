"""Mote-on-MLX invariants on a tiny random Qwen2 (no download): Gear 2 must reproduce Gear-1 greedy
token-for-token, whatever the drafter proposes, and the KV-cache trim must leave a cache that
continues exactly like one that never saw the rejected tokens."""
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from mlx_lm.models.qwen2 import Model, ModelArgs  # noqa: E402

from lw_llm_lab.mote.mote_mlx import DRAFTER_KEYS, MLXDrafter, MoteMLXEngine  # noqa: E402

H, V = 64, 512


def tiny_model(seed=0):
    mx.random.seed(seed)
    args = ModelArgs(model_type="qwen2", hidden_size=H, num_hidden_layers=2, intermediate_size=128,
                     num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=V,
                     tie_word_embeddings=True)
    m = Model(args)
    m.set_dtype(mx.float32)
    mx.eval(m.parameters())
    return m


def drafter(model, seed=1, scale=0.05):
    mx.random.seed(seed)
    shapes = {"norm_h.weight": (H,), "norm_e.weight": (H,), "fuse.weight": (H, 2 * H),
              "ffn_norm.weight": (H,), "w1.weight": (2 * H, H), "w2.weight": (H, 2 * H)}
    w = {k: (mx.ones(s) if len(s) == 1 else scale * mx.random.normal(s)) for k, s in shapes.items()}
    assert set(w) == set(DRAFTER_KEYS)
    ids = mx.arange(0, V, 2, dtype=mx.int32)
    return MLXDrafter(w, model.model.embed_tokens, ids, dtype=mx.float32)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gear2_equals_greedy(seed):
    model = tiny_model(seed)
    eng = MoteMLXEngine(model, eos_id=V + 1, drafter=drafter(model, seed + 10))   # no EOS: run to the end
    prompt = [3, 17, 42, 99, 7]
    g = eng.generate(prompt, max_new_tokens=40, enable_gear2=False)
    m = eng.generate(prompt, max_new_tokens=40, enable_gear2=True, num_drafts=4, h_low=1e9)
    assert m["ids"] == g["ids"]
    assert m["tokens"] == 40
    assert m["gear2"] > 0 and m["drafted"] > m["accepted"]   # rejections happened, so trims were exercised


def test_oracle_drafter_accepts_everything():
    """A drafter that proposes greedy's own continuation must be fully accepted."""
    model = tiny_model(3)
    eng = MoteMLXEngine(model, eos_id=V + 1, drafter=drafter(model))
    prompt = [5, 6, 7]
    ref = eng.generate(prompt, max_new_tokens=30, enable_gear2=False)["ids"]

    class Oracle:
        def draft(self, h_last, t0, m):
            i = self.pos[0]
            return mx.array(ref[i + 1:i + 1 + m], dtype=mx.int32)

    oracle = Oracle()
    stats = {}
    eng.drafter = oracle
    out = []
    oracle.pos = [0]
    for tok in eng.stream(prompt, max_new_tokens=30, enable_gear2=True, h_low=1e9, stats=stats):
        out.append(tok)
        oracle.pos[0] = len(out)
    assert out == ref
    assert stats["accepted"] == stats["drafted"]


def test_trim_matches_fresh_cache():
    model = tiny_model(4)
    eng = MoteMLXEngine(model, eos_id=V + 1)
    a, b = make_prompt_cache(model), make_prompt_cache(model)
    eng._forward(mx.array([1, 2, 3, 4]), a)
    eng._forward(mx.array([9, 8, 7]), a)              # rejected tail
    eng.trim_cache(a, 3)
    eng._forward(mx.array([1, 2, 3, 4]), b)
    ha = eng._forward(mx.array([11, 12]), a)
    hb = eng._forward(mx.array([11, 12]), b)
    assert mx.allclose(ha, hb, atol=1e-5).item()
    assert a[0].offset == b[0].offset == 6
