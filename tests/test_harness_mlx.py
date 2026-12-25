"""run_harness_mlx.py end to end on tiny random models. Skipped where mote_mlx cannot import (not an Apple Silicon Mac)."""
import importlib.util
import json
from pathlib import Path

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
try:
    from mote import mlx_backend
except ImportError as e:
    pytest.skip(str(e), allow_module_level=True)

from mlx_lm.models.qwen2 import Model, ModelArgs  # noqa: E402

from mote.evalkit.report import summarize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
V = 512


def tiny(seed, layers):
    mx.random.seed(seed)
    m = Model(ModelArgs(model_type="qwen2", hidden_size=64, num_hidden_layers=layers, intermediate_size=128,
                        num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=V, tie_word_embeddings=True))
    m.set_dtype(mx.float32)
    mx.eval(m.parameters())
    return m


class Tok:
    eos_token_id = V - 1

    def apply_chat_template(self, messages, add_generation_prompt=True):
        return [ord(c) % 500 for c in messages[0]["content"]][:24]

    def decode(self, ids, skip_special_tokens=True):
        return "```python\ndef f():\n    return 1\n```"


@pytest.mark.parametrize("pool,n", [("tune", 3), ("test", 5)])
def test_every_arm_equals_greedy(tmp_path, monkeypatch, pool, n):
    spec = importlib.util.spec_from_file_location("run_harness_mlx", ROOT / "scripts/run_harness_mlx.py")
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)
    model = tiny(0, 2)
    shapes = {"norm_h.weight": (64,), "norm_e.weight": (64,), "fuse.weight": (64, 128), "ffn_norm.weight": (64,),
              "w1.weight": (128, 64), "w2.weight": (64, 128)}
    w = {k: (mx.ones(s) if len(s) == 1 else 0.05 * mx.random.normal(s)) for k, s in shapes.items()}
    drafter = mlx_backend.MLXDrafter(w, model.model.embed_tokens, mx.arange(0, V, 2, dtype=mx.int32), dtype=mx.float32)
    monkeypatch.setattr(mlx_backend, "load_mote_mlx",
                        lambda *a, **k: (mlx_backend.MoteMLXEngine(model, V - 1, drafter), Tok()))
    import mlx_lm
    monkeypatch.setattr(mlx_lm, "load", lambda *a, **k: (tiny(1, 1), Tok()))
    base = {"tune": 0, "test": 100}
    monkeypatch.setattr(rh.mbpp, "load_problems", lambda p, limit=None: [
        {"task_id": base[p] + i, "prompt": "x" * (3 + 7 * i), "test_list": ["assert f() == 1"], "test_imports": [],
         "split": p} for i in range(5)][:limit])
    out = tmp_path / "run.jsonl"
    rh.main(["--pool", pool, *(["--limit", "3"] if pool == "tune" else []), "--reps", "1", "--max-new-tokens", "24",
             "--arms", "Greedy,Greedy_MLXLM,Mote_G2_D4,Draft05B_D2,Draft05B_D4", "--out", str(out)])
    s = summarize(out, n_boot=100)
    assert s["n_problems"] == n
    for arm in ("Greedy_MLXLM", "Mote_G2_D4", "Draft05B_D2", "Draft05B_D4"):
        assert s["arms"][arm]["exact_matches"] == n, arm
    assert json.loads(out.read_text().splitlines()[0])["config"]["draft_model_id"] == rh.DRAFT_MODEL_ID
