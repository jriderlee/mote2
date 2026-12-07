import numpy as np
import pytest

from lw_llm_lab import kernelbench as kb


def test_n_copies():
    assert kb.n_copies(466_000_000) == 1
    assert kb.n_copies(27_525_120) == 10
    assert kb.n_copies(786_432) == 326
    assert kb.n_copies(10, cap=512) == 512


def test_rel_err():
    ref = np.array([[1.0, -2.0]], dtype=np.float32)
    assert kb.rel_err(ref.astype(np.float16), ref) == 0.0
    assert kb.rel_err(np.array([[1.0, -1.0]], dtype=np.float16), ref) == pytest.approx(0.5)


def _row(b, shape, k, ms, status="ok"):
    return {"backend": b, "shape": shape, "k": k, "ms": ms, "status": status}


def test_pass_equivalent_and_goalpost():
    shapes = [((4, 4), 2), ((8, 4), 1)]
    rows = [_row("torch", (4, 4), 1, 1.0), _row("torch", (8, 4), 1, 2.0),
            _row("torch", (4, 4), 2, 1.5), _row("torch", (8, 4), 2, 3.0),
            _row("fast", (4, 4), 2, 1.0), _row("fast", (8, 4), 2, 2.1),
            _row("broken", (4, 4), 2, None, "WRONG"), _row("broken", (8, 4), 2, 1.0)]
    pe = kb.pass_equivalent(rows, shapes)
    assert pe["torch"][1] == pytest.approx(4.0)
    assert pe["torch"][2] == pytest.approx(6.0)
    assert pe["fast"][2] == pytest.approx(4.1)
    assert pe["broken"][2] is None, "a wrong kernel must not get a pass-equivalent time"
    old = kb.QWEN_SHAPES
    try:
        kb.QWEN_SHAPES[:] = shapes
        status, detail = kb.goalpost(rows)
    finally:
        kb.QWEN_SHAPES[:] = old
    assert status == "PASS" and "fast" in detail


def test_torch_backend_on_cpu_end_to_end():
    pytest.importorskip("torch")
    shapes = [((256, 128), 3), ((128, 256), 1)]
    rows = kb.bench([kb.TorchBackend("cpu")], shapes=shapes, ks=(1, 2), iters=3, warmup=1,
                    target_bytes=1e6, log=lambda s: None)
    assert len(rows) == 4 and all(r["status"] == "ok" and r["rel_err"] < 1e-2 for r in rows)
    assert all(r["copies"] == kb.n_copies(256 * 128 * 2, 1e6) or r["copies"] == kb.n_copies(128 * 256 * 2, 1e6)
               for r in rows)
    text = kb.format_bench(rows, ks=(1, 2), shapes=shapes)
    assert "Pass-equivalent" in text and "torch" in text


def test_wrong_kernel_is_never_timed():
    pytest.importorskip("torch")

    class Broken(kb.TorchBackend):
        name = "broken"

        def run(self, x, w):
            return super().run(x, w) * 2

        def time(self, *a, **k):
            raise AssertionError("must not time a wrong kernel")

    rows = kb.bench([Broken("cpu")], shapes=[((64, 128), 1)], ks=(1,), iters=2, warmup=1,
                    target_bytes=1e5, log=lambda s: None)
    assert rows[0]["status"] == "WRONG" and rows[0]["ms"] is None


def test_kernel_source_reads_each_weight_once():
    """Static check on the Metal source: the weight load sits outside the per-vector loop."""
    src = kb.MV_SOURCE
    w_load = src.index("float4 wv")
    j_loop_after = src.index("for (int j = 0; j < K; ++j) acc[r][j] += dot(wv, xv[j]);")
    assert w_load < j_loop_after
    assert src.count("(w + (row0 + r) * IN)") == 1
