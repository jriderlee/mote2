"""Plumbing tests for the multi-vector GEMV integration, using the CPU reference backend.
The Metal kernel itself is checked on the Mac by mvgemv.self_test before any measurement."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch.nn.functional as F  # noqa: E402
from tiny_model import PROMPTS, OracleDrafter, make_model, naive_decode  # noqa: E402

from lw_llm_lab.mote import mvgemv  # noqa: E402
from lw_llm_lab.mote.engine import MoteEngine  # noqa: E402


def test_kernel_source_defines_k1_to_k8():
    for k in range(1, 9):
        assert f"MV_KERNEL({k})" in mvgemv._KERNEL
    assert "simd_sum" in mvgemv._KERNEL and "HAS_B" in mvgemv._KERNEL


def test_applicability_rules():
    mv = mvgemv.MVGemv("reference")
    w = torch.zeros(8, 16, dtype=torch.float16)
    assert mv.applicable(torch.zeros(1, 16, dtype=torch.float16), w)
    assert mv.applicable(torch.zeros(1, 8, 16, dtype=torch.float16), w)          # [batch, seq, in]
    assert not mv.applicable(torch.zeros(9, 16, dtype=torch.float16), w)         # prefill-sized
    assert not mv.applicable(torch.zeros(2, 16, dtype=torch.float32), w.float())  # not fp16
    assert not mv.applicable(torch.zeros(2, 16, dtype=torch.float16), torch.zeros(6, 16, dtype=torch.float16))
    assert not mvgemv.MVGemv("reference", min_k=2).applicable(torch.zeros(1, 16, dtype=torch.float16), w)


def test_linear_matches_F_linear_with_and_without_bias():
    mv = mvgemv.MVGemv("reference")
    g = torch.Generator().manual_seed(0)
    w = torch.randn(64, 32, generator=g).half()
    b = torch.randn(64, generator=g).half()
    for shape in [(1, 32), (3, 32), (1, 5, 32), (12, 32)]:
        x = torch.randn(*shape, generator=g).half()
        for bias in (None, b):
            ref = F.linear(x.float(), w.float(), None if bias is None else bias.float())
            got = mv.linear(x, w, bias)
            assert got.shape == ref.shape
            assert torch.allclose(got.float(), ref, atol=2e-2, rtol=1e-2)


def test_self_test_report_structure():
    rep = mvgemv.self_test(mvgemv.MVGemv("reference"), [(64, 32), (8, 16)], "cpu", bias_shapes={(8, 16)})
    assert [r["shape"] for r in rep] == [(64, 32), (8, 16)]
    assert all(r["ok"] for r in rep) and rep[1]["bias"] and not rep[0]["bias"]
    assert all("k_invariant" in r for r in rep)


def test_patch_and_undo_on_tiny_model():
    model = make_model(0).half()
    mv = mvgemv.MVGemv("reference")
    x = torch.tensor([[5, 17, 42, 7]])
    with torch.inference_mode():
        ref = model(x).logits.float()
        undo = mvgemv.patch_linears(model, mv)
        mv.calls = 0
        model(x[:, :3])                         # prefill of 3 rows -> kernel path (<= 8 rows)
        assert mv.calls > 0
        got = model(x).logits.float()
        undo()
        back = model(x).logits.float()
    assert torch.allclose(got, ref, atol=5e-2, rtol=5e-2)
    assert torch.equal(back, ref), "undo must restore the original forwards exactly"


def test_engine_with_reference_kernel_stays_lossless():
    """The engine with every linear (incl. lm_head) routed through the kernel path:
    Gear 2 must still equal greedy computed the same way, and Gear 3 + fix must equal G3-only."""
    model = make_model(0)                          # fp32: reference kernel path not applicable -> F.linear
    mv = mvgemv.MVGemv("reference")
    eng = MoteEngine(model, -1, OracleDrafter(model), linear_fn=mv.linear)
    p = torch.tensor([PROMPTS[1]])
    g = eng.generate(p, max_new_tokens=30, enable_gear2=False, enable_gear3=False)
    assert g["ids"] == naive_decode(model, PROMPTS[1], 30)[0]
    g2 = eng.generate(p, max_new_tokens=30, enable_gear2=True, enable_gear3=False, num_drafts=4, h_low=1e9)
    assert g2["ids"] == g["ids"]


def test_engine_default_linear_is_F_linear():
    assert MoteEngine(make_model(0), -1).linear_fn is F.linear
