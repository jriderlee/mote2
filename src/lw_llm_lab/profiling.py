"""Where does one forward pass spend its time? (Stage 2a)

Three measurements, each at k = 1, 2, 4, 8 new tokens on top of a fixed prefix cache:

1. total vs dispatch time. MPS runs work asynchronously: Python *submits* kernels
   and returns, the GPU executes later. `dispatch_ms` is how long the Python call
   takes to return (no sync); `total_ms` includes waiting for the GPU. If dispatch
   is close to total, the pass is bound by Python/kernel-launch overhead, not by
   memory bandwidth.
2. per-module breakdown. Hooks synchronize before and after every module, so each
   category's time is exact but the sum is inflated by the syncs. Use it for
   *relative* shares and for how each category changes from k=1 to k=2.
3. linear bench. Each distinct weight matrix alone, at each k: achieved GB/s =
   weight bytes / time. Compared to the chip's peak bandwidth this says whether a
   matmul is bandwidth-bound (near peak) or kernel-bound (far below).
"""
from __future__ import annotations

import re
import statistics as st
import time
from typing import Any, Callable, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mote.core import truncate_kv_cache

_CATS = [
    (re.compile(r"\.(q_proj|k_proj|v_proj)$"), "qkv_proj"),
    (re.compile(r"\.o_proj$"), "o_proj"),
    (re.compile(r"\.(gate_proj|up_proj)$"), "gate_up_proj"),
    (re.compile(r"\.down_proj$"), "down_proj"),
    (re.compile(r"(layernorm|\.norm)$"), "norm"),
]


def category_of(name: str) -> Optional[str]:
    for pat, cat in _CATS:
        if pat.search(name):
            return cat
    return None


def _sync(device: Any) -> None:
    if str(device) == "mps":
        torch.mps.synchronize()


def weight_bytes_per_pass(model: nn.Module, bytes_per_param: int = 2) -> int:
    """Bytes of weights streamed by one decode pass: every Linear (incl. lm_head) once.
    The embedding lookup reads one row per token, so it is ignored."""
    seen: set[int] = set()
    total = 0
    for m in model.modules():
        if isinstance(m, nn.Linear) and id(m.weight) not in seen:
            seen.add(id(m.weight))
            total += m.weight.numel() * bytes_per_param
    return total


def floor_ms(weight_bytes: float, peak_gbs: float) -> float:
    return weight_bytes / (peak_gbs * 1e9) * 1e3


def make_prefix_cache(model: nn.Module, prefix_len: int, device: Any, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    vocab = model.config.vocab_size
    ids = torch.randint(0, vocab, (1, prefix_len), generator=g).to(device)
    with torch.inference_mode():
        out = model.model(input_ids=ids, use_cache=True)
    return out.past_key_values, prefix_len


def _one_pass(model, cache, k, device, lm_head_w, linear=F.linear):
    ids = torch.randint(0, model.config.vocab_size, (1, k), device=device)
    out = model.model(input_ids=ids, past_key_values=cache, use_cache=True)
    return linear(out.last_hidden_state[0], lm_head_w)   # engine computes logits for all k rows


def time_pass(model, cache, prefix_len, k, device, iters=20, warmup=5, linear=F.linear) -> dict[str, list[float]]:
    lm_head_w = model.lm_head.weight
    total, dispatch = [], []
    with torch.inference_mode():
        for i in range(warmup + iters):
            _sync(device)
            t0 = time.perf_counter()
            _one_pass(model, cache, k, device, lm_head_w, linear)
            t1 = time.perf_counter()
            _sync(device)
            t2 = time.perf_counter()
            truncate_kv_cache(cache, prefix_len)
            if i >= warmup:
                dispatch.append((t1 - t0) * 1e3)
                total.append((t2 - t0) * 1e3)
    return {"total_ms": total, "dispatch_ms": dispatch}


def module_breakdown(model, cache, prefix_len, k, device, iters=10, linear=F.linear) -> dict[str, float]:
    """Median ms per category per pass, with a device sync around every hooked module."""
    acc: dict[str, list[float]] = {}
    starts: dict[int, float] = {}
    handles = []

    def pre(mod, *_):
        _sync(device)
        starts[id(mod)] = time.perf_counter()

    def post_for(cat):
        def post(mod, *_):
            _sync(device)
            acc_cur[cat] = acc_cur.get(cat, 0.0) + (time.perf_counter() - starts[id(mod)]) * 1e3
        return post

    for name, mod in model.named_modules():
        cat = category_of(name)
        if name.endswith("self_attn"):
            cat = "self_attn_total"
        elif re.search(r"\.layers\.\d+$", name):
            cat = "layers_total"
        if cat:
            handles.append(mod.register_forward_pre_hook(pre))
            handles.append(mod.register_forward_hook(post_for(cat)))
    lm_head_w = model.lm_head.weight
    try:
        with torch.inference_mode():
            for _ in range(iters + 1):
                acc_cur: dict[str, float] = {}
                ids = torch.randint(0, model.config.vocab_size, (1, k), device=device)
                out = model.model(input_ids=ids, past_key_values=cache, use_cache=True)
                h = out.last_hidden_state[0]
                _sync(device)
                t0 = time.perf_counter()
                linear(h, lm_head_w)
                _sync(device)
                acc_cur["lm_head"] = (time.perf_counter() - t0) * 1e3
                truncate_kv_cache(cache, prefix_len)
                for c, v in acc_cur.items():
                    acc.setdefault(c, []).append(v)
    finally:
        for h in handles:
            h.remove()
    med = {c: st.median(v[1:]) for c, v in acc.items()}   # drop the first (warmup) pass
    proj = med.get("qkv_proj", 0.0) + med.get("o_proj", 0.0)
    med["attn_core"] = max(0.0, med.get("self_attn_total", 0.0) - proj)
    return med


def linear_bench(model, ks: Sequence[int], device, iters=50, warmup=10) -> list[dict[str, Any]]:
    """Each distinct Linear weight shape alone, using the model's real module (bias included)."""
    reps: dict[tuple[int, int], tuple[str, nn.Linear]] = {}
    counts: dict[tuple[int, int], int] = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            shape = tuple(m.weight.shape)
            counts[shape] = counts.get(shape, 0) + 1
            reps.setdefault(shape, (name, m))
    rows = []
    with torch.inference_mode():
        for shape, (name, mod) in reps.items():
            wbytes = mod.weight.numel() * mod.weight.element_size()
            for k in ks:
                x = torch.randn(k, shape[1], device=device, dtype=mod.weight.dtype)
                for _ in range(warmup):
                    mod(x)
                _sync(device)
                t0 = time.perf_counter()
                for _ in range(iters):
                    mod(x)
                _sync(device)
                ms = (time.perf_counter() - t0) * 1e3 / iters
                rows.append({"shape": shape, "example": name, "count_per_pass": counts[shape], "k": k,
                             "ms": ms, "gb_s": wbytes / (ms / 1e3) / 1e9})
    return rows


def run_profile(model, device, ks=(1, 2, 4, 8), prefix_len=128, iters=20, warmup=5,
                peak_gbs=153.0, breakdown_iters=10, log: Callable[[str], None] = lambda s: None,
                linear=F.linear) -> dict[str, Any]:
    wb = weight_bytes_per_pass(model, bytes_per_param=next(model.parameters()).element_size())
    out: dict[str, Any] = {"ks": list(ks), "prefix_len": prefix_len, "peak_gbs": peak_gbs,
                           "weight_bytes": wb, "floor_ms": floor_ms(wb, peak_gbs), "passes": {}}
    cache, plen = make_prefix_cache(model, prefix_len, device)
    for k in ks:
        log(f"timing k={k}...")
        t = time_pass(model, cache, plen, k, device, iters, warmup, linear)
        b = module_breakdown(model, cache, plen, k, device, breakdown_iters, linear)
        out["passes"][str(k)] = {
            "total_ms_median": st.median(t["total_ms"]), "dispatch_ms_median": st.median(t["dispatch_ms"]),
            "total_ms": t["total_ms"], "dispatch_ms": t["dispatch_ms"], "breakdown": b,
        }
    log("linear bench...")
    out["linear"] = linear_bench(model, ks, device, iters=max(10, iters), warmup=warmup)
    return out


def format_profile(p: dict[str, Any]) -> str:
    ks = p["ks"]
    base = p["passes"][str(ks[0])]["total_ms_median"]
    L = [f"Weights streamed per pass: {p['weight_bytes'] / 1e9:.2f} GB -> bandwidth floor "
         f"{p['floor_ms']:.1f} ms at {p['peak_gbs']:.0f} GB/s peak", "",
         f"{'k':>3} {'total ms':>9} {'vs k=1':>7} {'dispatch ms':>12} {'dispatch/total':>15} {'% peak BW':>11}"]
    for k in ks:
        r = p["passes"][str(k)]
        L.append(f"{k:>3} {r['total_ms_median']:>9.2f} {r['total_ms_median'] / base:>6.2f}x "
                 f"{r['dispatch_ms_median']:>12.2f} {r['dispatch_ms_median'] / r['total_ms_median']:>14.0%} "
                 f"{p['floor_ms'] / r['total_ms_median']:>10.0%}")
    cats = ["qkv_proj", "o_proj", "attn_core", "gate_up_proj", "down_proj", "norm", "lm_head", "layers_total"]
    L += ["", "Per-category ms per pass (synced around every module; use for shares and k-deltas):",
          f"{'category':<14}" + "".join(f"{'k=' + str(k):>9}" for k in ks) + f"{'k2-k1':>9}"]
    for c in cats:
        vals = [p["passes"][str(k)]["breakdown"].get(c, 0.0) for k in ks]
        delta = (vals[1] - vals[0]) if len(vals) > 1 else 0.0
        L.append(f"{c:<14}" + "".join(f"{v:>9.2f}" for v in vals) + f"{delta:>+9.2f}")
    L += ["", "Linear bench (one matrix alone): ms and achieved GB/s",
          f"{'shape':<16}{'x/pass':>7}" + "".join(f"{'k=' + str(k) + ' ms':>11}{'GB/s':>7}" for k in ks)]
    by: dict[tuple, dict[int, dict]] = {}
    for r in p["linear"]:
        by.setdefault(tuple(r["shape"]), {})[r["k"]] = r
    for shape, rk in by.items():
        cnt = next(iter(rk.values()))["count_per_pass"]
        L.append(f"{str(shape):<16}{cnt:>7}" + "".join(f"{rk[k]['ms']:>11.3f}{rk[k]['gb_s']:>7.0f}" for k in ks))
    return "\n".join(L)
