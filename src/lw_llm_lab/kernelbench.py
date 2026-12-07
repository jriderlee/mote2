"""Stage 2b: which kernel can multiply k = 1..8 vectors by a weight matrix at GEMV speed?

Backends (each optional except torch):
  torch      F.linear on MPS (what the engine uses today)
  mlx_mm     MLX matmul  x @ W.T
  mlx_mv_r1  custom Metal multi-vector GEMV, 1 output row per simdgroup
  mlx_mv_r4  same, 4 rows per simdgroup (re-uses each x load for 4 rows)

Fairness:
  * weights are rotated through enough distinct copies (~256 MB) that they cannot
    sit in the on-chip cache; inside the real model every layer's weights are new
  * every backend's output is checked against an FP32 reference before it is timed;
    a wrong kernel is reported, never timed
"""
from __future__ import annotations

import math
import time
from typing import Any, Callable, Optional

import numpy as np

# (out_features, in_features), count per forward pass of Qwen2.5-1.5B (from the Stage 2a profile)
QWEN_SHAPES: list[tuple[tuple[int, int], int]] = [
    ((1536, 1536), 56), ((256, 1536), 56), ((8960, 1536), 56), ((1536, 8960), 28), ((151936, 1536), 1),
]

MV_SOURCE = """
    uint sg = thread_position_in_grid.x / 32;
    uint lane = thread_index_in_simdgroup;
    uint row0 = sg * R;
    float acc[R][K];
    for (int r = 0; r < R; ++r) for (int j = 0; j < K; ++j) acc[r][j] = 0.0f;
    for (uint i = lane; i < IN / 4; i += 32) {
        float4 xv[K];
        for (int j = 0; j < K; ++j) xv[j] = float4(((const device half4*)(x + j * IN))[i]);
        for (int r = 0; r < R; ++r) {
            float4 wv = float4(((const device half4*)(w + (row0 + r) * IN))[i]);
            for (int j = 0; j < K; ++j) acc[r][j] += dot(wv, xv[j]);
        }
    }
    for (int r = 0; r < R; ++r) {
        for (int j = 0; j < K; ++j) {
            float s = simd_sum(acc[r][j]);
            if (lane == 0) y[j * OUT + row0 + r] = half(s);
        }
    }
"""


def n_copies(weight_bytes: int, target_bytes: float = 256e6, cap: int = 512) -> int:
    return max(1, min(cap, math.ceil(target_bytes / weight_bytes)))


def rel_err(y: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(y.astype(np.float32) - ref)) / (np.max(np.abs(ref)) + 1e-12))


def pass_equivalent(rows: list[dict], shapes=QWEN_SHAPES) -> dict[str, dict[int, Optional[float]]]:
    """Linear-layer ms per forward pass = sum over shapes of count x ms. None if any shape missing/wrong."""
    counts = {s: c for s, c in shapes}
    out: dict[str, dict[int, Optional[float]]] = {}
    by: dict[tuple[str, int], dict[tuple[int, int], dict]] = {}
    for r in rows:
        by.setdefault((r["backend"], r["k"]), {})[tuple(r["shape"])] = r
    for (b, k), d in by.items():
        ok = all(s in d and d[s]["ms"] is not None for s in counts)
        out.setdefault(b, {})[k] = sum(counts[s] * d[s]["ms"] for s in counts) if ok else None
    return out


# ---------------------------------------------------------------- backends

class TorchBackend:
    name = "torch"

    def __init__(self, device: str):
        import torch
        import torch.nn.functional as F
        self.torch, self.F, self.device = torch, F, device

    def sync(self):
        if self.device == "mps":
            self.torch.mps.synchronize()

    def prepare(self, w: np.ndarray, copies: int):
        t = self.torch.from_numpy(w).to(self.device)
        return [t] + [t.clone() for _ in range(copies - 1)]

    def make_x(self, x: np.ndarray):
        return self.torch.from_numpy(x).to(self.device)

    def run(self, x, w):
        return self.F.linear(x, w)

    def to_numpy(self, y) -> np.ndarray:
        return y.float().cpu().numpy()

    def time(self, x, ws, iters, warmup) -> float:
        for i in range(warmup):
            self.run(x, ws[i % len(ws)])
        self.sync()
        t0 = time.perf_counter()
        for i in range(iters):
            self.run(x, ws[i % len(ws)])
        self.sync()
        return (time.perf_counter() - t0) * 1e3 / iters


class MLXMatmulBackend:
    name = "mlx_mm"

    def __init__(self):
        import mlx.core as mx
        self.mx = mx

    def prepare(self, w: np.ndarray, copies: int):
        return [self.mx.array(w) for _ in range(copies)]      # distinct buffers

    def make_x(self, x: np.ndarray):
        return self.mx.array(x)

    def run(self, x, w):
        return self.mx.matmul(x, w.T)

    def to_numpy(self, y) -> np.ndarray:
        return np.array(y.astype(self.mx.float32))

    def time(self, x, ws, iters, warmup) -> float:
        mx = self.mx
        mx.eval([self.run(x, ws[i % len(ws)]) for i in range(warmup)])
        t0 = time.perf_counter()
        mx.eval([self.run(x, ws[i % len(ws)]) for i in range(iters)])
        return (time.perf_counter() - t0) * 1e3 / iters


class MLXMultiVecBackend(MLXMatmulBackend):
    def __init__(self, rows_per_simdgroup: int):
        super().__init__()
        self.R = rows_per_simdgroup
        self.name = f"mlx_mv_r{rows_per_simdgroup}"
        self.kernel = self.mx.fast.metal_kernel(
            name=f"multivec_gemv_r{rows_per_simdgroup}", input_names=["x", "w"], output_names=["y"],
            source=MV_SOURCE)

    def run(self, x, w):
        k, n_in = x.shape
        n_out = w.shape[0]
        assert n_in % 128 == 0 and n_out % self.R == 0
        return self.kernel(
            inputs=[x, w], template=[("K", k), ("R", self.R), ("IN", n_in), ("OUT", n_out)],
            grid=(32 * n_out // self.R, 1, 1), threadgroup=(256, 1, 1),
            output_shapes=[(k, n_out)], output_dtypes=[self.mx.float16])[0]


def available_backends(device: str, log: Callable[[str], None] = print) -> list[Any]:
    backs: list[Any] = [TorchBackend(device)]
    try:
        backs.append(MLXMatmulBackend())
    except Exception as e:  # noqa: BLE001
        log(f"MLX not available ({e!r}); skipping MLX backends")
        return backs
    for r in (1, 4):
        try:
            backs.append(MLXMultiVecBackend(r))
        except Exception as e:  # noqa: BLE001
            log(f"custom kernel r{r} unavailable: {e!r}")
    return backs


# ---------------------------------------------------------------- driver

def bench(backends, shapes=QWEN_SHAPES, ks=(1, 2, 4, 8), iters=50, warmup=10, tol=2e-2, seed=0,
          target_bytes=256e6, log: Callable[[str], None] = print) -> list[dict]:
    rng = np.random.default_rng(seed)
    rows = []
    for (shape, count) in shapes:
        n_out, n_in = shape
        w = (rng.standard_normal((n_out, n_in), dtype=np.float32) * 0.02).astype(np.float16)
        wbytes = w.nbytes
        copies = n_copies(wbytes, target_bytes)
        xs = {k: rng.standard_normal((k, n_in), dtype=np.float32).astype(np.float16) for k in ks}
        refs = {k: xs[k].astype(np.float32) @ w.astype(np.float32).T for k in ks}
        for be in backends:
            log(f"  {shape} x{count}  {be.name}  ({copies} weight copies)")
            try:
                ws = be.prepare(w, copies)
            except Exception as e:  # noqa: BLE001
                log(f"    prepare failed: {e!r}")
                continue
            for k in ks:
                row = {"backend": be.name, "shape": shape, "count_per_pass": count, "k": k,
                       "copies": copies, "ms": None, "gb_s": None, "rel_err": None, "status": "ok"}
                try:
                    x = be.make_x(xs[k])
                    row["rel_err"] = rel_err(be.to_numpy(be.run(x, ws[0])), refs[k])
                    if row["rel_err"] > tol:
                        row["status"] = "WRONG"
                    else:
                        row["ms"] = be.time(x, ws, iters, warmup)
                        row["gb_s"] = wbytes / (row["ms"] / 1e3) / 1e9
                except Exception as e:  # noqa: BLE001
                    row["status"] = f"error: {e!r}"[:200]
                rows.append(row)
            del ws
    return rows


def format_bench(rows: list[dict], ks=(1, 2, 4, 8), shapes=QWEN_SHAPES) -> str:
    backends = list(dict.fromkeys(r["backend"] for r in rows))
    by = {(r["backend"], tuple(r["shape"]), r["k"]): r for r in rows}
    L = ["Per matrix: ms and GB/s (weights rotated to defeat the cache)"]
    head = f"{'shape':<15}{'backend':<11}" + "".join(f"{'k=' + str(k) + ' ms':>11}{'GB/s':>6}" for k in ks)
    for shape, _ in shapes:
        L += ["", head]
        for b in backends:
            cells = []
            for k in ks:
                r = by.get((b, shape, k))
                if r is None:
                    cells.append(f"{'—':>11}{'':>6}")
                elif r["ms"] is None:
                    cells.append(f"{r['status'][:10]:>11}{'':>6}")
                else:
                    cells.append(f"{r['ms']:>11.3f}{r['gb_s']:>6.0f}")
            L.append(f"{str(shape):<15}{b:<11}" + "".join(cells))
    pe = pass_equivalent(rows, shapes)
    base = pe.get("torch", {}).get(1)
    L += ["", "Pass-equivalent linear-layer time (sum of count x ms), and vs torch k=1:",
          f"{'backend':<11}" + "".join(f"{'k=' + str(k):>16}" for k in ks)]
    for b in backends:
        cells = []
        for k in ks:
            v = pe.get(b, {}).get(k)
            cells.append(f"{'—':>16}" if v is None else f"{v:>9.2f} ({v / base:.2f}x)" if base else f"{v:>16.2f}")
        L.append(f"{b:<11}" + "".join(cells))
    return "\n".join(L)


def goalpost(rows: list[dict], tol: float = 0.10) -> tuple[str, str]:
    pe = pass_equivalent(rows)
    base = pe.get("torch", {}).get(1)
    if base is None:
        return "FAIL", "no torch k=1 baseline"
    cands = [(v, b) for b, d in pe.items() if (v := d.get(2)) is not None]
    if not cands:
        return "FAIL", "no backend produced a correct k=2 result"
    best, who = min(cands)
    status = "PASS" if best <= base * (1 + tol) else "FAIL"
    return status, (f"best k=2: {who} {best:.2f} ms vs torch k=1 {base:.2f} ms "
                    f"({best / base - 1:+.1%}, need <= +{tol:.0%})")
