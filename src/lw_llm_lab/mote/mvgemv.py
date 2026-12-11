"""Multi-vector GEMV: y[k, out] = x[k, in] @ W[out, in]^T (+ b) for k = 1..8, in one Metal kernel.

Why: PyTorch-MPS uses a GEMV kernel for k=1 (streams weights at ~125-130 GB/s on
the M5) but a GEMM kernel for k >= 2 (~90-100 GB/s), so verifying k tokens costs
~38% more than decoding one. This kernel reads every weight element exactly once
whatever k is: each simdgroup (32 threads) owns 4 output rows, walks the input
dimension in half4 chunks, and multiplies each weight chunk against all k input
vectors (k is a compile-time constant, one kernel per k).

Accumulation order for output (j, row) does not depend on k, so in principle a
vector's result is the same whether it is computed alone or in a batch of 8.
`k_invariance` checks whether the compiled code actually honors that.
"""
from __future__ import annotations

import types
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_K = 8
ROWS_PER_SIMDGROUP = 4

_KERNEL = r"""
#include <metal_stdlib>
using namespace metal;

#define MV_KERNEL(K)                                                                        \
kernel void mv_k##K(device const half* x    [[buffer(0)]],                                 \
                    device const half* w    [[buffer(1)]],                                 \
                    device const half* b    [[buffer(2)]],                                 \
                    device half*       y    [[buffer(3)]],                                 \
                    device const int*  dims [[buffer(4)]],                                 \
                    uint gid  [[thread_position_in_grid]],                                 \
                    uint lane [[thread_index_in_simdgroup]]) {                             \
    const uint IN = (uint)dims[0];                                                         \
    const uint OUT = (uint)dims[1];                                                        \
    const int HAS_B = dims[2];                                                             \
    const uint row0 = (gid / 32) * 4;                                                      \
    if (row0 >= OUT) return;                                                               \
    float acc[4][K];                                                                       \
    for (int r = 0; r < 4; ++r) for (int j = 0; j < K; ++j) acc[r][j] = 0.0f;              \
    const uint n4 = IN / 4;                                                                \
    for (uint i = lane; i < n4; i += 32) {                                                 \
        float4 xv[K];                                                                      \
        for (int j = 0; j < K; ++j) xv[j] = float4(((device const half4*)(x + j * IN))[i]);\
        for (int r = 0; r < 4; ++r) {                                                      \
            float4 wv = float4(((device const half4*)(w + (row0 + r) * IN))[i]);           \
            for (int j = 0; j < K; ++j) acc[r][j] += dot(wv, xv[j]);                       \
        }                                                                                  \
    }                                                                                      \
    for (int r = 0; r < 4; ++r) {                                                          \
        float bias = HAS_B ? float(b[row0 + r]) : 0.0f;                                    \
        for (int j = 0; j < K; ++j) {                                                      \
            float s = simd_sum(acc[r][j]);                                                 \
            if (lane == 0) y[j * OUT + row0 + r] = half(s + bias);                         \
        }                                                                                  \
    }                                                                                      \
}
MV_KERNEL(1)
MV_KERNEL(2)
MV_KERNEL(3)
MV_KERNEL(4)
MV_KERNEL(5)
MV_KERNEL(6)
MV_KERNEL(7)
MV_KERNEL(8)
"""


class MVGemv:
    """Callable (x[k,in], W[out,in], b[out]|None) -> y[k,out] for 1 <= k <= 8.

    backend="metal": the real kernel (MPS only).
    backend="reference": same interface, computed with torch in fp32 (for CPU tests of the plumbing).
    """

    def __init__(self, backend: str = "metal", min_k: int = 1):
        self.backend = backend
        self.min_k = min_k
        self.device_type = "mps" if backend == "metal" else "cpu"
        self._dims: dict[tuple[int, int, int], torch.Tensor] = {}
        self._dummy: Optional[torch.Tensor] = None
        self._group_size_ok = True
        self.calls = 0
        self.enabled = True          # harness flips this per arm; disabled -> plain F.linear
        if backend == "metal":
            self.lib = torch.mps.compile_shader(_KERNEL)

    def applicable(self, x: torch.Tensor, w: torch.Tensor) -> bool:
        rows = x.numel() // x.shape[-1]
        return (self.enabled and x.device.type == self.device_type and x.dtype == w.dtype == torch.float16
                and self.min_k <= rows <= MAX_K and w.shape[1] % 4 == 0
                and w.shape[0] % ROWS_PER_SIMDGROUP == 0)

    def __call__(self, x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
        k, n_in = x.shape
        n_out = w.shape[0]
        self.calls += 1
        if self.backend == "reference":
            y = x.float() @ w.float().t()
            if b is not None:
                y = y + b.float()
            return y.to(torch.float16)
        x = x.contiguous()
        key = (n_in, n_out, int(b is not None))
        dims = self._dims.get(key)
        if dims is None:
            dims = self._dims[key] = torch.tensor(list(key), dtype=torch.int32, device=x.device)
        if b is None:
            if self._dummy is None:
                self._dummy = torch.zeros(1, dtype=torch.float16, device=x.device)
            b = self._dummy
        y = torch.empty(k, n_out, dtype=torch.float16, device=x.device)
        fn = getattr(self.lib, f"mv_k{k}")
        threads = 32 * n_out // ROWS_PER_SIMDGROUP
        if self._group_size_ok:
            try:
                fn(x, w, b, y, dims, threads=threads, group_size=256)
                return y
            except TypeError:
                self._group_size_ok = False
        fn(x, w, b, y, dims, threads=threads)
        return y

    def linear(self, x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Drop-in for F.linear: uses the kernel when applicable, F.linear otherwise."""
        if not self.applicable(x, w):
            return F.linear(x, w, b)
        rows = x.numel() // x.shape[-1]
        y = self(x.reshape(rows, x.shape[-1]), w, b)
        return y.reshape(*x.shape[:-1], w.shape[0])


def patch_linears(model: nn.Module, mv: MVGemv) -> Callable[[], None]:
    """Route every nn.Linear's forward through mv.linear. Returns an undo function."""
    patched = []
    for mod in model.modules():
        if isinstance(mod, nn.Linear):
            def fwd(self, x, _mv=mv):
                return _mv.linear(x, self.weight, self.bias)
            mod.forward = types.MethodType(fwd, mod)
            patched.append(mod)

    def undo():
        for mod in patched:
            del mod.forward
    return undo


def self_test(mv: MVGemv, shapes: list[tuple[int, int]], device: Any, tol: float = 2e-2,
              bias_shapes: Optional[set] = None, seed: int = 0) -> list[dict]:
    """Kernel vs F.linear (fp32 reference) for every shape and k; plus bitwise k-invariance."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for (n_out, n_in) in shapes:
        w = (torch.randn(n_out, n_in, generator=g) * 0.02).to(device=device, dtype=torch.float16)
        b = None
        if bias_shapes and (n_out, n_in) in bias_shapes:
            b = (torch.randn(n_out, generator=g) * 0.02).to(device=device, dtype=torch.float16)
        x8 = torch.randn(MAX_K, n_in, generator=g).to(device=device, dtype=torch.float16)
        ref = F.linear(x8.float(), w.float(), None if b is None else b.float())
        y8 = mv(x8, w, b)
        worst = 0.0
        invariant = True
        for k in range(1, MAX_K + 1):
            yk = mv(x8[:k].contiguous(), w, b)
            err = ((yk.float() - ref[:k]).abs().max() / ref[:k].abs().max()).item()
            worst = max(worst, err)
            invariant &= bool(torch.equal(yk, y8[:k]))
        out.append({"shape": (n_out, n_in), "bias": b is not None, "max_rel_err": worst,
                    "ok": worst <= tol, "k_invariant": invariant})
    return out
