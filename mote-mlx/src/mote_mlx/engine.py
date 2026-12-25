"""Mote on 4-bit Apple MLX: Gear 1 (greedy) + Gear 2 (D4 chain draft-and-verify).

Port of the Gear-1/Gear-2 path of mote.engine.MoteEngine (Gear 3 and tree
verification were retired, and mvgemv is not needed: MLX's quantized matmul has
no k=1 -> k=2 cliff). The base model is an mlx-lm 4-bit Qwen2.5; the drafter is
the trained TokenConditionedMTP, loaded from mote_drafter_mlx.safetensors
(written by scripts/export_mlx_drafter.py in the main repository; bundled here).

Losslessness contract (same as the PyTorch engine): every emitted token is the
base model's argmax given the emitted prefix. Gear 2 drafts d1..dm, verifies
[t0, d1..dm] in one forward, accepts the longest prefix where the model's argmax
equals the draft, trims the rejected tail from the KV cache, and reuses the
block's hidden state / logits at the first unaccepted row (no wasted pass).
Differences from Gear-1 greedy can only come from the k=5 vs k=1 kernels
rounding differently at near-ties.

Host syncs: one per loop iteration. In a Gear-2 burst the draft chain, the
verify forward, the block argmax and the block entropies are one lazy graph,
evaluated together; the gate for the next iteration reads the entropy already
computed for the row it continues from.
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Iterator, Optional

import mlx.core as mx
import mlx.nn as nn

MLX_MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
DRAFTER_PATH = str(Path(__file__).with_name("mote_drafter_mlx.safetensors"))   # bundled with the package
DRAFTER_KEYS = ("norm_h.weight", "norm_e.weight", "fuse.weight", "ffn_norm.weight", "w1.weight", "w2.weight")
EPS = 1e-6


def load_drafter(path: str) -> tuple[dict[str, mx.array], mx.array, dict[str, str]]:
    tensors, meta = mx.load(path, return_metadata=True)
    weights = {k: tensors[k] for k in DRAFTER_KEYS}
    return weights, tensors["shortlist_ids"].astype(mx.int32), meta


def _embedding_rows(embed: nn.Module, ids: mx.array) -> mx.array:
    """Rows `ids` of a (possibly quantized) embedding table, dequantized once."""
    if isinstance(embed, nn.QuantizedEmbedding):
        return mx.dequantize(embed.weight[ids], embed.scales[ids],
                             None if embed.biases is None else embed.biases[ids],
                             embed.group_size, embed.bits)
    return embed.weight[ids]


class MLXDrafter:
    """TokenConditionedMTP in MLX + the frequency shortlist lm_head (dequantized once at startup)."""

    def __init__(self, weights: dict[str, mx.array], embed: nn.Module, shortlist_ids: mx.array,
                 dtype: mx.Dtype = mx.float16, shortlist_weight: Optional[mx.array] = None,
                 quantized_head: bool = True):
        self.dtype = dtype
        w = {k: v.astype(dtype) for k, v in weights.items()}
        self.norm_h, self.norm_e, self.ffn_norm = w["norm_h.weight"], w["norm_e.weight"], w["ffn_norm.weight"]
        self.fuse_t, self.w1_t, self.w2_t = w["fuse.weight"].T, w["w1.weight"].T, w["w2.weight"].T
        self.embed = embed
        self.shortlist_ids = shortlist_ids
        sw = shortlist_weight if shortlist_weight is not None else _embedding_rows(embed, shortlist_ids)
        self.shortlist_weight_t = sw.astype(dtype).T                   # [H, S]
        self.shortlist_weight = sw.astype(dtype)
        mx.eval(self.fuse_t, self.w1_t, self.w2_t, self.shortlist_weight_t, self.shortlist_weight)
        # 4-bit shortlist head: the 12,288 packed rows of the base model's own tied lm_head (~10 MB),
        # so drafting reads 4x fewer bytes and scores tokens with the verifier's exact weights.
        self.q_head = None
        if quantized_head and isinstance(embed, nn.QuantizedEmbedding) and shortlist_weight is None:
            self.q_head = (embed.weight[shortlist_ids], embed.scales[shortlist_ids],
                           None if embed.biases is None else embed.biases[shortlist_ids],
                           embed.group_size, embed.bits)
            mx.eval(*[a for a in self.q_head[:3] if a is not None])
        self._compiled: dict[int, Any] = {}

    def step(self, h_prev: mx.array, tok_emb: mx.array) -> mx.array:
        hn = mx.fast.rms_norm(h_prev, self.norm_h, EPS)
        en = mx.fast.rms_norm(tok_emb, self.norm_e, EPS)
        h = h_prev + mx.concatenate([hn, en], axis=-1) @ self.fuse_t
        return h + nn.silu(mx.fast.rms_norm(h, self.ffn_norm, EPS) @ self.w1_t) @ self.w2_t

    def head(self, h: mx.array) -> mx.array:
        """Shortlist logits [S] for one hidden state."""
        if self.q_head is not None:
            w, sc, b, gs, bits = self.q_head
            return mx.quantized_matmul(h[None], w, sc, b, transpose=True, group_size=gs, bits=bits)[0]
        return h @ self.shortlist_weight_t

    def _chain(self, m: int):
        def chain(h_last: mx.array, t0: mx.array) -> mx.array:
            h, prev, out = h_last.astype(self.dtype), t0, []
            for _ in range(m):
                h = self.step(h, self.embed(prev.reshape(1))[0].astype(self.dtype))
                prev = self.shortlist_ids[mx.argmax(self.head(h), axis=-1)]
                out.append(prev)
            return mx.stack(out)
        return chain

    def draft(self, h_last: mx.array, t0: mx.array, m: int) -> mx.array:
        """Lazy [m] int32 draft chain t0 -> d1 -> ... -> dm (no host sync)."""
        fn = self._compiled.get(m)
        if fn is None:
            fn = self._compiled[m] = mx.compile(self._chain(m))
        return fn(h_last, t0)


def _argmax_entropy(logits: mx.array) -> tuple[mx.array, mx.array]:
    """Row-wise argmax and Shannon entropy (FP32) of [k, V] logits, lazily."""
    lf = logits.astype(mx.float32)
    logp = lf - mx.logsumexp(lf, axis=-1, keepdims=True)
    ent = -(mx.exp(logp) * logp).sum(axis=-1)
    return mx.argmax(logits, axis=-1), ent


class MoteMLXEngine:
    def __init__(self, model: nn.Module, eos_id: int, drafter: Optional[MLXDrafter] = None):
        self.model = model
        self.eos_id = int(eos_id)
        self.drafter = drafter
        self._tied = getattr(getattr(model, "args", None), "tie_word_embeddings", True)

    # ------------------------------------------------------------------ helpers
    def _logits(self, h: mx.array) -> mx.array:
        if self._tied:
            return self.model.model.embed_tokens.as_linear(h)
        return self.model.lm_head(h)

    def _forward(self, ids: mx.array, cache: list) -> mx.array:
        """[k] token ids -> [k, H] final (post-norm) hidden states, cache extended by k."""
        return self.model.model(ids[None], cache=cache)[0]

    @staticmethod
    def trim_cache(cache: list, n: int) -> None:
        """Roll the KV cache back by n tokens (mlx-lm KVCache.trim just moves `offset`;
        the next write overwrites the stale slots)."""
        if n > 0:
            for c in cache:
                c.trim(n)

    # ------------------------------------------------------------------ decode
    def stream(self, prompt_ids: list[int], max_new_tokens: int = 384, enable_gear2: bool = True,
               num_drafts: int = 4, h_low: float = 0.8, time_drafts: bool = False,
               stats: Optional[dict] = None, cache: Optional[list] = None) -> Iterator[int]:
        """Yield generated token ids as soon as they are committed. Counters go into `stats`.

        cache: an existing KV cache to continue (multi-turn chat). `prompt_ids` is then only the
        tokens not yet in it. On return the cache holds an exact prefix of prompt + emitted tokens:
        everything emitted, except that a final EOS (or, in Gear 1, the last emitted token never
        being forwarded) may be missing. Callers read `cache[0].offset` to know how much is cached.
        """
        from mlx_lm.models.cache import make_prompt_cache

        if enable_gear2 and self.drafter is None:
            raise ValueError("enable_gear2=True needs a drafter")
        st = stats if stats is not None else {}
        st.update(gear1=0, gear2=0, drafted=0, accepted=0, draft_sec=0.0, verify_k_hist={})
        eos = self.eos_id
        if cache is None:
            cache = make_prompt_cache(self.model)
        if not prompt_ids:
            raise ValueError("prompt_ids must hold at least one uncached token")
        st["prefill"] = len(prompt_ids)

        h = self._forward(mx.array(prompt_ids), cache)
        h_last = h[-1]
        am, ent = _argmax_entropy(self._logits(h_last[None]))
        mx.eval(h_last, am, ent)
        cur_tok, cur_ent = int(am.item()), float(ent.item())
        n = 0
        while n < max_new_tokens:
            remaining = max_new_tokens - n
            t0 = cur_tok
            if enable_gear2 and cur_ent < h_low and remaining >= 2:
                # ---------------- GEAR 2: draft-and-verify burst ----------------
                if t0 == eos:
                    yield t0
                    return
                st["gear2"] += 1
                m = min(num_drafts, remaining - 1)
                drafts = self.drafter.draft(h_last, mx.array(t0, dtype=mx.int32), m)
                if time_drafts:      # extra sync, only for measuring draft cost
                    td = time.perf_counter()
                    mx.eval(drafts)
                    st["draft_sec"] += time.perf_counter() - td
                block = mx.concatenate([mx.array([t0], dtype=mx.int32), drafts.astype(mx.int32)])
                hb = self._forward(block, cache)
                am, ent = _argmax_entropy(self._logits(hb))
                mx.eval(drafts, hb, am, ent)
                d, a, e = drafts.tolist(), am.tolist(), ent.tolist()
                n_acc = 0
                while n_acc < m and a[n_acc] == d[n_acc]:
                    n_acc += 1
                st["drafted"] += m
                st["accepted"] += n_acc
                st["verify_k_hist"][n_acc] = st["verify_k_hist"].get(n_acc, 0) + 1
                for j, tok in enumerate([t0] + d[:n_acc]):
                    if tok == eos:
                        # keep the cache an exact prefix of prompt + emitted: drop drafts after EOS
                        self.trim_cache(cache, m - j)
                        yield tok
                        return
                    yield tok
                    n += 1
                self.trim_cache(cache, m - n_acc)
                h_last, cur_tok, cur_ent = hb[n_acc], a[n_acc], e[n_acc]
            else:
                # ---------------- GEAR 1: greedy step ----------------
                st["gear1"] += 1
                yield t0
                n += 1
                if t0 == eos:
                    return
                h_last = self._forward(mx.array([t0], dtype=mx.int32), cache)[-1]
                logits = self._logits(h_last[None])
                if enable_gear2:
                    am, ent = _argmax_entropy(logits)
                    mx.eval(h_last, am, ent)
                    cur_tok, cur_ent = int(am.item()), float(ent.item())
                else:                # plain greedy: no entropy needed
                    am = mx.argmax(logits, axis=-1)
                    mx.eval(am)
                    cur_tok = int(am.item())

    def generate(self, prompt_ids: list[int], max_new_tokens: int = 384, **kw) -> dict[str, Any]:
        stats: dict[str, Any] = {}
        mx.synchronize()
        t = time.perf_counter()
        ids = list(self.stream(prompt_ids, max_new_tokens=max_new_tokens, stats=stats, **kw))
        mx.synchronize()
        elapsed = time.perf_counter() - t
        return {"ids": ids, "tokens": len(ids), "elapsed": elapsed, **stats}


def generate_mlx_lm_greedy(model: nn.Module, prompt_ids: list[int], max_new_tokens: int, eos_id: int) -> dict:
    """Reference baseline: mlx-lm's own pipelined (async_eval) greedy decoder."""
    from mlx_lm.generate import generate_step

    mx.synchronize()
    t = time.perf_counter()
    ids: list[int] = []
    for tok, _ in generate_step(mx.array(prompt_ids), model, max_tokens=max_new_tokens):
        tok = int(tok)
        ids.append(tok)
        if tok == eos_id:
            break
    mx.synchronize()
    return {"ids": ids, "tokens": len(ids), "elapsed": time.perf_counter() - t}


def load_mote_mlx(model_id: str = MLX_MODEL_ID, drafter_path: str = DRAFTER_PATH,
                  dtype: mx.Dtype = mx.float16, model_path: Optional[str] = None) -> tuple[MoteMLXEngine, Any]:
    """model_path: an already-downloaded model folder (skips the Hub lookup)."""
    from mlx_lm import load

    model, tokenizer = load(model_path or model_id)
    weights, ids, _ = load_drafter(drafter_path)
    drafter = MLXDrafter(weights, model.model.embed_tokens, ids, dtype=dtype)
    eos = tokenizer.eos_token_id
    return MoteMLXEngine(model, eos_id=eos, drafter=drafter), tokenizer
