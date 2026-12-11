"""Model-free building blocks shared by Gear 2 and Gear 3 (ported from milestone8)."""
from __future__ import annotations

from collections import Counter
from typing import Any, cast

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f32 = x.float()
        rms = x_f32.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x_f32 * rms).to(x.dtype) * self.weight


class TokenConditionedMTP(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.norm_h = RMSNorm(hidden_size)
        self.norm_e = RMSNorm(hidden_size)
        self.fuse = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.ffn_norm = RMSNorm(hidden_size)
        self.w1 = nn.Linear(hidden_size, hidden_size * 2, bias=False)
        self.w2 = nn.Linear(hidden_size * 2, hidden_size, bias=False)
        self.act = nn.SiLU()

    def step(self, h_prev: torch.Tensor, tok_emb: torch.Tensor) -> torch.Tensor:
        fused = self.fuse(torch.cat([self.norm_h(h_prev), self.norm_e(tok_emb)], dim=-1))
        h = h_prev + fused
        h = h + self.w2(self.act(self.w1(self.ffn_norm(h))))
        return h

    def draft(self, h_last, t0, embed_tokens, shortlist_ids, shortlist_weight, m) -> list[int]:
        """Chain t0 -> d1 -> ... -> d_m against the compact shortlist lm_head."""
        draft_tensors: list[torch.Tensor] = []
        h_curr = h_last
        prev_tok = torch.tensor(t0, device=h_last.device, dtype=torch.long)
        for _ in range(m):
            tok_emb = embed_tokens(prev_tok)
            h_curr = self.step(h_curr, tok_emb)
            logits = F.linear(h_curr, shortlist_weight)
            next_tok = shortlist_ids[logits.argmax(dim=-1)]
            draft_tensors.append(next_tok)
            prev_tok = next_tok
        return torch.stack(draft_tensors).tolist()


def compute_entropy_and_margin(logits: torch.Tensor):
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum().item()
    top2_probs = torch.topk(probs, k=2).values
    margin = (top2_probs[0] - top2_probs[1]).item()
    return entropy, margin, log_probs


def entropy_and_margin_rows(logits: torch.Tensor) -> tuple[list[float], list[float]]:
    """Row-wise entropy and top-2 probability margin for a [k, V] block (one host sync)."""
    log_probs = F.log_softmax(logits.float(), dim=-1)
    probs = log_probs.exp()
    ent = -(probs * log_probs).sum(dim=-1)
    top2 = torch.topk(probs, k=2, dim=-1).values
    margin = top2[:, 0] - top2[:, 1]
    both = torch.stack([ent, margin], dim=0).tolist()
    return both[0], both[1]


def build_multistep_mask(prefix_len: int, num_branches: int, step_d: int, device: Any, dtype: torch.dtype):
    total_len = prefix_len + (step_d + 1) * num_branches
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((1, 1, num_branches, total_len), neg_inf, device=device, dtype=dtype)
    mask[:, :, :, :prefix_len] = 0.0
    for b in range(num_branches):
        for s in range(step_d + 1):
            mask[0, 0, b, prefix_len + s * num_branches + b] = 0.0
    return mask


def truncate_kv_cache(cache: Any, keep_len: int):
    def slice_tail(t: torch.Tensor) -> torch.Tensor:
        return t[:, :, :keep_len, :]

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = slice_tail(cache.key_cache[i])
            cache.value_cache[i] = slice_tail(cache.value_cache[i])
    elif hasattr(cache, "layers"):
        for layer in cache.layers:
            if layer.keys is not None:
                layer.keys = slice_tail(layer.keys)
                layer.values = slice_tail(layer.values)
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = keep_len
    return cache


def prune_multistep_kv_cache(cache: Any, prefix_len: int, num_branches: int, depth: int, winner_idx: int):
    win_slots = [prefix_len + s * num_branches + winner_idx for s in range(depth)]

    def keep_winner_lane(t: torch.Tensor) -> torch.Tensor:
        idx = torch.tensor(win_slots, device=t.device, dtype=torch.long)
        return torch.cat([t[:, :, :prefix_len, :], t.index_select(2, idx)], dim=2)

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = keep_winner_lane(cache.key_cache[i])
            cache.value_cache[i] = keep_winner_lane(cache.value_cache[i])
    elif hasattr(cache, "layers"):
        for layer in cache.layers:
            if layer.keys is not None:
                layer.keys = keep_winner_lane(layer.keys)
                layer.values = keep_winner_lane(layer.values)
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = prefix_len + depth
    return cache


def build_freq_shortlist(tokenizer: Any, lm_head_w: torch.Tensor, max_tokens: int = 12_288):
    """FR-Spec style frequency-ranked shortlist built from Python code (train split only)."""
    from datasets import load_dataset

    print("Building frequency-ranked Python shortlist...")
    py_ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train[:2000]")
    counts: Counter[int] = Counter()
    for raw_ex in py_ds:
        ex = cast(dict[str, Any], raw_ex)
        ids = tokenizer(str(ex["output"]), add_special_tokens=False).input_ids
        counts.update(ids)

    eos_id = int(tokenizer.eos_token_id)
    keep_ids: list[int] = [eos_id]
    seen = {eos_id}
    for tid, _ in counts.most_common(max_tokens):
        if tid not in seen:
            keep_ids.append(tid)
            seen.add(tid)
        if len(keep_ids) >= max_tokens:
            break
    if len(keep_ids) < max_tokens:
        for tid in range(lm_head_w.shape[0]):
            if tid not in seen:
                piece = tokenizer.decode([tid], skip_special_tokens=False)
                if piece and piece.isascii():
                    keep_ids.append(tid)
                    seen.add(tid)
                    if len(keep_ids) >= max_tokens:
                        break

    shortlist_ids = torch.tensor(keep_ids, device=lm_head_w.device, dtype=torch.long)
    shortlist_weight = lm_head_w.index_select(0, shortlist_ids).contiguous()
    full_mb = lm_head_w.numel() * 2 / 1e6
    short_mb = shortlist_weight.numel() * 2 / 1e6
    print(f"Built Freq Python shortlist: {len(keep_ids):,} tokens ({short_mb:.1f} MB vs {full_mb:.1f} MB full)")
    return shortlist_ids, shortlist_weight


def compact_kv_cache(cache: Any, keep_start: int, src_slots: list[int]):
    """Keep slots [0, keep_start) plus `src_slots` (in order), packed right after keep_start;
    drop everything else. In place: only the kept tail entries are moved, not the whole cache."""
    n = len(src_slots)
    new_len = keep_start + n
    contiguous = src_slots == list(range(keep_start, new_len))

    def fix(t: torch.Tensor) -> torch.Tensor:
        if n and not contiguous:
            idx = torch.tensor(src_slots, device=t.device, dtype=torch.long)
            t[:, :, keep_start:new_len] = t.index_select(2, idx)
        return t[:, :, :new_len, :]

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = fix(cache.key_cache[i])
            cache.value_cache[i] = fix(cache.value_cache[i])
    elif hasattr(cache, "layers"):
        for layer in cache.layers:
            if layer.keys is not None:
                layer.keys = fix(layer.keys)
                layer.values = fix(layer.values)
    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = new_len
    return cache
