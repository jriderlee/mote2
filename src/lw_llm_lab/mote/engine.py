"""The unified Mote engine (Gear 1 greedy, Gear 2 draft-and-verify, Gear 3 tree lookahead).

Ported from milestone8_mote_v2_eval.generate_mote_v2. Differences:

1. Model, drafter, device and dtype are passed in instead of module globals, so
   the engine runs on a tiny CPU model in tests. The drafter is any callable
   (h_last, t0, m, context) -> list[int]; MTPDrafter wraps the trained head.

2. gear3_aware_acceptance (default False = milestone8 behavior).
   The gate is evaluated once per loop iteration, on the logits of the next
   token. When Gear 2 accepts n drafts, the n positions inside the block never
   reach the gate, so Gear 3 can never fire there. With the flag on, after
   verification we evaluate the Gear-3 condition on each accepted position's
   logits (block_logits[i] predicts drafts[i]) and stop accepting at the first
   position where Gear 3 would fire; the next loop iteration then forks there.
   Result: the set of positions where Gear 3 fires no longer depends on
   num_drafts or h_low, so Unified == G3-only up to floating-point ties.

3. trace=True returns one record per gated token position:
     [pos, gear, entropy, margin]                 gear 1 = greedy step
                                                  gear 2 = Gear-2 burst (its t0)
                                                  gear 4 = accepted draft, scanned by the fix
     [pos, 3, entropy, margin, winner, score_gap, winner_first_tok]
   `pos` is the index in the generated sequence of the token being decided.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import (
    TokenConditionedMTP,
    build_multistep_mask,
    compute_entropy_and_margin,
    entropy_and_margin_rows,
    prune_multistep_kv_cache,
    truncate_kv_cache,
)

Drafter = Callable[..., list]


@dataclass
class DraftContext:
    input_ids: torch.Tensor          # [1, prompt_len]
    generated_ids: list[int]         # committed so far (t0 not yet included)


class MTPDrafter:
    """Adapter: the trained TokenConditionedMTP head + vocab shortlist."""

    def __init__(self, mtp: TokenConditionedMTP, embed_tokens: nn.Embedding,
                 shortlist_ids: torch.Tensor, shortlist_weight: torch.Tensor):
        self.mtp, self.embed_tokens = mtp, embed_tokens
        self.shortlist_ids, self.shortlist_weight = shortlist_ids, shortlist_weight

    def __call__(self, h_last: torch.Tensor, t0: int, m: int, context: DraftContext) -> list[int]:
        return self.mtp.draft(h_last, t0, self.embed_tokens, self.shortlist_ids, self.shortlist_weight, m)


def _r(x: float) -> float:
    return round(float(x), 6)


class MoteEngine:
    def __init__(self, model: Any, eos_id: int, drafter: Optional[Drafter] = None,
                 device: Any = "cpu", dtype: torch.dtype = torch.float32,
                 linear_fn: Callable[..., torch.Tensor] = F.linear):
        self.model = model
        self.linear_fn = linear_fn          # used for the lm_head projection (F.linear = milestone8)
        self.lm_head_weight: torch.Tensor = model.lm_head.weight
        self.eos_id = eos_id
        self.drafter = drafter
        self.device = device
        self.dtype = dtype

    def sync(self) -> None:
        if str(self.device) == "mps":
            torch.mps.synchronize()

    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 384,
        enable_gear2: bool = True,
        enable_gear3: bool = True,
        num_drafts: int = 3,
        h_low: float = 0.6,
        h_high: float = 1.2,
        beta_margin: float = 0.15,
        num_branches: int = 2,
        lookahead_depth: int = 5,
        gear3_aware_acceptance: bool = False,
        trace: bool = False,
    ) -> dict[str, Any]:
        model, lm_head_weight, device = self.model, self.lm_head_weight, self.device
        linear = self.linear_fn
        eos_id = self.eos_id
        if enable_gear2 and self.drafter is None:
            raise ValueError("enable_gear2=True needs a drafter")
        generated_ids: list[int] = []
        tr: list[list] = []

        gear2_bursts = 0
        gear3_forks = 0
        gear3_cuts = 0
        overturns = 0
        drafted_total = 0
        accepted_total = 0
        draft_time_sec = 0.0
        force_gear3 = False

        with torch.inference_mode():
            self.sync()
            t_start = time.perf_counter()

            base_out = model.model(input_ids=input_ids, use_cache=True)
            cache = base_out.past_key_values
            h_last = base_out.last_hidden_state[0, -1, :]
            next_logits = linear(h_last, lm_head_weight)
            prefix_len = input_ids.shape[1]

            while len(generated_ids) < max_new_tokens:
                entropy, margin, log_probs = compute_entropy_and_margin(next_logits)
                remaining = max_new_tokens - len(generated_ids)

                use_gear3 = enable_gear3 and (entropy > h_high) and (margin < beta_margin) and (remaining >= 1)
                if force_gear3:
                    # The fix already decided Gear 3 fires here, from these exact logits.
                    use_gear3, force_gear3 = True, False
                use_gear2 = (not use_gear3) and enable_gear2 and (entropy < h_low) and (remaining >= 2)

                if use_gear3:
                    # ---------------- GEAR 3: High-Entropy Parallel Tree Lookahead ----------------
                    gear3_forks += 1
                    depth = min(lookahead_depth, remaining)
                    top_log_probs, curr_ids = torch.topk(log_probs, k=num_branches)

                    branch_tokens: list[list[int]] = [[int(cid.item())] for cid in curr_ids]
                    cum_scores = [float(lp.item()) for lp in top_log_probs]
                    token_counts = [1 for _ in range(num_branches)]
                    finished = [int(cid.item()) == eos_id for cid in curr_ids]

                    branch_h = h_last.unsqueeze(0)
                    branch_logits = next_logits.unsqueeze(0)
                    for d in range(depth):
                        mask = build_multistep_mask(prefix_len, num_branches, d, device, self.dtype)
                        position_ids = torch.full((1, num_branches), prefix_len + d, device=device, dtype=torch.long)
                        start_slot = prefix_len + d * num_branches
                        cache_position = torch.arange(start_slot, start_slot + num_branches, device=device, dtype=torch.long)

                        base_out = model.model(
                            input_ids=curr_ids.unsqueeze(0),
                            attention_mask=mask,
                            position_ids=position_ids,
                            cache_position=cache_position,
                            past_key_values=cache,
                            use_cache=True,
                        )
                        cache = base_out.past_key_values
                        branch_h = base_out.last_hidden_state[0]
                        branch_logits = linear(branch_h, lm_head_weight)

                        step_lp = F.log_softmax(branch_logits.float(), dim=-1)
                        next_lp, next_ids = step_lp.max(dim=-1)

                        for b in range(num_branches):
                            if not finished[b]:
                                cum_scores[b] += float(next_lp[b].item())
                                token_counts[b] += 1

                        if d < depth - 1:
                            for b in range(num_branches):
                                tok = int(next_ids[b].item())
                                if not finished[b]:
                                    branch_tokens[b].append(tok)
                                    if tok == eos_id:
                                        finished[b] = True
                            curr_ids = next_ids

                    avg_scores = [cum_scores[b] / token_counts[b] for b in range(num_branches)]
                    winner_idx = int(max(range(num_branches), key=lambda b: avg_scores[b]))
                    if winner_idx != 0:
                        overturns += 1
                    if trace:
                        ranked = sorted(avg_scores, reverse=True)
                        tr.append([len(generated_ids), 3, _r(entropy), _r(margin), winner_idx,
                                   _r(ranked[0] - ranked[1]), branch_tokens[winner_idx][0]])

                    hit_eos = False
                    for tok in branch_tokens[winner_idx]:
                        generated_ids.append(tok)
                        if tok == eos_id:
                            hit_eos = True
                            break
                    if hit_eos:
                        break

                    cache = prune_multistep_kv_cache(cache, prefix_len, num_branches, depth, winner_idx)
                    h_last = branch_h[winner_idx]
                    next_logits = branch_logits[winner_idx]
                    prefix_len += depth

                elif use_gear2:
                    # ---------------- GEAR 2: Draft-and-verify burst ----------------
                    t0 = int(torch.argmax(next_logits).item())
                    if trace:
                        tr.append([len(generated_ids), 2, _r(entropy), _r(margin)])
                    if t0 == eos_id:
                        generated_ids.append(t0)
                        break

                    gear2_bursts += 1
                    m = min(num_drafts, remaining - 1)

                    td0 = time.perf_counter()
                    drafts = self.drafter(h_last, t0, m, DraftContext(input_ids, generated_ids))
                    draft_time_sec += time.perf_counter() - td0
                    drafted_total += m

                    block = torch.tensor([[t0] + drafts], device=device, dtype=torch.long)
                    base_out = model.model(input_ids=block, past_key_values=cache, use_cache=True)
                    cache = base_out.past_key_values
                    block_h = base_out.last_hidden_state[0]
                    block_logits = linear(block_h, lm_head_weight)

                    n_accepted = 0
                    for i in range(m):
                        if int(torch.argmax(block_logits[i]).item()) == drafts[i]:
                            n_accepted += 1
                        else:
                            break

                    if gear3_aware_acceptance and enable_gear3 and n_accepted > 0:
                        # block_logits[i] is the distribution drafts[i] was taken from, i.e. exactly
                        # what the gate would have seen at that position under Gear 1.
                        ents, margins = entropy_and_margin_rows(block_logits[:n_accepted])
                        for i in range(n_accepted):
                            if ents[i] > h_high and margins[i] < beta_margin:
                                n_accepted = i
                                gear3_cuts += 1
                                force_gear3 = True
                                break
                            if trace:
                                tr.append([len(generated_ids) + 1 + i, 4, _r(ents[i]), _r(margins[i])])
                    accepted_total += n_accepted

                    hit_eos = False
                    for tok in ([t0] + drafts[:n_accepted]):
                        generated_ids.append(tok)
                        if tok == eos_id:
                            hit_eos = True
                            break
                    if hit_eos:
                        break

                    keep_len = prefix_len + 1 + n_accepted
                    if n_accepted < m:
                        cache = truncate_kv_cache(cache, keep_len)

                    h_last = block_h[n_accepted]
                    next_logits = block_logits[n_accepted]
                    prefix_len = keep_len

                else:
                    # ---------------- GEAR 1: Standard 1-Token Greedy ----------------
                    chosen_id = int(torch.argmax(next_logits).item())
                    if trace:
                        tr.append([len(generated_ids), 1, _r(entropy), _r(margin)])
                    generated_ids.append(chosen_id)
                    if chosen_id == eos_id:
                        break

                    step_in = torch.tensor([[chosen_id]], device=device, dtype=torch.long)
                    base_out = model.model(input_ids=step_in, past_key_values=cache, use_cache=True)
                    cache = base_out.past_key_values
                    h_last = base_out.last_hidden_state[0, -1, :]
                    next_logits = linear(h_last, lm_head_weight)
                    prefix_len += 1

            self.sync()
            elapsed = time.perf_counter() - t_start

        out = {
            "ids": generated_ids,
            "tokens": len(generated_ids),
            "elapsed": elapsed,
            "gear2": gear2_bursts,
            "gear3": gear3_forks,
            "gear3_cuts": gear3_cuts,
            "overturns": overturns,
            "drafted": drafted_total,
            "accepted": accepted_total,
            "draft_sec": draft_time_sec,
        }
        if trace:
            out["trace"] = tr
        return out
