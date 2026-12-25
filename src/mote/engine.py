"""The unified Mote engine (Gear 1 greedy, Gear 2 draft-and-verify, Gear 3 tree lookahead).

Ported from research/milestone8_mote_v2_eval.py (generate_mote_v2). Differences:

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
    compact_kv_cache,
    compute_entropy_and_margin,
    entropy_and_margin_rows,
    prune_multistep_kv_cache,
    truncate_kv_cache,
)
from .tree import TreeSpec, resolve as resolve_tree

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

    def draft_tree(self, h_last: torch.Tensor, t0: int, spec: TreeSpec, context: DraftContext) -> list[int]:
        """One MTP step per tree depth, batched over that depth's parents.
        For a chain this is exactly mtp.draft (same recurrence, top-1 = argmax)."""
        tokens: list[Optional[torch.Tensor]] = [None] * spec.n
        states = {0: h_last}
        toks = {0: torch.tensor(t0, device=h_last.device, dtype=torch.long)}
        parents = [0]
        while parents:
            hs = torch.stack([states[p] for p in parents])
            tk = torch.stack([toks[p] for p in parents])
            h_new = self.mtp.step(hs, self.embed_tokens(tk))
            logits = F.linear(h_new, self.shortlist_weight)
            max_rank = max(r for p in parents for _, r in spec.children[p])
            top = self.shortlist_ids[torch.topk(logits, max_rank + 1, dim=-1).indices]
            nxt = []
            for row, p in enumerate(parents):
                for c, r in spec.children[p]:
                    tokens[c] = top[row, r]
                    if c + 1 in spec.children:
                        states[c + 1], toks[c + 1] = h_new[row], top[row, r]
                        nxt.append(c + 1)
            parents = nxt
        return torch.stack(tokens).tolist()


def _r(x: float) -> float:
    return round(float(x), 6)


class MoteEngine:
    def __init__(self, model: Any, eos_id: int, drafter: Optional[Drafter] = None,
                 device: Any = "cpu", dtype: torch.dtype = torch.float32,
                 linear_fn: Callable[..., torch.Tensor] = F.linear):
        self.model = model
        self.linear_fn = linear_fn          # used for the lm_head projection (F.linear = milestone8)
        self._tree_cache: dict[TreeSpec, tuple[torch.Tensor, torch.Tensor]] = {}
        self.lm_head_weight: torch.Tensor = model.lm_head.weight
        self.eos_id = eos_id
        self.drafter = drafter
        self.device = device
        self.dtype = dtype

    def _tree_tensors(self, spec: TreeSpec) -> tuple[torch.Tensor, torch.Tensor]:
        """Cached per tree: additive [k, k] ancestor mask (0 / dtype-min) and block depths."""
        if spec not in self._tree_cache:
            neg = torch.finfo(self.dtype).min
            anc = spec.ancestor_mask().to(self.device)
            bias = torch.where(anc, torch.zeros((), dtype=self.dtype, device=self.device),
                               torch.full((), neg, dtype=self.dtype, device=self.device))
            depths = torch.tensor(spec.block_depths, device=self.device, dtype=torch.long)
            self._tree_cache[spec] = (bias, depths)
        return self._tree_cache[spec]

    def sync(self) -> None:
        kind = torch.device(self.device).type
        if kind == "mps":
            torch.mps.synchronize()
        elif kind == "cuda":
            torch.cuda.synchronize()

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
        tree: Any = None,
    ) -> dict[str, Any]:
        model, lm_head_weight, device = self.model, self.lm_head_weight, self.device
        linear = self.linear_fn
        spec = resolve_tree(tree)
        if spec is not None and not hasattr(self.drafter, "draft_tree"):
            raise ValueError("tree verification needs a drafter with draft_tree()")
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

                    if spec is not None and remaining >= spec.max_depth + 1:
                        # ---------- tree verification: [t0, node0..node_{n-1}] in one pass ----------
                        td0 = time.perf_counter()
                        drafts = self.drafter.draft_tree(h_last, t0, spec, DraftContext(input_ids, generated_ids))
                        draft_time_sec += time.perf_counter() - td0
                        drafted_total += spec.n
                        k = spec.n + 1
                        anc_bias, depths = self._tree_tensors(spec)
                        mask = torch.zeros((1, 1, k, prefix_len + k), device=device, dtype=self.dtype)
                        mask[0, 0, :, prefix_len:] = anc_bias
                        base_out = model.model(
                            input_ids=torch.tensor([[t0] + drafts], device=device, dtype=torch.long),
                            attention_mask=mask,
                            position_ids=(prefix_len + depths).unsqueeze(0),
                            cache_position=torch.arange(prefix_len, prefix_len + k, device=device, dtype=torch.long),
                            past_key_values=cache,
                            use_cache=True,
                        )
                        cache = base_out.past_key_values
                        block_h = base_out.last_hidden_state[0]
                        block_logits = linear(block_h, lm_head_weight)

                        # Walk from t0: at each node take the model's argmax and follow the child holding it.
                        am = torch.argmax(block_logits, dim=-1).tolist()
                        path: list[int] = []
                        cur = 0
                        while True:
                            nxt = next((c for c, _ in spec.children.get(cur, ()) if drafts[c] == am[cur]), None)
                            if nxt is None:
                                break
                            path.append(nxt)
                            cur = nxt + 1

                        if gear3_aware_acceptance and enable_gear3 and path:
                            rows = [0] + [c + 1 for c in path[:-1]]   # distribution each path token came from
                            ents, margins = entropy_and_margin_rows(block_logits[rows])
                            for s_ in range(len(path)):
                                if ents[s_] > h_high and margins[s_] < beta_margin:
                                    path = path[:s_]
                                    gear3_cuts += 1
                                    force_gear3 = True
                                    break
                                if trace:
                                    tr.append([len(generated_ids) + 1 + s_, 4, _r(ents[s_]), _r(margins[s_])])
                        accepted_total += len(path)

                        hit_eos = False
                        for tok in [t0] + [drafts[c] for c in path]:
                            generated_ids.append(tok)
                            if tok == eos_id:
                                hit_eos = True
                                break
                        if hit_eos:
                            break

                        cache = compact_kv_cache(cache, prefix_len + 1, [prefix_len + 1 + c for c in path])
                        last = path[-1] + 1 if path else 0
                        h_last = block_h[last]
                        next_logits = block_logits[last]
                        prefix_len += 1 + len(path)
                        continue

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
