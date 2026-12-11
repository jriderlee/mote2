"""A tiny random Qwen2 in FP32 on CPU, plus naive (no KV cache, full recompute)
reference decoders. FP32 + recompute means no rounding ties, so the engine's
cached / masked / surgically-trimmed paths must match these EXACTLY."""
from __future__ import annotations

import warnings

import torch
import torch.nn.functional as F

warnings.filterwarnings("ignore")
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from lw_llm_lab.mote.core import compute_entropy_and_margin  # noqa: E402

VOCAB = 256
PROMPTS = [[5, 17, 42], [200, 3, 3, 9, 77], [1], [64, 128, 32, 16, 8, 4, 2]]


def make_model(seed: int = 0) -> Qwen2ForCausalLM:
    cfg = Qwen2Config(vocab_size=VOCAB, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024,
                      tie_word_embeddings=True, initializer_range=0.5)
    torch.manual_seed(seed)
    return Qwen2ForCausalLM(cfg).eval()


def logits_of(model, seq: list[int]) -> torch.Tensor:
    with torch.inference_mode():
        h = model.model(input_ids=torch.tensor([seq])).last_hidden_state[0, -1]
        return F.linear(h, model.lm_head.weight)


def naive_decode(model, prompt, max_new, eos_id=-1, gear3=False, h_high=1.2, beta=0.15, K=2, D=5):
    """Reference semantics of Gear 1 + Gear 3 with no cache. Gear 2 is lossless, so
    any engine config's output must equal this with the same gear3 settings."""
    gen: list[int] = []
    forks: list[int] = []
    while len(gen) < max_new:
        lg = logits_of(model, prompt + gen)
        H, M, lp = compute_entropy_and_margin(lg)
        rem = max_new - len(gen)
        if gear3 and H > h_high and M < beta:
            forks.append(len(gen))
            depth = min(D, rem)
            top_lp, cands = torch.topk(lp, K)
            branches = [[int(c)] for c in cands]
            cum = [float(x) for x in top_lp]
            cnt = [1] * K
            fin = [int(c) == eos_id for c in cands]
            for d in range(depth):
                for b in range(K):
                    if fin[b]:
                        continue
                    blp = F.log_softmax(logits_of(model, prompt + gen + branches[b]).float(), dim=-1)
                    best_lp, best_tok = blp.max(dim=-1)
                    cum[b] += float(best_lp)
                    cnt[b] += 1
                    if d < depth - 1:
                        branches[b].append(int(best_tok))
                        if int(best_tok) == eos_id:
                            fin[b] = True
            avg = [cum[b] / cnt[b] for b in range(K)]
            win = max(range(K), key=lambda b: avg[b])
            for tok in branches[win]:
                gen.append(tok)
                if tok == eos_id:
                    return gen, forks
        else:
            tok = int(torch.argmax(lg))
            gen.append(tok)
            if tok == eos_id:
                return gen, forks
    return gen, forks


class OracleDrafter:
    """Drafts the true greedy continuation (so drafts get accepted), optionally
    corrupting every draft from index `wrong_from` on to force rejections."""

    def __init__(self, model, wrong_from=None):
        self.model, self.wrong_from = model, wrong_from

    def __call__(self, h_last, t0, m, context):
        seq = context.input_ids[0].tolist() + list(context.generated_ids) + [t0]
        out = []
        for i in range(m):
            tok = int(torch.argmax(logits_of(self.model, seq)))
            if self.wrong_from is not None and i >= self.wrong_from:
                tok = (tok + 1) % VOCAB
            out.append(tok)
            seq.append(tok)
        return out


class RandomDrafter:
    def __init__(self, seed=0):
        self.g = torch.Generator().manual_seed(seed)

    def __call__(self, h_last, t0, m, context):
        return torch.randint(0, VOCAB, (m,), generator=self.g).tolist()


class TreeOracle(OracleDrafter):
    """Tree drafts from the model itself: node (parent, rank) gets the parent's rank-th most
    likely token. swap_depth1=True swaps ranks 0 and 1 under t0, so the true greedy token sits
    in the SECOND depth-1 branch: acceptance must go through non-contiguous KV slots."""

    def __init__(self, model, swap_depth1=False):
        super().__init__(model)
        self.swap_depth1 = swap_depth1

    def draft_tree(self, h_last, t0, spec, context):
        base = context.input_ids[0].tolist() + list(context.generated_ids) + [t0]
        seqs = {0: base}
        out = []
        for i, (p, r) in enumerate(spec.nodes):
            parent = seqs[p + 1]
            order = torch.topk(logits_of(self.model, parent), r + 2).indices.tolist()
            if self.swap_depth1 and p == -1:
                order[0], order[1] = order[1], order[0]
            out.append(order[r])
            seqs[i + 1] = parent + [order[r]]
        return out


class RandomTreeDrafter(RandomDrafter):
    def draft_tree(self, h_last, t0, spec, context):
        return torch.randperm(VOCAB, generator=self.g)[: spec.n].tolist()
