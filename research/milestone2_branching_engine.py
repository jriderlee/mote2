import time
from typing import cast
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

# 1. Hardware & Model Setup
device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16

def sync():
    if device == "mps":
        torch.mps.synchronize()

model_id = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"Loading {model_id} onto {device}...")
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = cast(PreTrainedModel, AutoModelForCausalLM.from_pretrained(model_id))
model = model.to(device=device, dtype=dtype) # type: ignore
model.eval()


# 2. Math Helpers: Entropy & Top-2 Margin
def compute_entropy_and_margin(logits: torch.Tensor):
    """Given 1D logits of shape (vocab_size,), return (entropy, top2_margin, log_probs)."""
    # Compute in float32 for numerical stability (FP16 can underflow log(0))
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    probs = log_probs.exp()

    # Shannon entropy: H = -sum(p * log(p))
    entropy = -(probs * log_probs).sum().item()

    # Gap between #1 and #2 probabilities
    top2_probs = torch.topk(probs, k=2).values
    margin = (top2_probs[0] - top2_probs[1]).item()
    return entropy, margin, log_probs


# 3. Tree Mask Builder (Hides sibling branches from each other)
def build_sibling_mask(prefix_len: int, num_branches: int, device: str, dtype: torch.dtype):
    """
    Returns a 4D additive attention mask of shape (1, 1, K, prefix_len + K).
    0.0 = allowed to attend; finfo.min = blindfolded (-inf in FP16).
    """
    neg_inf = torch.finfo(dtype).min
    mask = torch.zeros((1, 1, num_branches, prefix_len + num_branches), device=device, dtype=dtype)

    # In the K x K candidate block on the right:
    # Fill everything with -inf, then put 0.0 on the diagonal so each branch sees only itself.
    cand_block = torch.full((num_branches, num_branches), neg_inf, device=device, dtype=dtype)
    cand_block.fill_diagonal_(0.0)
    mask[:, :, :, prefix_len:] = cand_block
    return mask


# 4. KV-Cache Surgery (Keep prefix + winning branch; delete losing branches)
def prune_kv_cache(cache, prefix_len: int, winner_idx: int):
    """
    After a K-branch forward pass, the KV cache has length (prefix_len + K).
    Slice out the (K - 1) losing slots so the cache cleanly shrinks to (prefix_len + 1).
    """
    win_pos = prefix_len + winner_idx

    # Helper to slice one tensor of shape (batch, heads, seq_len, head_dim)
    def keep_winner(t: torch.Tensor) -> torch.Tensor:
        prefix_part = t[:, :, :prefix_len, :]
        winner_part = t[:, :, win_pos : win_pos + 1, :]
        return torch.cat([prefix_part, winner_part], dim=2)

    # Support both transformers DynamicCache layouts (key_cache list vs. layers list)
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = keep_winner(cache.key_cache[i])
            cache.value_cache[i] = keep_winner(cache.value_cache[i])
    elif hasattr(cache, "layers"):
        for layer in cache.layers:
            if layer.keys is not None:
                layer.keys = keep_winner(layer.keys)
                layer.values = keep_winner(layer.values)
    else:
        raise RuntimeError(f"Unsupported KV cache type: {type(cache)}")

    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = prefix_len + 1
    return cache


# 5. The Mote Generation Loop (Gear 1: Greedy + Gear 3: Entropy-Gated Branching)
def generate_mote(
    prompt: str,
    max_new_tokens: int = 120,
    enable_branching: bool = True,
    num_branches: int = 4,      # Milestone 1 showed k=4 costs the same as k=2!
    h_threshold: float = 0.6,   # Trigger fork if entropy > h_threshold
    beta_margin: float = 0.35,  # ...AND top1 - top2 probability < beta_margin
    rule: str = "joint_prob",   # "joint_prob" or "entropy_collapse"
    verbose: bool = True,
):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)

    eos_id = tokenizer.eos_token_id
    generated_ids = []
    forks_triggered = 0
    overturns = 0  # How often a runner-up beat the #1 greedy token!

    with torch.inference_mode():
        sync()
        t_start = time.perf_counter()

        # Prefill the prompt once to initialize the KV cache
        out = model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[0, -1, :]
        prefix_len = input_ids.shape[1]

        for _ in range(max_new_tokens):
            entropy, margin, log_probs = compute_entropy_and_margin(next_logits)
            should_fork = enable_branching and (entropy > h_threshold) and (margin < beta_margin)

            if not should_fork:
                # --- GEAR 1: Standard 1-token Greedy ---
                chosen_id = int(torch.argmax(next_logits).item())
                generated_ids.append(chosen_id)
                if chosen_id == eos_id:
                    break

                step_input = torch.tensor([[chosen_id]], device=device, dtype=torch.long)
                out = model(input_ids=step_input, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                next_logits = out.logits[0, -1, :]
                prefix_len += 1

            else:
                # --- GEAR 3: Parallel K-Branch Lookahead ---
                forks_triggered += 1
                top_log_probs, cand_ids = torch.topk(log_probs, k=num_branches)

                # All K candidates share the exact same logical position (prefix_len)
                mask = build_sibling_mask(prefix_len, num_branches, device, dtype)
                position_ids = torch.full((1, num_branches), prefix_len, device=device, dtype=torch.long)
                cache_position = torch.arange(prefix_len, prefix_len + num_branches, device=device, dtype=torch.long)

                # ONE parallel forward pass evaluates all K candidates at once
                out = model(
                    input_ids=cand_ids.unsqueeze(0),
                    attention_mask=mask,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values

                # Score each branch using its next-token distribution
                branch_logits = out.logits[0]  # shape: (K, vocab_size)
                scores = []
                for i in range(num_branches):
                    next_h, _, next_lp = compute_entropy_and_margin(branch_logits[i])
                    if rule == "joint_prob":
                        # P(candidate) * max P(next | candidate) in log space
                        score = top_log_probs[i].item() + next_lp.max().item()
                    elif rule == "entropy_collapse":
                        # Prefer the branch that puts the model on firmer ground (lower next entropy)
                        score = -next_h
                    else:
                        raise ValueError(f"Unknown rule: {rule}")
                    scores.append(score)

                winner_idx = int(max(range(num_branches), key=lambda i: scores[i]))
                chosen_id = int(cand_ids[winner_idx].item())
                if winner_idx != 0:
                    overturns += 1

                if verbose:
                    cands_str = [repr(tokenizer.decode([cid.item()])) for cid in cand_ids]
                    tag = "OVERTURNED #1!" if winner_idx != 0 else "kept #1"
                    print(
                        f"  [FORK H={entropy:.2f}, gap={margin:.2f}] "
                        f"cands={cands_str} -> picked {cands_str[winner_idx]} ({tag})"
                    )

                generated_ids.append(chosen_id)
                if chosen_id == eos_id:
                    break

                # Prune the (K - 1) losing branches from the KV cache
                cache = prune_kv_cache(cache, prefix_len, winner_idx)

                # FREE NEXT LOGITS: We already computed what comes after the winner!
                next_logits = branch_logits[winner_idx]
                prefix_len += 1

        sync()
        elapsed = time.perf_counter() - t_start

    answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
    tok_per_sec = len(generated_ids) / elapsed if elapsed > 0 else 0.0
    return {
        "text": answer,
        "tokens": len(generated_ids),
        "elapsed": elapsed,
        "tok_per_sec": tok_per_sec,
        "forks": forks_triggered,
        "overturns": overturns,
    }


if __name__ == "__main__":
    # Warmup MPS shaders so timing is 100% fair for all arms
    print("Warming up GPU...")
    _ = generate_mote("Hi", max_new_tokens=8, enable_branching=False, verbose=False)
    _ = generate_mote("Hi", max_new_tokens=8, enable_branching=True, h_threshold=0.0, beta_margin=1.0, verbose=False)

    # A trickier multi-step math problem (GSM8K-style) where 0.5B models often slip
    prompt = (
        "A train leaves Station A traveling at 60 mph. Two hours later, a faster train "
        "leaves Station A on the same track traveling at 90 mph. "
        "How many hours after the faster train leaves will it catch up to the first train? "
        "Be concise and end with the final number."
    )

    for label, kwargs in [
        ("BASELINE (Greedy)", dict(enable_branching=False, verbose=False)),
        ("MOTE (K=4, joint_prob)", dict(enable_branching=True, num_branches=4, rule="joint_prob", verbose=True)),
        ("MOTE (K=4, entropy_collapse)", dict(enable_branching=True, num_branches=4, rule="entropy_collapse", verbose=True)),
    ]:
        print(f"\n================ {label} ================")
        res = generate_mote(prompt, max_new_tokens=1096, **kwargs)
        print("\n--- Output ---")
        print(res["text"])
        print(
            f"\n-> {res['tokens']} tokens in {res['elapsed']:.2f}s ({res['tok_per_sec']:.1f} tok/s) | "
            f"Forks: {res['forks']} | Overturns: {res['overturns']}"
        )
