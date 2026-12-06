import copy
import time
import warnings
from typing import Any, Callable
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", category=FutureWarning)

# 1. Hardware & Model Setup
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16

def sync():
    if device == "mps":
        torch.mps.synchronize()

print(f"Loading {MODEL_ID} onto {device}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model: Any = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = model.to(device=device, dtype=dtype)
model.eval()


# 2. Part 1: 1.5B Bandwidth Curve (k = 1, 2, 4, 8)
def benchmark_bandwidth_1_5b(prefix_len: int = 128, runs: int = 20):
    prompt_ids = torch.randint(0, 1000, (1, prefix_len), device=device)
    with torch.inference_mode():
        base_cache = model(input_ids=prompt_ids, use_cache=True).past_key_values

        print(f"\n=== PART 1: {MODEL_ID} Bandwidth Curve (prefix={prefix_len}) ===")
        print(f"{'Tokens (k)':<12} | {'Time / Pass (ms)':<18} | {'Slowdown vs k=1':<16} | {'Effective ms/tok'}")
        print("-" * 70)

        baseline_ms = None
        for k in [1, 2, 4, 8]:
            next_tokens = torch.randint(0, 1000, (1, k), device=device)
            # Warmup
            _ = model(input_ids=next_tokens, past_key_values=copy.deepcopy(base_cache), use_cache=True)
            sync()

            total_sec = 0.0
            for _ in range(runs):
                cache_copy = copy.deepcopy(base_cache)
                sync()
                t0 = time.perf_counter()
                _ = model(input_ids=next_tokens, past_key_values=cache_copy, use_cache=True)
                sync()
                total_sec += time.perf_counter() - t0

            avg_ms = (total_sec / runs) * 1000
            if baseline_ms is None:
                baseline_ms = avg_ms
            print(f"{k:<12} | {avg_ms:<18.2f} | {avg_ms / baseline_ms:<16.2f}x | {avg_ms / k:.2f} ms")


# 3. KV-Cache Rollback (Truncate Rejected Draft Tail)
def truncate_kv_cache(cache: Any, keep_len: int):
    """
    After verifying [t0, d1, ..., dM], the cache has length (prefix_len + 1 + M).
    If `n_accepted` drafts matched, we keep exactly (prefix_len + 1 + n_accepted) slots
    and discard the rejected tail.
    """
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


def compute_entropy(logits: torch.Tensor) -> float:
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    probs = log_probs.exp()
    return float(-(probs * log_probs).sum().item())


# 4. Standard Greedy Baseline (Gear 1 Only)
def generate_greedy(input_ids: torch.Tensor, max_new_tokens: int = 200):
    eos_id = tokenizer.eos_token_id
    generated_ids: list[int] = []

    with torch.inference_mode():
        sync()
        t_start = time.perf_counter()

        out = model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[0, -1, :]

        for _ in range(max_new_tokens):
            chosen_id = int(torch.argmax(next_logits).item())
            generated_ids.append(chosen_id)
            if chosen_id == eos_id:
                break
            step_in = torch.tensor([[chosen_id]], device=device, dtype=torch.long)
            out = model(input_ids=step_in, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            next_logits = out.logits[0, -1, :]

        sync()
        elapsed = time.perf_counter() - t_start

    return generated_ids, elapsed


# 5. Gear 2: Entropy-Gated Parallel Verification + KV Rollback
def generate_gear2(
    input_ids: torch.Tensor,
    drafter: Callable[[list[int], int, int], list[int]],
    max_new_tokens: int = 200,
    num_drafts: int = 3,      # M = 3 drafts -> k = 4 tokens per parallel pass
    h_low: float = 0.4,       # Trigger Gear 2 burst when entropy < h_low
):
    """
    `drafter(all_tokens_so_far, step_index, num_drafts)` returns up to `num_drafts`
    candidate token IDs predicting positions (step_index + 1 .. step_index + M).
    """
    eos_id = tokenizer.eos_token_id
    prompt_list = input_ids[0].tolist()
    generated_ids: list[int] = []

    gear2_bursts = 0
    total_drafted = 0
    total_accepted = 0
    forward_passes = 0

    with torch.inference_mode():
        sync()
        t_start = time.perf_counter()

        out = model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[0, -1, :]
        prefix_len = input_ids.shape[1]

        while len(generated_ids) < max_new_tokens:
            # t0 is ALREADY verified by `next_logits`
            t0 = int(torch.argmax(next_logits).item())
            entropy = compute_entropy(next_logits)
            remaining = max_new_tokens - len(generated_ids)

            if t0 == eos_id or remaining == 1:
                generated_ids.append(t0)
                break

            # Decide whether to run Gear 2 (MTP Burst) or Gear 1 (1-token step)
            drafts: list[int] = []
            if entropy < h_low:
                max_m = min(num_drafts, remaining - 1)
                drafts = drafter(prompt_list + generated_ids + [t0], len(generated_ids), max_m)

            if not drafts:
                # --- GEAR 1: Standard 1-token pass ---
                generated_ids.append(t0)
                step_in = torch.tensor([[t0]], device=device, dtype=torch.long)
                out = model(input_ids=step_in, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                next_logits = out.logits[0, -1, :]
                prefix_len += 1
                forward_passes += 1
            else:
                # --- GEAR 2: Parallel Verification of [t0, d1, ..., dM] ---
                gear2_bursts += 1
                m = len(drafts)
                total_drafted += m

                block = torch.tensor([[t0] + drafts], device=device, dtype=torch.long)
                out = model(input_ids=block, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                block_logits = out.logits[0]  # shape: (1 + m, vocab_size)
                forward_passes += 1

                # Verify each draft token in order against the backbone's greedy prediction
                n_accepted = 0
                for i in range(m):
                    pred_id = int(torch.argmax(block_logits[i]).item())
                    if pred_id == drafts[i]:
                        n_accepted += 1
                    else:
                        break

                total_accepted += n_accepted

                # Commit t0 + all consecutively accepted drafts
                committed = [t0] + drafts[:n_accepted]
                hit_eos = False
                for tok in committed:
                    generated_ids.append(tok)
                    if tok == eos_id:
                        hit_eos = True
                        break
                if hit_eos:
                    break

                # KV-Cache Rollback: keep prefix + (1 + n_accepted) verified slots
                keep_len = prefix_len + 1 + n_accepted
                if n_accepted < m:
                    cache = truncate_kv_cache(cache, keep_len)

                # Grab the free next_logits from the last verified position!
                next_logits = block_logits[n_accepted]
                prefix_len = keep_len

        sync()
        elapsed = time.perf_counter() - t_start

    return {
        "ids": generated_ids,
        "elapsed": elapsed,
        "passes": forward_passes,
        "bursts": gear2_bursts,
        "drafted": total_drafted,
        "accepted": total_accepted,
    }


# 6. Zero-Training Drafters for Local Verification
def make_oracle_drafter(gold_ids: list[int], match_rate: float = 1.0):
    """Simulates trained MTP heads with a given per-token acceptance rate (e.g., 0.7 or 1.0)."""
    def drafter(_history: list[int], step_idx: int, m: int) -> list[int]:
        out: list[int] = []
        for i in range(1, m + 1):
            pos = step_idx + i
            if pos >= len(gold_ids):
                break
            # Deterministic corruption pattern to hit exact target match_rate
            if match_rate >= 1.0 or ((pos * 7 + i) % 10) < int(match_rate * 10):
                out.append(gold_ids[pos])
            else:
                out.append((gold_ids[pos] + 1) % 1000)  # Deliberate wrong draft to test KV rollback!
        return out
    return drafter

def ngram_prompt_drafter(history: list[int], _step_idx: int, m: int) -> list[int]:
    """Real zero-training drafter: searches history for the last 2 tokens and copies what followed."""
    if len(history) < 4:
        return []
    key = history[-2:]
    # Scan backward for most recent match of the 2-token suffix
    for i in range(len(history) - 3, 0, -1):
        if history[i - 1 : i + 1] == key:
            return history[i + 1 : i + 1 + m]
    return []


# 7. Run Part 1 & Part 2
if __name__ == "__main__":
    benchmark_bandwidth_1_5b()

    # Real Python coding prompt (MBPP-style)
    prompt = (
        "Write a Python function `merge_intervals(intervals)` that takes a list of [start, end] "
        "intervals, merges all overlapping intervals, and returns the sorted merged list. "
        "Include brief docstrings and a short example test."
    )
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)

    # Warmup
    _ = generate_greedy(input_ids, max_new_tokens=8)

    print("\n=== PART 2: Gear 2 Lossless Verification & Speedup Ceiling ===")
    greedy_ids, greedy_sec = generate_greedy(input_ids, max_new_tokens=200)
    greedy_tps = len(greedy_ids) / greedy_sec

    print(f"\n{'Mode':<26} | {'Tok/s':<8} | {'Speedup':<8} | {'Passes':<7} | {'Accept%':<8} | {'Exact Match?'}")
    print("-" * 82)
    print(f"{'Greedy (Gear 1)':<26} | {greedy_tps:<8.1f} | {'1.00x':<8} | {len(greedy_ids):<7d} | {'--':<8} | baseline")

    tests = [
        ("Gear 2 (N-Gram, 0-train)", ngram_prompt_drafter),
        ("Gear 2 (Sim MTP ~70%)",    make_oracle_drafter(greedy_ids, match_rate=0.7)),
        ("Gear 2 (Oracle 100%)",     make_oracle_drafter(greedy_ids, match_rate=1.0)),
    ]

    for label, drafter in tests:
        res = generate_gear2(input_ids, drafter=drafter, max_new_tokens=200, num_drafts=3, h_low=0.4)
        tps = len(res["ids"]) / res["elapsed"]
        speedup = tps / greedy_tps
        acc_pct = (100.0 * res["accepted"] / res["drafted"]) if res["drafted"] > 0 else 0.0
        exact = (res["ids"] == greedy_ids)
        print(
            f"{label:<26} | {tps:<8.1f} | {speedup:<7.2f}x | {res['passes']:<7d} | "
            f"{acc_pct:<7.1f}% | {'YES (100%)' if exact else 'NO (BUG!)'}"
        )

