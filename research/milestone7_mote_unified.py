import json
import re
import subprocess
import sys
import time
import warnings
from typing import Any, cast
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

warnings.filterwarnings("ignore", category=FutureWarning)

# 1. Config
N_PROBLEMS = 50
MAX_NEW_TOKENS = 384
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MTP_CKPT_PATH = "mtp_heads_qwen1_5b.pt"
RESULTS_FILE = "results_1_5b_mote_unified_mbpp.json"

device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16

def sync():
    if device == "mps":
        torch.mps.synchronize()


# 2. MTP Head Definition (Must match train_mtp_heads.py)
class ResBlock(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.act(self.linear(x))


class MTPHeads(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int = 3):
        super().__init__()
        self.heads = nn.ModuleList([ResBlock(hidden_size) for _ in range(num_heads)])

    def draft(self, h_last: torch.Tensor, lm_head_weight: torch.Tensor, m: int) -> list[int]:
        """
        Stack all `m` projected hidden states into shape (m, hidden_size) so we only
        stream the giant lm_head weights from RAM ONCE per burst.
        """
        proj = torch.stack([self.heads[k](h_last) for k in range(m)], dim=0)
        logits = F.linear(proj, lm_head_weight)
        return logits.argmax(dim=-1).tolist()


# 3. Load Backbone + Trained MTP Heads
print(f"Loading {MODEL_ID} onto {device}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model: Any = AutoModelForCausalLM.from_pretrained(MODEL_ID)
model = model.to(device=device, dtype=dtype)
model.eval()
lm_head_weight: torch.Tensor = model.lm_head.weight

print(f"Loading trained MTP heads from {MTP_CKPT_PATH}...")
ckpt = torch.load(MTP_CKPT_PATH, map_location="cpu", weights_only=True)
mtp = MTPHeads(hidden_size=int(ckpt["hidden_size"]), num_heads=int(ckpt["num_heads"]))
mtp.load_state_dict(ckpt["state_dict"])
mtp = mtp.to(device=device, dtype=dtype)
mtp.eval()
NUM_MTP_HEADS = int(ckpt["num_heads"])


# 4. MBPP Prompting & Safe Unit-Test Runner
def format_mbpp_prompt(task_prompt: str, test_list: list[str]) -> torch.Tensor:
    example_test = test_list[0] if test_list else ""
    user_msg = (
        f"{task_prompt}\n"
        f"Your code should pass this test:\n{example_test}\n\n"
        "Return ONLY the Python code inside a ```python ... ``` block, with no extra explanation."
    )
    messages = [{"role": "user", "content": user_msg}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(device)

def extract_python_code(text: str) -> str:
    match = re.search(r"```(?:python)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else text.strip()

def run_unit_tests(code: str, test_imports: list[str], test_list: list[str], timeout_sec: float = 3.0) -> bool:
    if not code:
        return False
    imports_block = "\n".join(test_imports) if test_imports else ""
    tests_block = "\n".join(test_list)
    full_script = f"{imports_block}\n\n{code}\n\n{tests_block}\n"
    try:
        proc = subprocess.run([sys.executable, "-c", full_script], capture_output=True, timeout=timeout_sec)
        return proc.returncode == 0
    except Exception:
        return False


# 5. Math & KV-Cache Surgery (Shared by Gear 2 & Gear 3)
def compute_entropy_and_margin(logits: torch.Tensor):
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum().item()
    top2_probs = torch.topk(probs, k=2).values
    margin = (top2_probs[0] - top2_probs[1]).item()
    return entropy, margin, log_probs

def build_multistep_mask(prefix_len: int, num_branches: int, step_d: int):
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


# 6. The Unified Mote Engine (Gear 1 + Gear 2 + Gear 3)
def generate_mote_unified(
    input_ids: torch.Tensor,
    max_new_tokens: int = MAX_NEW_TOKENS,
    enable_gear2: bool = True,
    enable_gear3: bool = True,
    h_low: float = 0.4,          # Gear 2 MTP burst trigger
    h_high: float = 1.2,         # Gear 3 Fork trigger
    beta_margin: float = 0.15,   # Gear 3 Top-2 margin trigger
    num_branches: int = 2,
    lookahead_depth: int = 5,
):
    eos_id = tokenizer.eos_token_id
    generated_ids: list[int] = []

    gear1_steps = 0
    gear2_bursts = 0
    gear3_forks = 0
    overturns = 0
    drafted_total = 0
    accepted_total = 0

    with torch.inference_mode():
        sync()
        t_start = time.perf_counter()

        # Call backbone.model directly so we get `last_hidden_state` for MTP at zero extra cost
        base_out = model.model(input_ids=input_ids, use_cache=True)
        cache = base_out.past_key_values
        h_last = base_out.last_hidden_state[0, -1, :]         # (1536,)
        next_logits = F.linear(h_last, lm_head_weight)        # (vocab_size,)
        prefix_len = input_ids.shape[1]

        while len(generated_ids) < max_new_tokens:
            entropy, margin, log_probs = compute_entropy_and_margin(next_logits)
            remaining = max_new_tokens - len(generated_ids)

            use_gear3 = enable_gear3 and (entropy > h_high) and (margin < beta_margin) and (remaining >= 1)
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
                    mask = build_multistep_mask(prefix_len, num_branches, d)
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
                    branch_h = base_out.last_hidden_state[0]           # (K, 1536)
                    branch_logits = F.linear(branch_h, lm_head_weight) # (K, vocab_size)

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
                # ---------------- GEAR 2: Low-Entropy MTP Parallel Burst ----------------
                t0 = int(torch.argmax(next_logits).item())
                if t0 == eos_id:
                    generated_ids.append(t0)
                    break

                gear2_bursts += 1
                m = min(NUM_MTP_HEADS, remaining - 1)
                drafts = mtp.draft(h_last, lm_head_weight, m)
                drafted_total += m

                block = torch.tensor([[t0] + drafts], device=device, dtype=torch.long)
                base_out = model.model(input_ids=block, past_key_values=cache, use_cache=True)
                cache = base_out.past_key_values
                block_h = base_out.last_hidden_state[0]                # (1 + m, 1536)
                block_logits = F.linear(block_h, lm_head_weight)       # (1 + m, vocab_size)

                n_accepted = 0
                for i in range(m):
                    if int(torch.argmax(block_logits[i]).item()) == drafts[i]:
                        n_accepted += 1
                    else:
                        break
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
                gear1_steps += 1
                chosen_id = int(torch.argmax(next_logits).item())
                generated_ids.append(chosen_id)
                if chosen_id == eos_id:
                    break

                step_in = torch.tensor([[chosen_id]], device=device, dtype=torch.long)
                base_out = model.model(input_ids=step_in, past_key_values=cache, use_cache=True)
                cache = base_out.past_key_values
                h_last = base_out.last_hidden_state[0, -1, :]
                next_logits = F.linear(h_last, lm_head_weight)
                prefix_len += 1

        sync()
        elapsed = time.perf_counter() - t_start

    return {
        "text": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "ids": generated_ids,
        "tokens": len(generated_ids),
        "elapsed": elapsed,
        "gear1": gear1_steps,
        "gear2": gear2_bursts,
        "gear3": gear3_forks,
        "overturns": overturns,
        "drafted": drafted_total,
        "accepted": accepted_total,
    }


# 7. Run 3-Arm Benchmark: Greedy vs Mote-Gear2 (Speed) vs Mote-Unified (Speed + Smarts)
if __name__ == "__main__":
    print(f"Loading MBPP sanitized test split ({N_PROBLEMS} problems)...")
    ds = load_dataset("google-research-datasets/mbpp", "sanitized", split=f"test[:{N_PROBLEMS}]")

    print("Warming up GPU...")
    warm_ids = format_mbpp_prompt("Write a function add(a, b) that returns a + b.", ["assert add(1, 2) == 3"])
    _ = generate_mote_unified(warm_ids, max_new_tokens=8, enable_gear2=False, enable_gear3=False)
    _ = generate_mote_unified(warm_ids, max_new_tokens=8, enable_gear2=True, enable_gear3=False, h_low=10.0)
    _ = generate_mote_unified(warm_ids, max_new_tokens=8, enable_gear2=False, enable_gear3=True, h_high=0.0, beta_margin=1.0)

    arm_configs = {
        "Greedy":       dict(enable_gear2=False, enable_gear3=False),
        "Mote_G2_Only": dict(enable_gear2=True,  enable_gear3=False, h_low=0.4),
        "Mote_Unified": dict(enable_gear2=True,  enable_gear3=True,  h_low=0.4, h_high=1.2, beta_margin=0.15),
    }

    stats = {
        name: {"passed": [], "tokens": 0, "elapsed": 0.0, "gear2": 0, "gear3": 0, "drafted": 0, "accepted": 0, "exact_matches": 0}
        for name in arm_configs
    }
    log_records: list[dict[str, Any]] = []

    print(f"\nRunning {N_PROBLEMS} MBPP problems on {MODEL_ID}...\n")
    for idx, raw_item in enumerate(ds):
        item = cast(dict[str, Any], raw_item)
        task_id = int(item["task_id"])
        input_ids = format_mbpp_prompt(str(item["prompt"]), list(item["test_list"]))

        results = {name: generate_mote_unified(input_ids, **cfg) for name, cfg in arm_configs.items()}
        greedy_ids = results["Greedy"]["ids"]

        row_status = []
        rec: dict[str, Any] = {"idx": idx, "task_id": task_id}
        for name in arm_configs:
            res = results[name]
            code = extract_python_code(res["text"])
            ok = run_unit_tests(code, list(item["test_imports"]), list(item["test_list"]))

            s = stats[name]
            s["passed"].append(ok)
            s["tokens"] += res["tokens"]
            s["elapsed"] += res["elapsed"]
            s["gear2"] += res["gear2"]
            s["gear3"] += res["gear3"]
            s["drafted"] += res["drafted"]
            s["accepted"] += res["accepted"]
            if res["ids"] == greedy_ids:
                s["exact_matches"] += 1

            row_status.append(f"{name}={'PASS' if ok else 'FAIL'}({res['tokens']/res['elapsed']:.0f}t/s)")
            rec[name] = {"pass": ok, "tokens": res["tokens"], "elapsed": round(res["elapsed"], 3)}

        log_records.append(rec)
        with open(RESULTS_FILE, "w") as f:
            json.dump(log_records, f, indent=2)

        print(f"[{idx+1:02d}/{N_PROBLEMS}] task={task_id:<4} | " + " | ".join(row_status))

        if device == "mps" and (idx + 1) % 10 == 0:
            torch.mps.empty_cache()

    greedy_tps = stats["Greedy"]["tokens"] / stats["Greedy"]["elapsed"]
    greedy_passed = stats["Greedy"]["passed"]

    print("\n" + "=" * 102)
    print(f"{'Arm':<14} | {'pass@1':<13} | {'Tok/s':<7} | {'Speedup':<8} | {'Accept%':<8} | {'G2/Q':<6} | {'G3/Q':<5} | {'vs Greedy'}")
    print("-" * 102)
    for name in arm_configs:
        s = stats[name]
        n_ok = sum(s["passed"])
        acc = 100.0 * n_ok / N_PROBLEMS
        tps = s["tokens"] / s["elapsed"]
        speedup = tps / greedy_tps
        acc_pct = (100.0 * s["accepted"] / s["drafted"]) if s["drafted"] > 0 else 0.0

        if name == "Greedy":
            flips = "baseline"
        else:
            fixed = sum(1 for g, m in zip(greedy_passed, s["passed"]) if (not g) and m)
            broke = sum(1 for g, m in zip(greedy_passed, s["passed"]) if g and (not m))
            flips = f"+{fixed} / -{broke} (exact={s['exact_matches']}/{N_PROBLEMS})"

        print(
            f"{name:<14} | {n_ok:2d}/{N_PROBLEMS} ({acc:5.1f}%) | {tps:<7.1f} | {speedup:<7.2f}x | "
            f"{acc_pct:<7.1f}% | {s['gear2']/N_PROBLEMS:<6.1f} | {s['gear3']/N_PROBLEMS:<5.1f} | {flips}"
        )
    print("=" * 102)
    print(f"Saved results to {RESULTS_FILE}")
