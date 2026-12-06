import re
import time
import warnings
from typing import Any, cast
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

# Keep terminal output clean during the benchmark loop
warnings.filterwarnings("ignore", category=FutureWarning)

# 1. Config
N_PROBLEMS = 25        # Start with 25 (~4-5 mins on MacBook Air); bump to 50-100 for final paper
MAX_NEW_TOKENS = 512
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"

device = "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16

def sync():
    if device == "mps":
        torch.mps.synchronize()

print(f"Loading {MODEL_ID} onto {device}...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = cast(PreTrainedModel, AutoModelForCausalLM.from_pretrained(MODEL_ID))
model = model.to(device=device, dtype=dtype) # type: ignore
model.eval()


# 2. GSM8K Answer Extraction Helpers
def extract_gold_answer(answer_text: str) -> str:
    """GSM8K ground-truth answers always end with '#### <number>'."""
    match = re.search(r"####\s*(-?[\d,\.]+)", answer_text)
    return match.group(1).replace(",", "").strip() if match else ""

def extract_model_answer(text: str) -> str:
    """Look for '#### <number>' first; otherwise fall back to the last number in the response."""
    match = re.search(r"####\s*\$?\s*(-?[\d,\.]+)", text)
    if match:
        return match.group(1).replace(",", "").strip()
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else ""

def is_correct(pred: str, gold: str) -> bool:
    if not pred or not gold:
        return False
    try:
        return abs(float(pred) - float(gold)) < 1e-4
    except ValueError:
        return pred == gold


# 3. Core Mote Math & KV-Cache Surgery (Same as Milestone 2)
def compute_entropy_and_margin(logits: torch.Tensor):
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum().item()
    top2_probs = torch.topk(probs, k=2).values
    margin = (top2_probs[0] - top2_probs[1]).item()
    return entropy, margin, log_probs

def build_sibling_mask(prefix_len: int, num_branches: int, device: str, dtype: torch.dtype):
    neg_inf = torch.finfo(dtype).min
    mask = torch.zeros((1, 1, num_branches, prefix_len + num_branches), device=device, dtype=dtype)
    cand_block = torch.full((num_branches, num_branches), neg_inf, device=device, dtype=dtype)
    cand_block.fill_diagonal_(0.0)
    mask[:, :, :, prefix_len:] = cand_block
    return mask

def prune_kv_cache(cache, prefix_len: int, winner_idx: int):
    win_pos = prefix_len + winner_idx

    def keep_winner(t: torch.Tensor) -> torch.Tensor:
        return torch.cat([t[:, :, :prefix_len, :], t[:, :, win_pos : win_pos + 1, :]], dim=2)

    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        for i in range(len(cache.key_cache)):
            cache.key_cache[i] = keep_winner(cache.key_cache[i])
            cache.value_cache[i] = keep_winner(cache.value_cache[i])
    elif hasattr(cache, "layers"):
        for layer in cache.layers:
            if layer.keys is not None:
                layer.keys = keep_winner(layer.keys)
                layer.values = keep_winner(layer.values)

    if hasattr(cache, "_seen_tokens"):
        cache._seen_tokens = prefix_len + 1
    return cache


# 4. Mote Generation Loop
def generate_mote(
    question: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    enable_branching: bool = True,
    num_branches: int = 2,
    h_threshold: float = 1.2,
    beta_margin: float = 0.15,
    rule: str = "joint_prob",
    lam: float = 0.3,
):
    prompt = (
        f"{question}\n\n"
        "Solve step by step concisely, and end your final line with: #### <number>"
    )
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    input_ids = tokenizer(text, return_tensors="pt").input_ids.to(device)

    eos_id = tokenizer.eos_token_id
    generated_ids = []
    forks = 0
    overturns = 0

    with torch.inference_mode():
        sync()
        t_start = time.perf_counter()

        out = model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[0, -1, :]
        prefix_len = input_ids.shape[1]

        for _ in range(max_new_tokens):
            entropy, margin, log_probs = compute_entropy_and_margin(next_logits)
            should_fork = enable_branching and (entropy > h_threshold) and (margin < beta_margin)

            if not should_fork:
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
                forks += 1
                top_log_probs, cand_ids = torch.topk(log_probs, k=num_branches)

                mask = build_sibling_mask(prefix_len, num_branches, device, dtype)
                position_ids = torch.full((1, num_branches), prefix_len, device=device, dtype=torch.long)
                cache_position = torch.arange(prefix_len, prefix_len + num_branches, device=device, dtype=torch.long)

                out = model(
                    input_ids=cand_ids.unsqueeze(0),
                    attention_mask=mask,
                    position_ids=position_ids,
                    cache_position=cache_position,
                    past_key_values=cache,
                    use_cache=True,
                )
                cache = out.past_key_values
                branch_logits = out.logits[0]

                scores = []
                for i in range(num_branches):
                    next_h, _, next_lp = compute_entropy_and_margin(branch_logits[i])
                    if rule == "joint_prob":
                        score = top_log_probs[i].item() + next_lp.max().item()
                    elif rule == "weighted_entropy":
                        # Balance candidate probability against next-step uncertainty
                        score = top_log_probs[i].item() - lam * next_h
                    else:
                        raise ValueError(f"Unknown rule: {rule}")
                    scores.append(score)

                winner_idx = int(max(range(num_branches), key=lambda i: scores[i]))
                chosen_id = int(cand_ids[winner_idx].item())
                if winner_idx != 0:
                    overturns += 1

                generated_ids.append(chosen_id)
                if chosen_id == eos_id:
                    break

                cache = prune_kv_cache(cache, prefix_len, winner_idx)
                next_logits = branch_logits[winner_idx]
                prefix_len += 1

        sync()
        elapsed = time.perf_counter() - t_start

    return {
        "text": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "tokens": len(generated_ids),
        "elapsed": elapsed,
        "forks": forks,
        "overturns": overturns,
    }


# 5. Run the 3-Arm Benchmark
if __name__ == "__main__":
    print(f"Loading GSM8K test split ({N_PROBLEMS} problems)...")
    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{N_PROBLEMS}]")

    # Warmup GPU so timing is fair across all arms
    print("Warming up GPU...")
    _ = generate_mote("What is 2+2?", max_new_tokens=8, enable_branching=False)
    _ = generate_mote("What is 2+2?", max_new_tokens=8, enable_branching=True, h_threshold=0.0, beta_margin=1.0)

    arms = {
        "Greedy": dict(enable_branching=False),
        "Mote_K2_Joint": dict(enable_branching=True, num_branches=2, h_threshold=1.2, beta_margin=0.15, rule="joint_prob"),
        "Mote_K2_WEnt": dict(enable_branching=True, num_branches=2, h_threshold=1.2, beta_margin=0.15, rule="weighted_entropy", lam=0.3),
    }

    stats = {
        name: {"correct": [], "tokens": 0, "elapsed": 0.0, "forks": 0, "overturns": 0}
        for name in arms
    }

    print(f"\nRunning {N_PROBLEMS} GSM8K problems across {len(arms)} arms...\n")
    for idx, raw_item in enumerate(ds):
        item = cast(dict[str, Any], raw_item)
        q = str(item["question"])
        gold = extract_gold_answer(str(item["answer"]))

        row_status = []

        for name, kwargs in arms.items():
            res = generate_mote(q, **kwargs)
            pred = extract_model_answer(res["text"])
            ok = is_correct(pred, gold)

            s = stats[name]
            s["correct"].append(ok)
            s["tokens"] += res["tokens"]
            s["elapsed"] += res["elapsed"]
            s["forks"] += res["forks"]
            s["overturns"] += res["overturns"]
            row_status.append(f"{name}={'OK' if ok else 'X'}({pred})")

        print(f"[{idx+1:02d}/{N_PROBLEMS}] gold={gold:<6} | " + " | ".join(row_status))

    # Print Summary Table
    print("\n" + "=" * 88)
    print(f"{'Arm':<16} | {'Acc':<12} | {'Tok/s':<8} | {'Forks/Q':<8} | {'Overturns':<10} | {'vs Greedy (+fix / -brk)'}")
    print("-" * 88)

    greedy_results = stats["Greedy"]["correct"]
    for name, s in stats.items():
        n_ok = sum(s["correct"])
        acc = 100.0 * n_ok / N_PROBLEMS
        tps = s["tokens"] / s["elapsed"] if s["elapsed"] > 0 else 0.0
        forks_per_q = s["forks"] / N_PROBLEMS

        if name == "Greedy":
            flips = "baseline"
        else:
            fixed = sum(1 for g, m in zip(greedy_results, s["correct"]) if (not g) and m)
            broke = sum(1 for g, m in zip(greedy_results, s["correct"]) if g and (not m))
            flips = f"+{fixed} fixed / -{broke} broke"

        print(f"{name:<16} | {n_ok:2d}/{N_PROBLEMS} ({acc:4.1f}%) | {tps:<8.1f} | {forks_per_q:<8.1f} | {s['overturns']:<10d} | {flips}")
    print("=" * 88)
