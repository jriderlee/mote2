import json
import re
import time
import warnings
from typing import Any, cast
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedModel

warnings.filterwarnings("ignore", category=FutureWarning)

# 1. Config
N_PROBLEMS = 50         # ~10-15 mins on MacBook Air; bump to 100 for final paper
MAX_NEW_TOKENS = 512
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
RESULTS_FILE = "results_1_5b_gsm8k.json"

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


# 2. GSM8K Answer Helpers
def extract_gold_answer(answer_text: str) -> str:
    match = re.search(r"####\s*(-?[\d,\.]+)", answer_text)
    return match.group(1).replace(",", "").strip() if match else ""

def extract_model_answer(text: str) -> str:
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

def format_prompt(question: str) -> torch.Tensor:
    prompt = (
        f"{question}\n\n"
        "Solve step by step concisely, and end your final line with: #### <number>"
    )
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer(text, return_tensors="pt").input_ids.to(device)


# 3. Core Mote Math & Multi-Step KV-Cache Surgery
def compute_entropy_and_margin(logits: torch.Tensor):
    logits_f32 = logits.float()
    log_probs = F.log_softmax(logits_f32, dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum().item()
    top2_probs = torch.topk(probs, k=2).values
    margin = (top2_probs[0] - top2_probs[1]).item()
    return entropy, margin, log_probs

def build_multistep_mask(prefix_len: int, num_branches: int, step_d: int, device: str, dtype: torch.dtype):
    total_len = prefix_len + (step_d + 1) * num_branches
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((1, 1, num_branches, total_len), neg_inf, device=device, dtype=dtype)
    mask[:, :, :, :prefix_len] = 0.0
    for b in range(num_branches):
        for s in range(step_d + 1):
            mask[0, 0, b, prefix_len + s * num_branches + b] = 0.0
    return mask

def prune_multistep_kv_cache(cache, prefix_len: int, num_branches: int, depth: int, winner_idx: int):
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


# 4. Arm A & C: Greedy / Mote Multi-Step Engine
def generate_mote(
    question: str,
    max_new_tokens: int = MAX_NEW_TOKENS,
    enable_branching: bool = True,
    num_branches: int = 2,
    lookahead_depth: int = 5,
    h_threshold: float = 1.2,
    beta_margin: float = 0.15,
):
    input_ids = format_prompt(question)
    eos_id = tokenizer.eos_token_id
    generated_ids: list[int] = []
    forks = 0
    overturns = 0

    with torch.inference_mode():
        sync()
        t_start = time.perf_counter()

        out = model(input_ids=input_ids, use_cache=True)
        cache = out.past_key_values
        next_logits = out.logits[0, -1, :]
        prefix_len = input_ids.shape[1]

        while len(generated_ids) < max_new_tokens:
            entropy, margin, log_probs = compute_entropy_and_margin(next_logits)
            remaining = max_new_tokens - len(generated_ids)
            should_fork = enable_branching and (entropy > h_threshold) and (margin < beta_margin) and (remaining >= 1)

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
                depth = min(lookahead_depth, remaining)
                top_log_probs, curr_ids = torch.topk(log_probs, k=num_branches)

                branch_tokens: list[list[int]] = [[int(cid.item())] for cid in curr_ids]
                cum_scores = [float(lp.item()) for lp in top_log_probs]
                token_counts = [1 for _ in range(num_branches)]
                finished = [int(cid.item()) == eos_id for cid in curr_ids]

                branch_logits = next_logits
                for d in range(depth):
                    mask = build_multistep_mask(prefix_len, num_branches, d, device, dtype)
                    position_ids = torch.full((1, num_branches), prefix_len + d, device=device, dtype=torch.long)
                    start_slot = prefix_len + d * num_branches
                    cache_position = torch.arange(start_slot, start_slot + num_branches, device=device, dtype=torch.long)

                    out = model(
                        input_ids=curr_ids.unsqueeze(0),
                        attention_mask=mask,
                        position_ids=position_ids,
                        cache_position=cache_position,
                        past_key_values=cache,
                        use_cache=True,
                    )
                    cache = out.past_key_values
                    branch_logits = out.logits[0]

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
                next_logits = branch_logits[winner_idx]
                prefix_len += depth

        sync()
        elapsed = time.perf_counter() - t_start

    return {
        "text": tokenizer.decode(generated_ids, skip_special_tokens=True),
        "tokens": len(generated_ids),
        "elapsed": elapsed,
        "forks": forks,
        "overturns": overturns,
    }


# 5. Arm B: Native Hugging Face Full Beam Search (B=2)
def generate_beam_search(question: str, num_beams: int = 2, max_new_tokens: int = MAX_NEW_TOKENS):
    input_ids = format_prompt(question)
    prompt_len = input_ids.shape[1]

    with torch.inference_mode():
        sync()
        t_start = time.perf_counter()
        out_ids = model.generate(
            input_ids=input_ids,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            early_stopping=True,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tokenizer.eos_token_id,
        )
        sync()
        elapsed = time.perf_counter() - t_start

    new_ids = out_ids[0, prompt_len:]
    return {
        "text": tokenizer.decode(new_ids, skip_special_tokens=True),
        "tokens": int(new_ids.shape[0]),
        "elapsed": elapsed,
        "forks": 0,
        "overturns": 0,
    }


# 6. Run the 3-Arm Benchmark (Greedy vs Full Beam B=2 vs Mote D=5)
if __name__ == "__main__":
    print(f"Loading GSM8K test split ({N_PROBLEMS} problems)...")
    ds = load_dataset("openai/gsm8k", "main", split=f"test[:{N_PROBLEMS}]")

    print("Warming up GPU...")
    _ = generate_mote("What is 2+2?", max_new_tokens=8, enable_branching=False)
    _ = generate_mote("What is 2+2?", max_new_tokens=8, enable_branching=True, lookahead_depth=3, h_threshold=0.0, beta_margin=1.0)
    _ = generate_beam_search("What is 2+2?", num_beams=2, max_new_tokens=8)

    arm_names = ["Greedy", "Beam_B2", "Mote_D5"]
    stats = {
        name: {"correct": [], "tokens": 0, "elapsed": 0.0, "forks": 0, "overturns": 0}
        for name in arm_names
    }
    log_records: list[dict[str, Any]] = []

    print(f"\nRunning {N_PROBLEMS} GSM8K problems on {MODEL_ID}...\n")
    for idx, raw_item in enumerate(ds):
        item = cast(dict[str, Any], raw_item)
        q = str(item["question"])
        gold = extract_gold_answer(str(item["answer"]))

        results = {
            "Greedy":  generate_mote(q, enable_branching=False),
            "Beam_B2": generate_beam_search(q, num_beams=2),
            "Mote_D5": generate_mote(q, enable_branching=True, num_branches=2, lookahead_depth=5, h_threshold=1.2, beta_margin=0.15),
        }

        row_status = []
        rec: dict[str, Any] = {"idx": idx, "gold": gold}
        for name in arm_names:
            res = results[name]
            pred = extract_model_answer(res["text"])
            ok = is_correct(pred, gold)

            s = stats[name]
            s["correct"].append(ok)
            s["tokens"] += res["tokens"]
            s["elapsed"] += res["elapsed"]
            s["forks"] += res["forks"]
            s["overturns"] += res["overturns"]
            row_status.append(f"{name}={'OK' if ok else 'X'}({pred})")
            rec[name] = {"ok": ok, "pred": pred, "tokens": res["tokens"], "elapsed": round(res["elapsed"], 3), "forks": res["forks"]}

        log_records.append(rec)
        # Save after every problem so progress is never lost
        with open(RESULTS_FILE, "w") as f:
            json.dump(log_records, f, indent=2)

        print(f"[{idx+1:02d}/{N_PROBLEMS}] gold={gold:<6} | " + " | ".join(row_status))

        # Keep MPS memory clean across long runs
        if device == "mps" and (idx + 1) % 10 == 0:
            torch.mps.empty_cache()

    print("\n" + "=" * 90)
    print(f"{'Arm':<12} | {'Acc':<13} | {'Tok/s':<8} | {'Forks/Q':<8} | {'Overturns':<10} | {'vs Greedy (+fix / -brk)'}")
    print("-" * 90)

    greedy_results = stats["Greedy"]["correct"]
    for name in arm_names:
        s = stats[name]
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

        print(f"{name:<12} | {n_ok:2d}/{N_PROBLEMS} ({acc:5.1f}%) | {tps:<8.1f} | {forks_per_q:<8.1f} | {s['overturns']:<10d} | {flips}")
    print("=" * 90)
    print(f"Saved per-problem logs to {RESULTS_FILE}")
