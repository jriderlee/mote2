import copy
import time
import torch
from typing import cast
from transformers import AutoModelForCausalLM, PreTrainedModel

# 1. Pick hardware (Apple Silicon GPU)
device = "mps" if torch.backends.mps.is_available() else "cpu"

def sync():
    if device == "mps":
        torch.mps.synchronize()

# 2. Load a real 0.5B model in FP16 (~1 GB in RAM)
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
print(f"Loading {model_id} -> {device}...")
model = cast(PreTrainedModel, AutoModelForCausalLM.from_pretrained(model_id)) 
model = model.to(device=device, dtype=torch.float16) # type: ignore
model.eval()

# 3. Simulate a 128-token prompt (Prefill) to build a realistic KV Cache
prefix_len = 128
prompt_ids = torch.randint(0, 1000, (1, prefix_len), device=device)

with torch.inference_mode():
    prefill_out = model(input_ids=prompt_ids, use_cache=True)
    base_cache = prefill_out.past_key_values

    # 4. Benchmark feeding k = 1, 2, 4, 8 tokens in ONE forward pass
    print(f"\nBenchmarking forward pass after a {prefix_len}-token prefix:\n")
    print(f"{'Tokens (k)':<12} | {'Time / Pass (ms)':<18} | {'Slowdown vs k=1':<16} | {'Time / Token (ms)'}")
    print("-" * 70)

    baseline_ms = None
    for k in [1, 2, 4, 8]:
        next_tokens = torch.randint(0, 1000, (1, k), device=device)

        # Warmup (compile Metal shaders before timing)
        _ = model(input_ids=next_tokens, past_key_values=copy.deepcopy(base_cache), use_cache=True)
        sync()

        # Time 30 runs
        runs = 30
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
        slowdown = avg_ms / baseline_ms
        ms_per_tok = avg_ms / k

        print(f"{k:<12} | {avg_ms:<18.2f} | {slowdown:<16.2f}x | {ms_per_tok:.2f} ms")
