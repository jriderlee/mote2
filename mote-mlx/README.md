# mote

Lossless speculative decoding for a local coding model on Apple Silicon.

`mote` runs Qwen2.5-1.5B-Instruct in 4-bit [MLX](https://github.com/ml-explore/mlx) with a small trained
drafter head (28 MB) on top. When the model is confident, the drafter guesses the next 4 tokens and the
model checks all of them in one pass. Every token it prints is the one plain greedy decoding would have
printed, so the speedup costs nothing in output quality.

```
mote "write a python function that checks if a string is a palindrome"
mote --compare "…"      # plain greedy, then mote, back to back: speedup + identical-token check
```

Apple Silicon Macs only (MLX). Needs Python 3.10+.

## Install

```bash
uv tool install ./mote-mlx        # from a checkout of this repo
```

The first run downloads the 4-bit base model (about 0.9 GB) into `~/.cache/huggingface`; the drafter ships
with the package.

## Measured (M5 MacBook Air, AC power, 60 MBPP tune problems, 2 reps)

| | tok/s | vs greedy |
|---|---|---|
| Plain greedy (this engine) | 109.6 | 1.00x |
| mlx-lm's own greedy | 115.6 | 1.05x |
| **mote** | **138.9** | **1.27x** |

- Identical to greedy on 59/60 problems; the one difference is a 4-bit rounding near-tie (top-2 logit gap 0.016).
- Draft acceptance 24%, 1.97 tokens per verify pass, 1.6 ms per 4-token draft.
- Peak memory 1.24 GB.

Your numbers depend on the prompt (code with predictable stretches speeds up most) and on power state:
on battery or in Low Power Mode everything runs much slower.

## How it works

1. **Entropy gate.** After each step the model's next-token entropy is checked. Below 0.8 nats, draft; otherwise take one ordinary greedy step.
2. **Draft.** The drafter (a 14M-parameter head reading the model's last hidden state) proposes 4 tokens from a 12,288-token code vocabulary.
3. **Verify.** The base model scores `[t0, d1..d4]` in one forward pass. The longest prefix where the model's own argmax agrees is kept; the rest is rolled back out of the KV cache.

## Options

```
--compare        run greedy then mote on the same prompt and compare
--greedy         greedy only (no drafting)
--max-tokens N   default 1024
--h-low X        entropy gate threshold (default 0.8)
--plain          plain text output (automatic when piped)
```
