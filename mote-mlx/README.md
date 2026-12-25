# mote

Lossless speculative decoding for a small local model on Apple Silicon.

`mote` runs Qwen2.5-1.5B-Instruct in 4-bit [MLX](https://github.com/ml-explore/mlx) with a small trained
drafter head (28 MB) on top. When the model is confident, the drafter guesses the next 4 tokens and the
model checks all of them in one pass. A token is printed only if it is the model's own top choice, so the
output matches plain greedy decoding up to rounding ties.

This is the installable part of [Mote](https://github.com/jriderlee/mote). The research engine, the
benchmarks and their logs are in the main repository.

```
mote "write a python function that checks if a string is a palindrome"
mote --compare "…"      # plain greedy, then mote, back to back: speedup + identical-token check
```

Apple Silicon Macs only (MLX). Needs Python 3.11+.

## Install

```bash
uv tool install "git+https://github.com/jriderlee/mote#subdirectory=mote-mlx"
uv tool install ./mote-mlx        # from a checkout of the repository
```

The first run downloads the 4-bit base model (about 0.9 GB) into `~/.cache/huggingface`; the drafter ships
with the package.

## Chat

```
mote chat                          # multi-turn REPL: /reset, /save [path], /exit
mote chat --context 8192 --system "You are a terse senior engineer."
printf 'q1\nq2\n' | mote chat      # piped: one turn per line, plain output
```

The KV cache is kept across turns, so each turn prefills only its new tokens (the stats line shows
`PREFILL n new · m reused`). History uses Qwen2.5's chat template, with each reply kept as the exact
tokens generated. When history + message + `--max-tokens` would pass `--context` (default 8,192 of the
model's 32,768), the oldest turns are dropped. Ctrl-C stops a reply and leaves the history as it was.
`/save` writes JSON, or Markdown when the path ends in `.md`. End a line with `\` to continue it.

## Measured (M5 MacBook Air, AC power, 60 MBPP tune problems, 2 reps)

| | tok/s | vs mlx-lm |
|---|---|---|
| mlx-lm's greedy decoding | 115.6 | 1.00x |
| This engine, greedy only | 109.6 | 0.95x |
| **mote** | **138.9** | **1.20x** |

`mote --compare` measures against this engine's own greedy loop, so it shows a larger ratio (1.27x here).

- Identical to greedy on 59/60 problems; the one difference is a 4-bit rounding near-tie (top-2 logit gap 0.016).
- Draft acceptance 24%, 1.97 tokens per verify pass, 1.6 ms per 4-token draft.
- Peak memory 1.24 GB.

Your numbers depend on the prompt. The drafter was trained on answers that are only code, so end a prompt with
"Return only the code." to see the speedup. Answers that explain themselves roughly break even, and plain prose
can come out up to a tenth slower than greedy ([details](https://github.com/jriderlee/mote#where-the-speedup-goes-away)).
On battery or in Low Power Mode everything runs much slower.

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
