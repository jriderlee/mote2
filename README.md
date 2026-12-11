# Mote

Entropy-gated speculative decoding for fast LLM inference on Apple Silicon.

On MBPP (170-problem tune split, Apple M5, 24 GB), Gear 2 runs **1.58× faster
than greedy decoding** (49.6 vs 31.4 tok/s) at the same pass@1 (97/170), with
token-identical output on 168/170 problems — the other 2 are FP16 argmax ties
(top-2 logit gap < 0.25). Every accepted token is verified by the full model,
so Gear 2 does not change what the model would have generated.

## How it works

- **Gear 1** — a plain greedy step.
- **Gear 2** — a small trained MTP head drafts up to 4 tokens; one forward pass
  verifies them and the engine accepts the longest correct prefix.
- **Gear 3** — tree lookahead that forks at low-entropy, low-margin positions.
- `mote/mvgemv.py` — a Metal multi-vector GEMV kernel, so verifying *k* tokens
  streams the weights once instead of *k* times.

## Quick start

Requires macOS on Apple Silicon, Python 3.12 and [uv](https://docs.astral.sh/uv/).
The harness downloads Qwen2.5-1.5B-Instruct (~3 GB) from Hugging Face on first run.

```sh
uv sync
uv run pytest                        # 245 tests, CPU-only

# Evaluate: greedy baseline + Gear-2 draft-and-verify on the tune split
uv run python run_harness.py --pool tune --reps 1 --arms stage1 \
    --out runs/s1_tune170.jsonl

# Summarize and check the lossless / thermal goalposts
uv run python report.py runs/s1_tune170.jsonl \
    --reference-run runs/s0_tune170.jsonl
```

## Layout

| Path | What it is |
| --- | --- |
| `src/lw_llm_lab/mote/` | Engine (gears 1–3), MTP head, Metal kernel, static draft trees, loader |
| `src/lw_llm_lab/evalkit/` | Harness protocol, stats, run log, reporting |
| `run_harness.py`, `report.py` | Evaluation entry points |
| `runs/` | Saved run logs behind the numbers above |
| `tests/` | 245 tests (tiny model, CPU) |
| `milestone*.py`, `results_*.json` | Historical stage scripts and results, superseded by `src/` |

`mtp_v2_onpolicy_qwen1_5b.pt` is the on-policy MTP head used by
`mote/load.py`. Training code is not included.

## Notes

- Numbers are from the tunable MBPP split, not a held-out test set.
- The Python package and CLI are still named `lw-llm-lab`; Mote is the project.

## License

Apache-2.0 — see [LICENSE](LICENSE).
