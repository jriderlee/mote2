# Prototypes

These are the nine scripts Mote grew out of, written in early December 2026 and kept as they were. They are here to show how the design got where it is. Nothing in `src/` imports them, and the results that count are in [Benchmarks](../docs/benchmarks.md).

| Script | Question | What came of it |
| --- | --- | --- |
| `milestone1_bandwidth_check.py` | Does a pass over several tokens cost much more than a pass over one? | The premise for everything after. |
| `milestone2_branching_engine.py` | Can the model explore two continuations at once and drop the loser from the KV cache? | The first Gear 3. |
| `milestone3gsm8k_eval.py` | Do one-step forks help on GSM8K with a 0.5B model? | One-token lookahead only, replaced by 3b. |
| `milestone3b_multistep_eval.py` | Is a lookahead of 1, 3 or 5 tokens better? | Five was used from here on. |
| `milestone4_1_5b_beam_eval.py` | How does that compare with beam search on the 1.5B model? | GSM8K, 50 problems: greedy 34, beam 35, Mote 31. [Results](results/results_1_5b_gsm8k.json) |
| `milestone5_mbpp_code_eval.py` | And on code? | MBPP, 50 problems: greedy 29, beam 29, Mote 31. [Results](results/results_1_5b_mbpp.json) |
| `milestone6_gear2_mtp_verify.py` | How fast could draft-and-verify be with perfect drafts? | The first Gear 2. |
| `milestone7_mote_unified.py` | All three gears with a first trained drafter. | 31.2 tok/s against 30.7 for greedy, so the drafter had to improve. [Results](results/results_1_5b_mote_unified_mbpp.json) |
| `milestone8_mote_v2_eval.py` | The same with a second drafter that sees the token it follows. | 39.8 tok/s against 31.2. Became `src/mote/`. [Results](results/results_1_5b_mote_v2_mbpp.json) |

The scripts expect to run from a folder that holds their checkpoint, and write their results there. Milestone 8 needs a copy of `checkpoints/mtp_v2_onpolicy_qwen1_5b.pt`. Milestone 7 needs an older drafter that isn't in the repository, so it can't be rerun.

The 50 MBPP problems used in milestones 5, 7 and 8 are the first 50 of the test split.
