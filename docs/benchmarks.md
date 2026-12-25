# Benchmarks

All runs use Qwen2.5-1.5B-Instruct on an Apple M5 with 24 GB of memory, on AC power, generating up to 384 tokens per problem. Every number here can be recomputed from [`runs/`](../runs/) with `scripts/report.py`.

The problems are the 170 in the sanitized MBPP train, validation and prompt splits. These are the problems the settings were chosen on. The first 50 of the 257 test problems were used in early prototypes, and the full test split has not been run.

## The mote command

4-bit weights on MLX, the first 60 of the 170 problems, two timing repetitions. From [`s3_mlx_tune60_quiet`](../runs/s3_mlx_tune60_quiet.jsonl).

| | tok/s | Against mlx-lm greedy (95% CI) | pass@1 | Same as greedy |
| --- | ---: | --- | ---: | ---: |
| mlx-lm greedy | 115.6 | | 30/60 | 60/60 |
| Mote's own greedy loop | 109.6 | 0.95× (0.94 to 0.96) | 30/60 | |
| Mote | 138.9 | 1.20× (1.15 to 1.25) | 30/60 | 59/60 |

mlx-lm is the baseline because it is what you would otherwise run. Its greedy loop is 5% faster than Mote's, since it queues the next step before the last one finishes and Mote's loop waits for each token. Measured against its own greedy loop Mote is 1.27× faster.

24% of drafted tokens were accepted, for 1.97 tokens per burst. Peak memory was 1.24 GB. An [earlier run](../runs/s3_mlx_tune60.jsonl) gave 1.28× against Mote's greedy loop, but the machine slowed by 9.6% during it, which fails the harness's thermal check.

## The research engine

FP16 weights on PyTorch, all 170 problems, speedups against greedy decoding with the same kernel.

| Run | Kernel | Greedy tok/s | Mote tok/s | Speedup (95% CI) | Same as greedy |
| --- | --- | ---: | ---: | --- | ---: |
| [`s0_tune170`](../runs/s0_tune170.jsonl), 3 repetitions | Stock | 31.4 | 39.8 | 1.27× (1.23 to 1.31) | 164/170 |
| [`s2c_tune170`](../runs/s2c_tune170.jsonl) | Mote | 31.4 | 49.6 | 1.58× (1.53 to 1.63) | 168/170 |
| [`s2d_tune170`](../runs/s2d_tune170.jsonl) | Mote | 30.6 | 45.7 | 1.50× (1.45 to 1.55) | 168/170 |

The last two rows are the same configuration, run 22 minutes apart. The intervals describe variation between problems, not between runs, and the gap between the rows is a fair picture of the second kind. Both had one timing repetition. pass@1 was 97/170 for greedy and for Mote in all three.

Accepted drafts supplied 4,046 of the 8,557 tokens in `s2c_tune170`, or 47%. Per problem the speedup ran from 1.14× to 2.78×, with a median of 1.55×.

What gets drafted depends on the kind of token (`scripts/draft_share.py`):

| Token | Count | From drafts |
| --- | ---: | ---: |
| Line breaks and indentation | 1,254 | 74% |
| Digits | 554 | 62% |
| Python keywords | 912 | 61% |
| Punctuation and operators | 2,328 | 43% |
| Names and other words | 3,509 | 34% |

## Prompt style

The benchmark prompts all ask for code only. This check measures how drafting holds up on other prompts. Acceptance was measured with the 4-bit weights and the shipped drafter on eleven prompts, up to 320 tokens each. The code-only rows end with the benchmark's closing instruction, or with "Return only the code." where marked. The last column is an estimate from step times fitted to `s3_mlx_tune60_quiet`: 8.6 ms for a greedy step, 12.2 ms for a burst and 34 ms fixed. On that run's own answers the fit is off by 7% on average.

| Prompt | Answer | Accepted per burst | Estimated speedup |
| --- | --- | ---: | ---: |
| Merge two sorted lists | Code only | 2.06 | 2.02× |
| Write a Python function that returns the first n Fibonacci numbers ("Return only the code.") | Code only | 1.97 | 1.94× |
| Write a Python Stack class with push, pop, peek and is_empty, plus pytest tests for each method | Code only | 1.47 | 1.63× |
| Write a Python LRU cache class with get and put methods ("Return only the code.") | Code only | 1.15 | 1.48× |
| Write a Python command line script that reads a CSV file and prints the mean of each numeric column | Code only | 1.13 | 1.39× |
| Write a Python LRU cache class with get and put methods | Code only | 0.88 | 1.30× |
| Write a python function that checks if a string is a palindrome | Code only | 0.87 | 1.27× |
| Write a python function that checks if a string is a palindrome | Code and explanation | 0.57 | 1.10× |
| Merge two sorted lists | Code and explanation | 0.51 | 1.04× |
| Explain what this Python code does: `[x*x for x in range(10) if x % 2]` | Prose | 0.41 | 0.99× |
| Explain how a hash table works | Prose | 0.22 | 0.91× |

A burst breaks even when $1 + a = 12.2 / 8.6$, or $a \approx 0.42$ accepted drafts. Prose falls at or below that and code above it. Within the two answers that mix them, code got 0.9 and 1.1 accepted per burst and prose got 0.2. The data is in [`prompt_acceptance.json`](../runs/prompt_acceptance.json).

## Gear 3

Stock kernel, 170 problems, from [`s1_tune170`](../runs/s1_tune170.jsonl).

| | pass@1 | Fixed / broke | $p$ (McNemar) | Speed against greedy |
| --- | ---: | ---: | ---: | ---: |
| Greedy | 97/170 | | | |
| Gear 2 | 97/170 | 0 / 0 | 1.0 | 1.27× |
| Gear 3 | 98/170 | 1 / 0 | 1.0 | 0.97× |
| Gears 2 and 3 | 98/170 | 1 / 0 | 1.0 | 1.21× |

Gear 3 fired on 0.7 positions per problem and changed one result. Prototypes had suggested more. On the first 50 MBPP test problems it scored 31 against greedy's 29, and on 50 GSM8K problems 31 against 34. Differences of two or three problems in 50 are noise, and the larger run confirmed it.

This run also fails the thermal check. The machine slowed by 6.3% over its six arms. Arm order is shuffled for every problem, so the ratios are less affected than the raw speeds.

## Draft trees

Mote kernel, 170 problems, from [`s2d_tune170`](../runs/s2d_tune170.jsonl).

| Shape | Drafted | Tokens per burst | Draft time | Speedup (95% CI) |
| --- | ---: | ---: | ---: | --- |
| Chain of 4 | 4 | 2.06 | 4.07 ms | 1.50× (1.45 to 1.55) |
| Chain of 4, tree code path | 4 | 2.06 | 3.32 ms | 1.52× (1.47 to 1.57) |
| Chain of 7 | 7 | 2.09 | 5.73 ms | 1.37× (1.32 to 1.42) |
| `w2d4` | 7 | 2.23 | 3.79 ms | 1.40× (1.36 to 1.44) |
| `w3d3` | 7 | 2.23 | 3.04 ms | 1.41× (1.37 to 1.45) |

`w2d4` tries the top two first tokens and follows the main path four deep. `w3d3` tries the top three and goes three deep. Three more drafts in the chain added 0.03 tokens per burst. The trees added 0.17, which didn't cover the extra checking.

## Kernels

Milliseconds for one full forward pass, median of 30, averaged over two repeats. From [`s2a_profile`](../runs/s2a_profile.json) and [`s2c_profile`](../runs/s2c_profile.json).

| Tokens in the pass | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Stock PyTorch | 29.5 | 40.4 | 40.8 | 41.0 |
| Mote's Metal kernel | 30.2 | 30.7 | 31.0 | 32.2 |

[`s2b_kernels`](../runs/s2b_kernels.json) compares PyTorch's kernels with MLX's matrix multiply and two versions of the custom kernel, on the matrix shapes the model uses.

## How the harness keeps itself honest

- The order of the arms is shuffled for every problem, with a recorded seed.
- A fixed greedy prompt is timed every ten problems. If its speed drifts by more than 3% between the first and last third of a run, the run fails.
- Speedups are total tokens over total time, with 95% intervals from 10,000 bootstrap resamples of problems.
- An arm that claims to match greedy is compared token by token. Each difference is re-scored, and the run fails unless it is a tie between the model's top two choices.
- Accuracy changes are tested with an exact McNemar test on paired results.
- The code that runs the tests is the same as the prototypes used, and a unit test keeps it that way.
