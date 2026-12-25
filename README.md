<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/header-dark.svg">
  <img src="docs/figures/header-light.svg" width="880" alt="Mote. The name is drawn in dots beside 38 rows of small dots. Each row is one benchmark answer and each dot one token. The amber dots came from accepted drafts.">
</picture>

*Each row is one benchmark answer and each dot is one token. Amber tokens were guessed by a small drafter and confirmed by the model, several at a time. Over the full run that was 47% of all tokens.*

[![Tests](https://github.com/jriderlee/mote/actions/workflows/tests.yml/badge.svg)](https://github.com/jriderlee/mote/actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-b86e00)](LICENSE)
![Platform: Apple Silicon](https://img.shields.io/badge/platform-Apple_Silicon-59636e)

Mote makes a small language model, Qwen2.5-1.5B-Instruct, write Python about 1.2× faster on a Mac without changing the answer. A 28 MB drafter guesses the next few tokens whenever the model is confident, and the model checks all the guesses in one pass. A token is only printed if the model would have picked it anyway.

This repository holds the `mote` command, the research engine it grew out of, a Metal kernel that makes checking several tokens cost about the same as checking one, and the raw log of every run quoted below.

## Try it

You need an Apple Silicon Mac and [uv](https://docs.astral.sh/uv/).

```sh
uv tool install "git+https://github.com/jriderlee/mote#subdirectory=mote-mlx"

mote "write a python function that checks if a string is a palindrome"
mote --compare "Write a Python LRU cache class with get and put methods. Return only the code."
mote chat
```

`--compare` runs greedy decoding, then Mote, and checks that the tokens match. `chat` keeps the KV cache between turns. Ask for code only if you want to see the speedup; [explanations don't get one](#where-the-speedup-goes-away).

The first run downloads the 4-bit base model, about 0.9 GB. More options are in [`mote-mlx/`](mote-mlx/README.md).

## How it works

A language model spends most of each step reading its own weights from memory. Reading them once to score five tokens takes little longer than reading them once to score one, so a correct guess is nearly free. This is speculative decoding. Mote adds a gate in front of it.

After every step Mote computes the entropy $H$ of the model's next-token distribution. If $H < 0.8$ nats the model is confident, and the drafter proposes four tokens. Otherwise Mote takes one ordinary greedy step.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/burst-dark.svg">
  <img src="docs/figures/burst-light.svg" width="880" alt="One burst. After the token for, the drafter guesses c, in, s and a closing bracket. The model agrees with the first three and picks if in place of the bracket. The text grows by four tokens in one pass.">
</picture>

*A real burst from the prompt above, on the way to `''.join(c for c in s if c.isalnum())`. The rejected guess is dropped, and the model's own choice, `if`, starts the next step at no extra cost.*

Drafts land best where code is predictable. In the benchmark, 74% of line breaks and indents came from drafts, along with 61% of Python keywords and 34% of names and other words. Below is one of those answers, with the drafted tokens shaded.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/tokens-dark.svg">
  <img src="docs/figures/tokens-light.svg" width="880" alt="A generated Python function that returns the n most expensive items. Shaded tokens came from accepted drafts. They are mostly indentation, line endings, keywords and punctuation.">
</picture>

*27 of these 59 tokens came from drafts (MBPP task 585).*

## Results

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/speed-dark.svg">
  <img src="docs/figures/speed-light.svg" width="880" alt="Bar chart of tokens per second. On 4-bit MLX, mlx-lm greedy reaches 115.6 and Mote 138.9. On FP16 PyTorch, greedy reaches 31.4 and Mote 49.6.">
</picture>

| | Speedup (95% CI) | Same tokens as greedy | pass@1, greedy and Mote | Run |
| --- | --- | --- | --- | --- |
| `mote`, against mlx-lm greedy | 1.20× (1.15 to 1.25) | 59 of 60 answers | 30/60 and 30/60 | [`s3_mlx_tune60_quiet`](runs/s3_mlx_tune60_quiet.jsonl) |
| Research engine, against greedy | 1.58× (1.53 to 1.63) | 168 of 170 answers | 97/170 and 97/170 | [`s2c_tune170`](runs/s2c_tune170.jsonl) |
| Research engine, repeat run | 1.50× (1.45 to 1.55) | 168 of 170 answers | 97/170 and 97/170 | [`s2d_tune170`](runs/s2d_tune170.jsonl) |

The three answers that differ all split at a tie. The model's top two choices were within 0.04 logits of each other, and scoring five tokens at once rounds differently from scoring one.

These numbers come from one Apple M5 with 24 GB of memory, on the MBPP problems the settings were tuned on. The full held-out set has not been run yet; [the commands are here](docs/reproducing.md#held-out-run). Across the 170 problems in the 1.58× run the speedup ranged from 1.14× to 2.78×.

### Where the speedup goes away

Every benchmark prompt says to return only code, and so did every prompt the drafter was trained on. It is bad at guessing English. On the M5 a burst has to get about 0.42 drafts accepted to pay for itself. In a check on eleven prompts, code-only answers got between 0.9 and 2.1, and explanations in plain prose got 0.2 to 0.4.

| What the model writes | Accepted per burst | Estimated speed against greedy |
| --- | ---: | ---: |
| Code only | 0.9 to 2.1 | 1.3× to 2.0× |
| Code with an explanation, the model's default style | 0.5 to 0.6 | 1.0× to 1.1× |
| Prose only | 0.2 to 0.4 | 0.9× to 1.0× |

The [estimates](docs/benchmarks.md#prompt-style) combine the measured acceptance with step times fitted to the M5 benchmark.

## The kernel

The first PyTorch version was only 1.27× faster, because checking wasn't as cheap as the theory says. PyTorch on Apple GPUs uses a different matrix kernel as soon as there is more than one token, and that kernel reads memory more slowly. Mote's Metal kernel reads each weight once however many tokens are in the batch, up to eight.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/verify-cost-dark.svg">
  <img src="docs/figures/verify-cost-light.svg" width="880" alt="Line chart of milliseconds per forward pass against tokens checked. Stock PyTorch jumps from 29.5 to 40.4 between one and two tokens and stays there. Mote's kernel goes from 30.2 at one token to 32.2 at eight.">
</picture>

MLX doesn't have this problem, so the `mote` command doesn't need the kernel. [Architecture](docs/architecture.md) covers it in detail.

## What didn't work

Mote started out with a third gear. At uncertain positions ($H > 1.2$ and a top-two margin under 0.15) it explored two continuations in parallel and kept the better one. An early 50-problem test looked promising, 31 correct against 29. On 170 problems it fixed one answer, broke none ($p = 1.0$) and ran at 0.97× greedy speed. It is still in the research engine and is not in the `mote` command.

Draft trees, which hedge by checking alternative guesses in the same pass, accepted slightly more tokens per pass (2.23 against 2.06) and were slower overall, at about 1.4×. The full tables are in [Benchmarks](docs/benchmarks.md).

## Related work

The parts are known; this project puts them together for one small model on Apple hardware and measures what each one is worth there.

Checking several guesses in one pass is [speculative decoding](https://arxiv.org/abs/2211.17192). Drafting from the base model's own hidden state follows [EAGLE](https://arxiv.org/abs/2401.15077) and the multi-token prediction head in [DeepSeek-V3](https://arxiv.org/abs/2412.19437). The short drafting vocabulary is the idea in [FR-Spec](https://arxiv.org/abs/2502.14856). [AdaEDL](https://arxiv.org/abs/2410.18351) and [SVIP](https://arxiv.org/abs/2411.18462) also use entropy to decide how much to draft. They look at the drafter's entropy while it drafts, and Mote looks at the base model's entropy before drafting starts.

## Run the research code

```sh
git clone https://github.com/jriderlee/mote && cd mote
uv sync
uv run pytest                                                  # tiny model on the CPU, about a minute
uv run python scripts/report.py runs/s2c_tune170.jsonl         # recompute the 1.58× row from its log
```

[Reproducing the results](docs/reproducing.md) has the command behind every run.

| Path | Contents |
| --- | --- |
| [`mote-mlx/`](mote-mlx/) | The installable `mote` command: 4-bit MLX engine, chat, bundled drafter |
| [`src/mote/`](src/mote/) | Research engine on PyTorch: gears, drafter, Metal kernel, draft trees |
| [`src/mote/evalkit/`](src/mote/evalkit/) | Evaluation: shuffled arm order, thermal probes, bootstrap intervals, divergence checks |
| [`scripts/`](scripts/) | Drafter training, benchmark runners, report, profiler, figure generator |
| [`notebooks/`](notebooks/) | The held-out accuracy run, for Kaggle |
| [`runs/`](runs/) | Raw logs: every token ID, timing and gate decision |
| [`research/`](research/) | The first nine prototypes and their results, kept as they were |
| [`docs/`](docs/) | [Architecture](docs/architecture.md), [benchmarks](docs/benchmarks.md), [reproducing](docs/reproducing.md) |

## Limits

- It works with one base model, Qwen2.5-1.5B-Instruct. The drafter reads that model's hidden states and can't be moved to another.
- It decodes greedily. There is no temperature or sampling.
- The drafter was trained on code-only Python answers. It helps little when the model explains itself, and can make plain prose up to a tenth slower than greedy.
- It has not been compared with other drafting methods on this hardware, such as mlx-lm's own speculative decoding with a small draft model. The harness has [arms for that](docs/reproducing.md#against-a-draft-model).

## License and citation

Apache 2.0, see [LICENSE](LICENSE). The base model is downloaded separately under its own license. If you use Mote in your work, [CITATION.cff](CITATION.cff) has the details, and GitHub's "Cite this repository" button will format them.
