# Architecture

Mote has two engines that share one algorithm. The research engine in [`src/mote/engine.py`](../src/mote/engine.py) runs FP16 weights on PyTorch and carries every idea that was tried. The engine in [`mote-mlx/src/mote_mlx/engine.py`](../mote-mlx/src/mote_mlx/engine.py) runs 4-bit weights on MLX and keeps only what paid off. The gears below are named the way the code names them.

## The loop

```mermaid
flowchart LR
    A[Next-token logits] --> B{Entropy H}
    B -- "H below 0.8" --> C[Gear 2<br>draft 4, check in one pass]
    B -- "otherwise" --> D[Gear 1<br>one greedy step]
    B -. "H above 1.2 and margin below 0.15<br>research engine only" .-> E[Gear 3<br>two parallel continuations]
    C --> A
    D --> A
    E --> A
```

For next-token probabilities $p$, the gate uses the entropy in nats and, for Gear 3, the gap between the two most likely tokens:

```math
H = -\sum_i p_i \ln p_i \qquad \text{margin} = p_{(1)} - p_{(2)}
```

The logits for the next token are always known before the gate runs, so the first token of a burst, $t_0$, is never a guess. It is the model's own choice.

## Drafting

The drafter is one small block with 14.2 million parameters. It starts from the base model's last hidden state $h_0$ and the token $t_0 = d_0$, and rolls forward:

```math
u_i = h_{i-1} + W_f\,[\mathrm{norm}(h_{i-1});\ \mathrm{norm}(\mathrm{emb}(d_{i-1}))]
```

```math
h_i = u_i + W_2\,\mathrm{SiLU}(W_1\,\mathrm{norm}(u_i))
```

```math
d_i = \arg\max_{v \in S}\ (E\,h_i)_v
```

$E$ is the base model's output matrix restricted to a shortlist $S$ of 12,288 tokens, out of 151,936. The shortlist holds the most frequent tokens in 2,000 examples from a Python instruction dataset, topped up with other ASCII tokens. Scoring the full vocabulary four times per burst would cost more than the drafts are worth. A token outside the shortlist can never be drafted, but the model can still produce it, so the shortlist affects speed and never the output.

Drafting four tokens takes about 3.7 ms in PyTorch and 1.6 ms in MLX.

### Training

[`train_drafter.py`](../scripts/train_drafter.py) trains the block in two phases on one 16 GB GPU, with the base model frozen.

First the base model answers 1,280 instructions from a public Python dataset, greedily. Training on the model's own answers matters because drafts are judged against what this model would write, not against good Python. Every prompt ends by asking for code and nothing else, which is also how the benchmark asks. That choice is why the drafter is weak on prose.

Then the block learns to continue those answers. From $h_t$ and the token at $t + 1$ it predicts the token at $t + 2$, and it feeds its own state forward to predict the next two. The three cross-entropy losses are weighted 1, 0.8 and 0.64. Optimization is AdamW for three epochs, with a cosine schedule from $5 \times 10^{-4}$ and an effective batch of 16.

Two details to know when reading the results. The block was trained to chain three drafts and is run with four, so the fourth is an extrapolation. And 38 of the 1,280 prompts were longer than the 128-token limit and lost their ending.

No MBPP task appears in the training prompts word for word. Three of the 257 test problems are close to one, such as finding the larger of two numbers. Overlap could only affect speed, because the base model alone decides the output.

## Checking and rollback

The engine runs $[t_0, d_1, \dots, d_4]$ through the base model in one pass. Row $i$ of the result holds the model's own choice after $d_i$. Drafts are accepted from the left while they match that choice, and everything after the first mismatch is discarded, because it was scored on a prefix the model wouldn't have written.

After $n$ accepted drafts the text has grown by $n + 1$ tokens, and row $n$ already contains the logits for the next step, so even a burst with no accepted drafts costs no extra pass. The rejected tail is cut off the KV cache.

Every token in the output is therefore the model's argmax given the tokens before it, which is what greedy decoding produces. The exception is rounding. A pass over five tokens adds numbers in a different order from a pass over one, and when the top two logits are nearly equal the order can decide between them. The benchmark harness re-scores every divergence and fails the run unless the two tokens were the model's top two and their logits were within 0.25. The largest gap in any saved run is 0.031.

## The Metal kernel

Decoding is limited by memory bandwidth. The model has 3.09 GB of FP16 weights and the M5's peak is 153 GB/s, so one pass can't take less than about 20 ms, however many tokens it scores.

PyTorch didn't get that benefit. For one token it uses a matrix-vector kernel. For two or more it switches to a matrix-matrix kernel that streams the weights more slowly, and the pass jumps from 29.5 to 40.4 ms.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/verify-cost-dark.svg">
  <img src="figures/verify-cost-light.svg" width="880" alt="Line chart of milliseconds per forward pass against tokens checked. Stock PyTorch jumps from 29.5 to 40.4 between one and two tokens and stays there. Mote's kernel goes from 30.2 at one token to 32.2 at eight.">
</picture>

[`mvgemv.py`](../src/mote/mvgemv.py) replaces both with one kernel for one to eight input vectors. Each SIMD group owns four output rows, reads each block of weights once, and multiplies it against all $k$ inputs before moving on. $k$ is a compile-time constant, so there is one variant per batch size.

The order of additions for a given output doesn't depend on $k$. On the M5, all of the model's matrix shapes gave bit-identical results whether a vector was computed alone or in a batch of eight. That makes greedy and drafted decoding agree more often as well: 168 of 170 answers are identical, against 164 with the stock kernels.

A rough estimate shows why the kernel mattered so much. If a burst yields $\tau$ tokens, takes $T_5$ to check and $T_d$ to draft, then inside bursts the speedup over greedy steps of length $T_1$ is

```math
\frac{\tau\,T_1}{T_5 + T_d}
```

With $\tau = 2.06$ from the benchmark and pass times from the profile, that is about 1.4× on stock PyTorch and 1.8× with the kernel. Greedy steps and prompt processing bring the measured figures down to 1.27× and 1.58×.

MLX's quantized matrix multiply has no such jump, so the `mote` command uses it directly.

## Gear 3

When $H > 1.2$ and the margin is below 0.15, the research engine takes the top two tokens and grows each greedily into a five-token continuation, both in one batch. A mask hides each branch from the other. The branch with the higher mean log-probability wins and the other's slots are removed from the KV cache.

Gear 3 changes the output on purpose, so it is not lossless and is never compared with greedy for equality. It also didn't help; see [Benchmarks](benchmarks.md#gear-3).

It did expose a bug worth describing. The gate used to run once per loop iteration, on the next token only. When Gear 2 accepted three drafts, those three positions never reached the gate, so Gear 2 silently cancelled forks that Gear 3 would have made, and the combined engine's output depended on how many tokens were drafted. With `gear3_aware_acceptance=True`, the engine evaluates the Gear 3 condition on each accepted row and stops accepting at the first position that should fork. The combined engine then matches Gear 3 alone on 164 of 170 answers, and all six exceptions are rounding ties.

## Draft trees

[`tree.py`](../src/mote/tree.py) lets a burst check a small tree of guesses in place of a single chain, so a wrong first guess can be rescued by a sibling. A block may hold up to seven drafted nodes because the kernel handles eight rows. Trees raised tokens per burst but cost more to draft and check than they returned, so the default is still a chain of four.
