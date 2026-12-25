# Reproducing the results

You need a Mac with Apple Silicon, Python 3.12 and [uv](https://docs.astral.sh/uv/). Plug it in, turn Low Power Mode off, and close everything else. The harness records the power state in every log. Absolute speeds will differ on another chip.

```sh
git clone https://github.com/jriderlee/mote && cd mote
uv sync                    # research engine
uv sync --group mlx        # adds MLX and the mote command
```

## Without running a model

The logs hold every token ID and timing, so the tables can be rebuilt in seconds.

```sh
uv run python scripts/report.py runs/s2c_tune170.jsonl
uv run python scripts/report.py runs/s3_mlx_tune60_quiet.jsonl --baseline Greedy_MLXLM
python scripts/make_figures.py --check      # figures match the logs
```

`report.py` ends with a list of goalposts and exits with status 1 if one fails. Two of the saved runs fail the thermal check, `s1_tune170` and `s3_mlx_tune60`, and [Benchmarks](benchmarks.md) says so where they are used.

## Rerunning

Write to a new file. The harness resumes a log that already exists, and the saved ones belong to the numbers in the docs. The PyTorch runs download the FP16 model, about 3 GB, the first time.

| Saved run | Command |
| --- | --- |
| `s0_tune170` | `uv run python scripts/run_harness.py --pool tune --reps 3 --arms stage0 --out runs/new.jsonl` |
| `s1_tune170` | `uv run python scripts/run_harness.py --pool tune --reps 1 --arms stage1 --out runs/new.jsonl` |
| `s2c_tune170` | `uv run python scripts/run_harness.py --pool tune --reps 1 --arms Greedy,MoteV2_G2_D4 --kernel mvgemv --out runs/new.jsonl` |
| `s2d_tune170` | `uv run python scripts/run_harness.py --pool tune --reps 1 --arms stage2d --kernel mvgemv --out runs/new.jsonl` |
| `s3_mlx_tune60_quiet` | `uv run --group mlx python scripts/run_harness_mlx.py --limit 60 --reps 2 --out runs/new.jsonl` |
| `s2a_profile` | `uv run python scripts/profile_forward.py --out runs/new.json` |
| `s2c_profile` | `uv run python scripts/profile_forward.py --kernel mvgemv --out runs/new.json` |
| `s2b_kernels` | `uv run --with mlx python scripts/kernel_bench.py --out runs/new.json` |

The `--kernel mvgemv` flag matters. Without it the harness uses PyTorch's stock kernels and the speedup is about 1.27×.

The logs record the engine's file hash and the commit they ran on. File paths have changed since then, so the hashes of a new run will not match the old ones.

## Held-out run

This is the run that is still missing: the final settings on all 257 MBPP test problems, once. It comes in two halves, because accuracy doesn't depend on the chip and speed does.

**Accuracy**, on a free Kaggle GPU: [`notebooks/heldout_kaggle.ipynb`](../notebooks/heldout_kaggle.ipynb). It checks that drafting leaves the answers alone, measures acceptance, and tests Gear 3 on problems nobody tuned on. Its tokens per second are for an NVIDIA GPU and say nothing about Mote's speedup.

**Speed**, on the Mac. Scaled from the 60-problem run, which took four minutes, this should take about 13:

```sh
uv run --group mlx python scripts/run_harness_mlx.py --pool test --reps 2 \
    --arms Greedy,Greedy_MLXLM,Mote_G2_D4 --out runs/heldout_mlx_test257.jsonl
uv run python scripts/report.py runs/heldout_mlx_test257.jsonl --baseline Greedy_MLXLM
```

The first 50 test problems were seen during early prototyping, so the clean part of the set is the other 207. The notebook reports both. Run each half once and report whatever it says.

## Against a draft model

mlx-lm has speculative decoding built in, using a smaller model as the drafter. It needs no training, so it is the comparison that decides whether a trained drafter is worth having. Two arms run it with Qwen2.5-0.5B-Instruct. Try it on the tuning problems first:

```sh
uv run --group mlx python scripts/run_harness_mlx.py --limit 60 --reps 2 \
    --arms Greedy,Greedy_MLXLM,Mote_G2_D4,Draft05B_D2,Draft05B_D4 --out runs/draft_model_tune60.jsonl
uv run python scripts/report.py runs/draft_model_tune60.jsonl --baseline Greedy_MLXLM
```

## Retraining the drafter

```sh
uv run python scripts/train_drafter.py --out checkpoints/new_drafter.pt
```

This needs an NVIDIA GPU with 16 GB, such as the free T4 on Colab or Kaggle. The original run set no random seed, so a new one gives a similar drafter and not an identical file.

## Rebuilding the drafter file

`scripts/export_mlx_drafter.py` converts `checkpoints/mtp_v2_onpolicy_qwen1_5b.pt` to the file bundled with `mote-mlx`, then checks that PyTorch and MLX draft the same tokens.

```sh
uv run --group mlx python scripts/export_mlx_drafter.py
```
