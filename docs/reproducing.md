# Reproducing the results

You need a Mac with Apple Silicon, Python 3.12 and [uv](https://docs.astral.sh/uv/). Plug it in, turn Low Power Mode off, and close everything else. The harness records the power state in every log. Absolute speeds will differ on another chip.

```sh
git clone https://github.com/jriderlee/mote2 && cd mote2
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

This is the run that is still missing: the final configurations on all 257 MBPP test problems, three repetitions, with pauses whenever the laptop gets warm. Scaled from `s0_tune170`, which took 36 minutes, it should take around two hours plus the pauses.

```sh
uv run python scripts/run_harness.py --pool test --reps 3 --arms final \
    --kernel mvgemv --cooldown --out runs/final_test257.jsonl
uv run python scripts/report.py runs/final_test257.jsonl
```

The first 50 test problems were seen during early prototyping, so the clean part of the set is the other 207. Run it once and report whatever it says.

## Rebuilding the drafter file

`scripts/export_mlx_drafter.py` converts `checkpoints/mtp_v2_onpolicy_qwen1_5b.pt` to the file bundled with `mote-mlx`, then checks that PyTorch and MLX draft the same tokens.

```sh
uv run --group mlx python scripts/export_mlx_drafter.py
```
