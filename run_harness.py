#!/usr/bin/env python3
"""Stage 0 harness: runs MBPP through the UNCHANGED milestone8 engine with a
trustworthy protocol (seeded arm order, timing reps, thermal probes, saved
token IDs, lossless-divergence diagnosis). Summarize with report.py.

Examples
  # Goalpost run: reproduce the old first-50 greedy numbers + lossless audit
  uv run python run_harness.py --pool test --limit 50 --reps 1 --out runs/s0_repro50.jsonl
  # Full timing run on the test split
  uv run python run_harness.py --pool test --reps 3 --out runs/s0_test257.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from lw_llm_lab.evalkit import mbpp, protocol  # noqa: E402
from lw_llm_lab.evalkit.runlog import RunLog  # noqa: E402

ENGINE_FILE = ROOT / "milestone8_mote_v2_eval.py"

# Arm configs are passed straight to milestone8.generate_mote_v2(**cfg).
ARM_REGISTRY: dict[str, dict] = {
    "Greedy":            dict(enable_gear2=False, enable_gear3=False),
    "MoteV2_G2_D4":      dict(enable_gear2=True, enable_gear3=False, num_drafts=4, h_low=0.8),
    "MoteV2_G2_D3":      dict(enable_gear2=True, enable_gear3=False, num_drafts=3, h_low=0.6),
    "MoteV2_G3_Only":    dict(enable_gear2=False, enable_gear3=True, h_high=1.2, beta_margin=0.15),
    "MoteV2_Unified_D4": dict(enable_gear2=True, enable_gear3=True, num_drafts=4, h_low=0.8, h_high=1.2, beta_margin=0.15),
    "MoteV2_Unified_D3": dict(enable_gear2=True, enable_gear3=True, num_drafts=3, h_low=0.6, h_high=1.2, beta_margin=0.15),
}
DEFAULT_ARMS = "Greedy,MoteV2_G2_D4,MoteV2_Unified_D4"   # same three arms as results_1_5b_mote_v2_mbpp.json
PROBE_TASK = ("Write a function fib(n) that returns the n-th Fibonacci number.", ["assert fib(10) == 55"])


def lossless_arms_of(arms: dict[str, dict]) -> list[str]:
    """Gear 2 alone is lossless by construction (Gear 1 trivially so). generate_mote_v2 defaults enable_gear3=True."""
    return [n for n, c in arms.items() if not c.get("enable_gear3", True)]


def select_arms(spec: str, baseline: str) -> dict[str, dict]:
    names = [s.strip() for s in spec.split(",") if s.strip()]
    unknown = [n for n in names if n not in ARM_REGISTRY]
    if unknown:
        raise SystemExit(f"unknown arms {unknown}; choose from {list(ARM_REGISTRY)}")
    if baseline not in names:
        raise SystemExit(f"baseline {baseline!r} must be one of the selected arms")
    return {n: dict(ARM_REGISTRY[n]) for n in names}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=["tune", "test"], required=True)
    ap.add_argument("--limit", type=int, default=None, help="first N problems of the pool (dataset order)")
    ap.add_argument("--arms", default=DEFAULT_ARMS, help=f"comma list from {list(ARM_REGISTRY)}")
    ap.add_argument("--baseline", default="Greedy")
    ap.add_argument("--reps", type=int, default=3, help="timing repetitions per arm per problem")
    ap.add_argument("--seed", type=int, default=0, help="seeds the per-problem arm order")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--probe-every", type=int, default=10)
    ap.add_argument("--out", required=True, help="JSONL run log (re-running the same command resumes it)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    arms = select_arms(args.arms, args.baseline)
    lossless = lossless_arms_of(arms)
    engine_sha = sha256_file(ENGINE_FILE)

    # Importing milestone8 loads Qwen + the MTP head + the shortlist (its module-level code).
    sys.path.insert(0, str(ROOT))
    import torch
    import torch.nn.functional as F
    import transformers
    import milestone8_mote_v2_eval as m8

    problems = mbpp.load_problems(args.pool, args.limit)
    if args.pool == "test":
        mbpp.assert_disjoint(mbpp.load_problems("tune"), problems)

    config = {
        "harness_version": 1, "pool": args.pool, "limit": args.limit, "task_ids": [int(p["task_id"]) for p in problems],
        "arms": arms, "baseline": args.baseline, "lossless_arms": lossless, "reps": args.reps, "seed": args.seed,
        "max_new_tokens": args.max_new_tokens, "probe_every": args.probe_every,
        "model_id": m8.MODEL_ID, "dtype": str(m8.dtype), "device": m8.device,
        "mtp_ckpt": m8.MTP_CKPT_PATH, "mtp_ckpt_sha256": sha256_file(ROOT / m8.MTP_CKPT_PATH),
        "engine_file_sha256": engine_sha,
    }
    env = {
        "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "mem_bytes": sh(["sysctl", "-n", "hw.memsize"]),
        "power": (sh(["pmset", "-g", "batt"]).splitlines() or ["?"])[0],
        "low_power_mode": sh(["pmset", "-g"]).count("lowpowermode 1") > 0,
        "os": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "git_commit": sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    log = RunLog(ROOT / args.out, {"config": config, "env": env})
    print(f"Machine: {env['chip']} | {env['power']} | low power mode: {env['low_power_mode']}")

    def generate(inp, **cfg):
        cfg.setdefault("max_new_tokens", args.max_new_tokens)
        return m8.generate_mote_v2(inp, **cfg)

    def make_input(item):
        return m8.format_mbpp_prompt(str(item["prompt"]), list(item["test_list"]))

    def check_pass(item, text):
        code = mbpp.extract_python_code(text)
        return mbpp.run_unit_tests(code, list(item["test_imports"]), list(item["test_list"]))

    def diagnose(inp, base_ids, arm_ids, pos):
        """Re-score the baseline's prefix at the divergence: how close was the top-1/top-2 race?
        Uses one full-prefix pass (yet another kernel path), so treat the gap as a magnitude."""
        with torch.inference_mode():
            prefix = torch.tensor([base_ids[:pos]], device=inp.device, dtype=torch.long)
            full = torch.cat([inp, prefix], dim=1) if pos > 0 else inp
            h = m8.model.model(input_ids=full, use_cache=False).last_hidden_state[0, -1, :]
            logits = F.linear(h, m8.lm_head_weight).float()
            vals, idx = torch.topk(logits, 2)
        arm_tok = arm_ids[pos] if pos < len(arm_ids) else None
        return {
            "pos": pos,
            "base_tok": base_ids[pos] if pos < len(base_ids) else None,
            "arm_tok": arm_tok,
            "top1_tok": int(idx[0]), "top2_tok": int(idx[1]),
            "top2_gap": float(vals[0] - vals[1]),
            "arm_tok_is_runner_up": arm_tok == int(idx[1]),
        }

    probe_inp = m8.format_mbpp_prompt(*PROBE_TASK)

    def probe():
        m8.sync()
        r = m8.generate_mote_v2(probe_inp, max_new_tokens=96, enable_gear2=False, enable_gear3=False)
        return {"tokens": r["tokens"], "elapsed": r["elapsed"], "tok_s": r["tokens"] / r["elapsed"]}

    def after(completed):
        if m8.device == "mps" and completed % 10 == 0:
            torch.mps.empty_cache()

    def show(idx, rec):
        parts = []
        for n in arms:
            a = rec["arms"][n]
            flag = "" if a.get("diverges_at") is None else f" div@{a['diverges_at']}"
            parts.append(f"{n}={'PASS' if a['pass'] else 'FAIL'}({a['tokens'] / a['elapsed']:.0f}t/s{flag})")
        print(f"[{idx + 1:03d}/{len(problems)}] task={rec['task_id']:<4} " + " | ".join(parts), flush=True)

    print("Warming up...")
    for cfg in (dict(enable_gear2=False, enable_gear3=False),
                dict(enable_gear2=True, enable_gear3=False, h_low=10.0),
                dict(enable_gear2=False, enable_gear3=True, h_high=0.0, beta_margin=1.0)):
        m8.generate_mote_v2(probe_inp, max_new_tokens=8, **cfg)

    protocol.run_eval(
        problems, arms=arms, generate_fn=generate, make_input=make_input, check_pass=check_pass,
        runlog=log, reps=args.reps, seed=args.seed, baseline=args.baseline, lossless_arms=lossless,
        diagnose_fn=diagnose, probe_fn=probe, probe_every=args.probe_every,
        on_problem=show, after_problem=after,
    )
    print(f"\nDone. Summarize with:\n  uv run python report.py {args.out}")


if __name__ == "__main__":
    main()
