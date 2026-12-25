#!/usr/bin/env python3
"""Evaluation harness: runs MBPP through the Mote engine (src/mote)
with a trustworthy protocol (seeded arm order, timing reps, thermal probes,
saved token IDs + gate traces, divergence diagnosis). Summarize with report.py.

Arms named like the Stage 0 ones run with gear3_aware_acceptance=False, i.e.
exactly milestone8's behavior; *_Fixed arms run with the Stage 1 fix.

Examples
  # Stage 1 goalpost run (fidelity vs Stage 0 + fixed-Unified equivalence)
  uv run python scripts/run_harness.py --pool tune --reps 1 --arms stage1 --out runs/s1_tune170.jsonl
  uv run python scripts/report.py runs/s1_tune170.jsonl --reference-run runs/s0_tune170.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mote.evalkit import mbpp, protocol  # noqa: E402
from mote.evalkit.runlog import RunLog  # noqa: E402

ENGINE_FILES = [ROOT / "src/mote" / f for f in ("core.py", "engine.py", "load.py", "mvgemv.py", "tree.py")]

# Arm configs are passed straight to MoteEngine.generate(**cfg).
_OLD = dict(gear3_aware_acceptance=False)    # milestone8 gating (the bug)
_FIX = dict(gear3_aware_acceptance=True)     # Stage 1 gating
ARM_REGISTRY: dict[str, dict] = {
    "Greedy":                  dict(enable_gear2=False, enable_gear3=False),
    "MoteV2_G2_D4":            dict(enable_gear2=True, enable_gear3=False, num_drafts=4, h_low=0.8),
    "MoteV2_G2_D3":            dict(enable_gear2=True, enable_gear3=False, num_drafts=3, h_low=0.6),
    "MoteV2_G3_Only":          dict(enable_gear2=False, enable_gear3=True, h_high=1.2, beta_margin=0.15),
    "MoteV2_Unified_D4":       dict(enable_gear2=True, enable_gear3=True, num_drafts=4, h_low=0.8, h_high=1.2, beta_margin=0.15, **_OLD),
    "MoteV2_Unified_D3":       dict(enable_gear2=True, enable_gear3=True, num_drafts=3, h_low=0.6, h_high=1.2, beta_margin=0.15, **_OLD),
    "MoteV2_Unified_D4_Fixed": dict(enable_gear2=True, enable_gear3=True, num_drafts=4, h_low=0.8, h_high=1.2, beta_margin=0.15, **_FIX),
    "MoteV2_Unified_D3_Fixed": dict(enable_gear2=True, enable_gear3=True, num_drafts=3, h_low=0.6, h_high=1.2, beta_margin=0.15, **_FIX),
    # Stage 2d: tree verification (Gear 2 only, so lossless -> must equal Greedy)
    "MoteV2_G2_Tree_Chain4":   dict(enable_gear2=True, enable_gear3=False, h_low=0.8, tree="chain4"),
    "MoteV2_G2_Tree_Chain7":   dict(enable_gear2=True, enable_gear3=False, h_low=0.8, tree="chain7"),
    "MoteV2_G2_Tree_W2D4":     dict(enable_gear2=True, enable_gear3=False, h_low=0.8, tree="w2d4"),
    "MoteV2_G2_Tree_W3D3":     dict(enable_gear2=True, enable_gear3=False, h_low=0.8, tree="w3d3"),
    # per-arm kernel override (the run's --kernel is the default for arms without one)
    "Greedy_Torch":            dict(enable_gear2=False, enable_gear3=False, kernel="torch"),
    "MoteV2_G2_D4_Torch":      dict(enable_gear2=True, enable_gear3=False, num_drafts=4, h_low=0.8, kernel="torch"),
}
PRESETS = {
    "stage0": "Greedy,MoteV2_G2_D4,MoteV2_Unified_D4",   # same three arms as research/results/results_1_5b_mote_v2_mbpp.json
    "stage1": "Greedy,MoteV2_G2_D4,MoteV2_Unified_D4,MoteV2_G3_Only,MoteV2_Unified_D4_Fixed,MoteV2_Unified_D3_Fixed",
    "stage2d": "Greedy,MoteV2_G2_D4,MoteV2_G2_Tree_Chain4,MoteV2_G2_Tree_Chain7,MoteV2_G2_Tree_W2D4,MoteV2_G2_Tree_W3D3",
    # the accuracy half of the held-out run; needs no Metal kernel, so it also runs on an NVIDIA GPU
    "heldout": "Greedy,MoteV2_G2_D4,MoteV2_G3_Only,MoteV2_Unified_D4_Fixed",
    # run with --kernel mvgemv: arms without a kernel key use the custom kernel
    "final": "Greedy,MoteV2_G2_D4,MoteV2_G3_Only,MoteV2_Unified_D4_Fixed,Greedy_Torch,MoteV2_G2_D4_Torch",
}
DEFAULT_ARMS = "stage0"
ENGINE_DEFAULTS = dict(enable_gear2=True, enable_gear3=True, num_drafts=3, h_low=0.6, h_high=1.2, beta_margin=0.15,
                       num_branches=2, lookahead_depth=5, gear3_aware_acceptance=False)
PROBE_TASK = ("Write a function fib(n) that returns the n-th Fibonacci number.", ["assert fib(10) == 55"])


def full_cfg(cfg: dict) -> dict:
    return {**ENGINE_DEFAULTS, **cfg}


def equivalences_of(arms: dict[str, dict], baseline: str, default_kernel: str = "torch") -> dict[str, str]:
    """Which arm each arm must reproduce token-for-token (up to FP16 ties).

    - Gear 2 without Gear 3 is lossless: must equal a greedy arm using the SAME kernel
      (the baseline if it qualifies). Different kernels round differently, so a torch
      arm is never compared with a custom-kernel greedy.
    - Gear 2 + Gear 3 with the fix must equal the Gear-3-only arm with the same
      Gear-3 settings and kernel. Old-gating Unified arms claim nothing (that is the bug).
    """
    g3_keys = ("h_high", "beta_margin", "num_branches", "lookahead_depth")
    kern = {n: c.get("kernel", default_kernel) for n, c in arms.items()}
    greedy = [n for n, c in arms.items() if not full_cfg(c)["enable_gear2"] and not full_cfg(c)["enable_gear3"]]
    greedy.sort(key=lambda n: n != baseline)      # prefer the baseline
    out: dict[str, str] = {}
    for name, c in arms.items():
        f = full_cfg(c)
        if name in greedy or not f["enable_gear2"]:
            continue
        if not f["enable_gear3"]:
            ref = next((g for g in greedy if kern[g] == kern[name]), None)
            if ref is not None:
                out[name] = ref
        elif f["gear3_aware_acceptance"]:
            for r, rc in arms.items():
                g = full_cfg(rc)
                if (not g["enable_gear2"] and g["enable_gear3"] and kern[r] == kern[name]
                        and all(g[k] == f[k] for k in g3_keys)):
                    out[name] = r
                    break
    return out


def select_arms(spec: str, baseline: str) -> dict[str, dict]:
    spec = PRESETS.get(spec, spec)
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
    ap.add_argument("--arms", default=DEFAULT_ARMS, help=f"preset {list(PRESETS)} or comma list from {list(ARM_REGISTRY)}")
    ap.add_argument("--baseline", default="Greedy")
    ap.add_argument("--reps", type=int, default=3, help="timing repetitions per arm per problem")
    ap.add_argument("--seed", type=int, default=0, help="seeds the per-problem arm order")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--probe-every", type=int, default=10)
    ap.add_argument("--near-tie", type=float, default=0.25, help="top-2 logit gap counted as an FP16 tie")
    ap.add_argument("--kernel", choices=["torch", "mvgemv"], default="torch",
                    help="mvgemv: custom Metal multi-vector GEMV for every linear with 1..8 rows")
    ap.add_argument("--kernel-backend", choices=["metal", "reference"], default="metal", help=argparse.SUPPRESS)
    ap.add_argument("--cooldown", action="store_true",
                    help="thermal gate: probe every --cooldown-every problems; pause while > threshold below start")
    ap.add_argument("--cooldown-every", type=int, default=5)
    ap.add_argument("--cooldown-threshold", type=float, default=0.03)
    ap.add_argument("--cooldown-wait", type=float, default=10.0)
    ap.add_argument("--cooldown-max", type=float, default=300.0)
    ap.add_argument("--kernel-min-k", type=int, default=1,
                    help="with --kernel mvgemv, only use it for >= this many rows (2 = keep torch GEMV for k=1)")
    ap.add_argument("--out", required=True, help="JSONL run log (re-running the same command resumes it)")
    return ap.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    arms = select_arms(args.arms, args.baseline)
    for n, c in arms.items():
        if c.get("kernel", args.kernel) == "mvgemv" and args.kernel != "mvgemv":
            raise SystemExit(f"arm {n} wants the custom kernel; run with --kernel mvgemv")
    equivalences = equivalences_of(arms, args.baseline, args.kernel)
    engine_sha = hashlib.sha256(b"".join(f.read_bytes() for f in ENGINE_FILES)).hexdigest()[:16]

    import torch
    import torch.nn.functional as F
    import transformers
    from mote.evalkit.divergence import classify_decisions
    from mote.load import MODEL_ID, MTP_CKPT_PATH, format_mbpp_prompt, load_mote

    engine, tokenizer = load_mote(MODEL_ID, str(ROOT / MTP_CKPT_PATH))
    kernel_check = None
    mv = None
    if args.kernel == "mvgemv":
        from mote import mvgemv
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from profile_forward import check_kernel
        mv = mvgemv.MVGemv(args.kernel_backend, min_k=args.kernel_min_k)
        kernel_check = check_kernel(mv, engine.model, engine.device)
        mvgemv.patch_linears(engine.model, mv)
        engine.linear_fn = mv.linear

    problems = mbpp.load_problems(args.pool, args.limit)
    if args.pool == "test":
        mbpp.assert_disjoint(mbpp.load_problems("tune"), problems)

    config = {
        "harness_version": 2, "pool": args.pool, "limit": args.limit, "task_ids": [int(p["task_id"]) for p in problems],
        "arms": arms, "baseline": args.baseline, "equivalences": equivalences, "reps": args.reps, "seed": args.seed,
        "max_new_tokens": args.max_new_tokens, "probe_every": args.probe_every,
        "near_tie": args.near_tie, "kernel": args.kernel, "kernel_min_k": args.kernel_min_k,
        "cooldown": None if not args.cooldown else {
            "every": args.cooldown_every, "threshold": args.cooldown_threshold,
            "wait_s": args.cooldown_wait, "max_wait_s": args.cooldown_max},
        "model_id": MODEL_ID, "dtype": str(engine.dtype), "device": str(engine.device),
        "mtp_ckpt": MTP_CKPT_PATH, "mtp_ckpt_sha256": sha256_file(ROOT / MTP_CKPT_PATH),
        "engine_sha256": engine_sha,
    }
    env = {
        "chip": (torch.cuda.get_device_name() if torch.device(engine.device).type == "cuda"
                 else sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor()),
        "mem_bytes": sh(["sysctl", "-n", "hw.memsize"]),
        "power": (sh(["pmset", "-g", "batt"]).splitlines() or ["?"])[0],
        "low_power_mode": sh(["pmset", "-g"]).count("lowpowermode 1") > 0,
        "os": platform.platform(), "python": platform.python_version(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "git_commit": sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "kernel_k_invariant": None if kernel_check is None else all(r["k_invariant"] for r in kernel_check),
    }
    log = RunLog(ROOT / args.out, {"config": config, "env": env})
    print(f"Machine: {env['chip']} | {env['power']} | low power mode: {env['low_power_mode']}")

    def use_kernel(cfg):
        if mv is not None:
            mv.enabled = cfg.get("kernel", args.kernel) == "mvgemv"

    def generate(inp, **cfg):
        use_kernel(cfg)
        cfg.pop("kernel", None)
        cfg.setdefault("max_new_tokens", args.max_new_tokens)
        out = engine.generate(inp, trace=True, **cfg)
        out["text"] = tokenizer.decode(out["ids"], skip_special_tokens=True)
        return out

    def make_input(item):
        return format_mbpp_prompt(tokenizer, str(item["prompt"]), list(item["test_list"]), engine.device)

    def check_pass(item, text):
        code = mbpp.extract_python_code(text)
        return mbpp.run_unit_tests(code, list(item["test_imports"]), list(item["test_list"]))

    def diagnose(inp, ref_rec, arm_rec, pos, cfg):
        """Why does this arm differ from the arm it must equal? First compare gate/branch
        decisions via the traces; if they all agree, re-score the reference prefix at the
        divergence (a full-prefix pass, yet another kernel path) to measure the top-2 race."""
        use_kernel(cfg)
        cls = classify_decisions(ref_rec.get("trace"), arm_rec.get("trace"), pos, full_cfg(cfg))
        if cls["kind"] != "argmax":
            return {"pos": pos, **cls}
        ref_ids, arm_ids = ref_rec["ids"], arm_rec["ids"]
        with torch.inference_mode():
            prefix = torch.tensor([ref_ids[:pos]], device=inp.device, dtype=torch.long)
            full = torch.cat([inp, prefix], dim=1) if pos > 0 else inp
            h = engine.model.model(input_ids=full, use_cache=False).last_hidden_state[0, -1, :]
            logits = F.linear(h, engine.lm_head_weight).float()
            vals, idx = torch.topk(logits, 2)
        base_tok = ref_ids[pos] if pos < len(ref_ids) else None
        arm_tok = arm_ids[pos] if pos < len(arm_ids) else None
        gap = float(vals[0] - vals[1])
        pair = {base_tok, arm_tok} == {int(idx[0]), int(idx[1])}
        return {
            "pos": pos, "kind": "argmax_tie" if pair and gap < args.near_tie else "argmax_mismatch",
            "base_tok": base_tok, "arm_tok": arm_tok,
            "top1_tok": int(idx[0]), "top2_tok": int(idx[1]), "top2_gap": gap,
        }

    probe_inp = format_mbpp_prompt(tokenizer, *PROBE_TASK, engine.device)

    def probe():
        use_kernel({})
        engine.sync()
        r = engine.generate(probe_inp, max_new_tokens=96, enable_gear2=False, enable_gear3=False)
        return {"tokens": r["tokens"], "elapsed": r["elapsed"], "tok_s": r["tokens"] / r["elapsed"]}

    def after(completed):
        if str(engine.device) == "mps" and completed % 10 == 0:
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
                dict(enable_gear2=False, enable_gear3=True, h_high=0.0, beta_margin=1.0),
                dict(enable_gear2=True, enable_gear3=True, h_low=10.0, gear3_aware_acceptance=True)):
        engine.generate(probe_inp, max_new_tokens=8, **cfg)

    protocol.run_eval(
        problems, arms=arms, generate_fn=generate, make_input=make_input, check_pass=check_pass,
        runlog=log, reps=args.reps, seed=args.seed, baseline=args.baseline, equivalences=equivalences,
        diagnose_fn=diagnose, probe_fn=probe, probe_every=args.probe_every,
        on_problem=show, after_problem=after,
        before_problem=None if not args.cooldown else protocol.ThermalGate(
            probe, threshold=args.cooldown_threshold, every=args.cooldown_every,
            wait_s=args.cooldown_wait, max_wait_s=args.cooldown_max),
    )
    print(f"\nDone. Summarize with:\n  uv run python scripts/report.py {args.out}")


if __name__ == "__main__":
    main()
