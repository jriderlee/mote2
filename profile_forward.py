#!/usr/bin/env python3
"""Stage 2a: profile one decode forward pass of Qwen2.5-1.5B at k = 1, 2, 4, 8 new tokens.

  uv run python profile_forward.py --out runs/s2a_profile.json
  uv run python profile_forward.py --kernel mvgemv --out runs/s2c_profile.json

Runs the whole profile --repeat times (default 2) and reports whether the k-pass medians
agree within 3% between repeats (the goalpost: the measurement itself must be stable).
Plug in, Low Power Mode off, nothing else running.
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def check_kernel(mv, model, device):
    """Abort before measuring anything if the kernel is wrong on any of the model's shapes."""
    import torch.nn as nn
    from lw_llm_lab.mote import mvgemv
    shapes, bias_shapes = set(), set()
    for m in model.modules():
        if isinstance(m, nn.Linear):
            shapes.add(tuple(m.weight.shape))
            if m.bias is not None:
                bias_shapes.add(tuple(m.weight.shape))
    rep = mvgemv.self_test(mv, sorted(shapes), device)
    rep += mvgemv.self_test(mv, sorted(bias_shapes), device, bias_shapes=bias_shapes)
    print("\nKernel self-test (vs fp32 reference, k=1..8):")
    for r in rep:
        print(f"  {str(r['shape']):<16} bias={r['bias']!s:<5} max rel err {r['max_rel_err']:.2e} "
              f"{'OK' if r['ok'] else 'WRONG'} | bit-identical across k: {r['k_invariant']}")
    if not all(r["ok"] for r in rep):
        raise SystemExit("kernel self-test FAILED; not measuring a wrong kernel")
    print(f"[PASS] kernel correct on all shapes; k-invariant on {sum(r['k_invariant'] for r in rep)}/{len(rep)}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--prefix-len", type=int, default=128)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--peak-gbs", type=float, default=153.0, help="chip peak memory bandwidth (M5 = 153)")
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--kernel", choices=["torch", "mvgemv"], default="torch",
                    help="mvgemv: route every k<=8 linear (incl. lm_head) through the custom Metal kernel")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM

    from lw_llm_lab.profiling import format_profile, run_profile

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"Loading {args.model} on {device} (fp16)...")
    model = AutoModelForCausalLM.from_pretrained(args.model).to(device=device, dtype=torch.float16).eval()
    ks = tuple(int(x) for x in args.ks.split(","))
    import torch.nn.functional as F
    linear = F.linear
    kernel_check = None
    if args.kernel == "mvgemv":
        from lw_llm_lab.mote import mvgemv
        mv = mvgemv.MVGemv("metal")
        kernel_check = check_kernel(mv, model, device)
        mvgemv.patch_linears(model, mv)
        linear = mv.linear

    runs = []
    for r in range(args.repeat):
        print(f"\n=== repeat {r + 1}/{args.repeat} ===")
        runs.append(run_profile(model, device, ks=ks, prefix_len=args.prefix_len, iters=args.iters,
                                peak_gbs=args.peak_gbs, log=print, linear=linear))
        print(format_profile(runs[-1]))

    worst = 0.0
    if len(runs) > 1:
        for k in ks:
            vals = [x["passes"][str(k)]["total_ms_median"] for x in runs]
            worst = max(worst, (max(vals) - min(vals)) / min(vals))
    verdict = "PASS" if worst <= 0.03 else "FAIL"
    print(f"\n[{verdict}] stability: worst spread of k-pass medians across repeats = {worst:.1%} (tol 3%)")

    env = {"chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
           "power": (sh(["pmset", "-g", "batt"]).splitlines() or ["?"])[0],
           "low_power_mode": "lowpowermode 1" in sh(["pmset", "-g"]),
           "torch": torch.__version__, "transformers": transformers.__version__,
           "git_commit": sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    out = Path(ROOT / args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"env": env, "args": vars(args), "stability_spread": worst, "kernel_check": kernel_check,
                               "runs": runs}, indent=1, default=str))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
