#!/usr/bin/env python3
"""Stage 2b kernel shoot-out. MLX is not a project dependency, so run it with:

  uv run --with mlx python scripts/kernel_bench.py --out runs/s2b_kernels.json

Plug in, Low Power Mode off, nothing else running. Takes ~5-10 minutes.
"""
import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sh(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import torch
    from mote import kernelbench as kb

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    ks = tuple(int(k) for k in args.ks.split(","))
    backends = kb.available_backends(device)
    print("Backends:", [b.name for b in backends])
    rows = kb.bench(backends, ks=ks, iters=args.iters)
    print()
    print(kb.format_bench(rows, ks))
    status, detail = kb.goalpost(rows)
    print(f"\n[{status}] G2b-1 kernel: {detail}")
    wrong = [(r["backend"], r["shape"], r["k"], r["status"]) for r in rows if r["status"] != "ok"]
    if wrong:
        print("Not timed (wrong or errored):", wrong)

    env = {"chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
           "power": (sh(["pmset", "-g", "batt"]).splitlines() or ["?"])[0], "torch": torch.__version__,
           "git_commit": sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
    try:
        import mlx.core as mx
        env["mlx"] = getattr(mx, "__version__", "?")
    except Exception:
        pass
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"env": env, "rows": rows, "goalpost": [status, detail]}, indent=1, default=str))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
