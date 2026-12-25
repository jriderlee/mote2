#!/usr/bin/env python3
"""MBPP harness for Mote on 4-bit MLX (same protocol and run-log format as run_harness.py,
so report.py summarizes it). Choose settings on the tune pool; run the test pool once.

  uv run --group mlx python scripts/run_harness_mlx.py --limit 40 --reps 2 --out runs/s3_mlx_tune40.jsonl
  uv run python scripts/report.py runs/s3_mlx_tune40.jsonl

Arms
  Greedy         this engine's Gear-1-only loop (one host sync per token)
  Greedy_MLXLM   mlx-lm's own generate_step (async-eval pipelined greedy), the real-world baseline
  Mote_G2_D4     Gear 1 + Gear 2 chain D4 (k=5), h_low=0.8; must equal Greedy token-for-token
  Mote_G2_D4_TimedDraft  same, with an extra sync per burst so draft ms can be measured
  Draft05B_D2/D4 mlx-lm's own speculative decoding with Qwen2.5-0.5B-Instruct-4bit drafting 2 or 4
                 tokens: the off-the-shelf alternative to a trained drafter (downloads ~0.3 GB)
"""
from __future__ import annotations

import argparse
import hashlib
import inspect
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mote.evalkit import mbpp, protocol  # noqa: E402
from mote.evalkit.runlog import RunLog  # noqa: E402

ARM_REGISTRY: dict[str, dict] = {
    "Greedy":       dict(engine="mote", enable_gear2=False),
    "Greedy_MLXLM": dict(engine="mlx_lm"),
    "Mote_G2_D4":   dict(engine="mote", enable_gear2=True, num_drafts=4, h_low=0.8),
    # same as Mote_G2_D4 plus one extra sync per burst to time the draft chain (draft ms); not the speed arm
    "Mote_G2_D4_TimedDraft": dict(engine="mote", enable_gear2=True, num_drafts=4, h_low=0.8, time_drafts=True),
    "Draft05B_D2":  dict(engine="mlx_lm_draft", num_draft_tokens=2),        # 2 = mlx-lm's default
    "Draft05B_D4":  dict(engine="mlx_lm_draft", num_draft_tokens=4),
}
EQUIVALENCES = {n: "Greedy" for n in ARM_REGISTRY if n != "Greedy"}
DRAFT_MODEL_ID = "mlx-community/Qwen2.5-0.5B-Instruct-4bit"
PROBE_TASK = ("Write a function fib(n) that returns the n-th Fibonacci number.", ["assert fib(10) == 55"])


def sh(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def generate_mlx_lm_draft(model, draft_model, prompt_ids: list[int], max_new_tokens: int, eos_id: int,
                          num_draft_tokens: int) -> dict:
    """mlx-lm's speculative_generate_step with a small draft model, greedy."""
    import mlx.core as mx
    from mlx_lm.generate import speculative_generate_step

    mx.synchronize()
    t = time.perf_counter()
    ids, accepted = [], 0
    for tok, _, from_draft in speculative_generate_step(mx.array(prompt_ids), model, draft_model,
                                                        num_draft_tokens=num_draft_tokens, max_tokens=max_new_tokens):
        ids.append(int(tok))
        accepted += bool(from_draft)
        if ids[-1] == eos_id:
            break
    mx.synchronize()
    return {"ids": ids, "tokens": len(ids), "elapsed": time.perf_counter() - t, "accepted": accepted}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", choices=["tune", "test"], default="tune", help="test = the held-out problems, run once")
    ap.add_argument("--limit", type=int, default=None, help="first N problems (default: 40 of tune, all of test)")
    ap.add_argument("--arms", default="Greedy,Greedy_MLXLM,Mote_G2_D4,Mote_G2_D4_TimedDraft")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--probe-every", type=int, default=10)
    ap.add_argument("--near-tie", type=float, default=0.25)
    ap.add_argument("--model", default=None)
    ap.add_argument("--drafter", default=None, help="default: the drafter bundled with mote-mlx")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    import mlx.core as mx
    from mote import mlx_backend as mote_mlx

    if args.limit is None and args.pool == "tune":
        args.limit = 40
    names = [s.strip() for s in args.arms.split(",") if s.strip()]
    arms = {n: dict(ARM_REGISTRY[n]) for n in names}
    equivalences = {a: r for a, r in EQUIVALENCES.items() if a in arms and r in arms}
    model_id = args.model or mote_mlx.MLX_MODEL_ID
    args.drafter = args.drafter or mote_mlx.DRAFTER_PATH
    engine, tokenizer = mote_mlx.load_mote_mlx(model_id, args.drafter)
    eos = engine.eos_id

    draft_model = None
    if any(a["engine"] == "mlx_lm_draft" for a in arms.values()):
        from mlx_lm import load

        draft_model = load(DRAFT_MODEL_ID)[0]

    problems = mbpp.load_problems(args.pool, args.limit)
    if args.pool == "test":
        mbpp.assert_disjoint(mbpp.load_problems("tune"), problems)
    engine_sha = hashlib.sha256(Path(inspect.getfile(mote_mlx.MoteMLXEngine)).read_bytes()).hexdigest()[:16]
    config = {
        "harness_version": 2, "backend": "mlx", "pool": args.pool, "limit": args.limit,
        "task_ids": [int(p["task_id"]) for p in problems], "arms": arms, "baseline": "Greedy",
        "equivalences": equivalences, "reps": args.reps, "seed": args.seed,
        "max_new_tokens": args.max_new_tokens, "probe_every": args.probe_every, "near_tie": args.near_tie,
        "model_id": model_id, "drafter": Path(args.drafter).name,
        "drafter_sha256": hashlib.sha256(Path(args.drafter).read_bytes()).hexdigest()[:16],
        "engine_sha256": engine_sha, "draft_model_id": DRAFT_MODEL_ID if draft_model is not None else None,
    }
    import importlib.metadata as im
    env = {
        "chip": sh(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.processor(),
        "mem_bytes": sh(["sysctl", "-n", "hw.memsize"]),
        "power": (sh(["pmset", "-g", "batt"]).splitlines() or ["?"])[0],
        "low_power_mode": sh(["pmset", "-g"]).count("lowpowermode 1") > 0,
        "os": platform.platform(), "python": platform.python_version(),
        "mlx": mx.__version__, "mlx_lm": im.version("mlx-lm"),
        "git_commit": sh(["git", "-C", str(ROOT), "rev-parse", "HEAD"]),
        "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
    }
    log = RunLog(ROOT / args.out, {"config": config, "env": env})
    print(f"Machine: {env['chip']} | {env['power']} | low power mode: {env['low_power_mode']}")

    def generate(inp, engine: str, **cfg):
        if engine == "mlx_lm":
            out = mote_mlx.generate_mlx_lm_greedy(engine_obj.model, inp, args.max_new_tokens, eos)
        elif engine == "mlx_lm_draft":
            out = generate_mlx_lm_draft(engine_obj.model, draft_model, inp, args.max_new_tokens, eos, **cfg)
        else:
            out = engine_obj.generate(inp, max_new_tokens=args.max_new_tokens, **cfg)
            out.pop("verify_k_hist", None)
        out["text"] = tokenizer.decode(out["ids"], skip_special_tokens=True)
        return out

    engine_obj = engine

    def make_input(item):
        test_list = list(item["test_list"])
        user_msg = (
            f"{item['prompt']}\n"
            f"Your code should pass this test:\n{test_list[0] if test_list else ''}\n\n"
            "Return ONLY the Python code inside a ```python ... ``` block, with no extra explanation."
        )
        ids = tokenizer.apply_chat_template([{"role": "user", "content": user_msg}], add_generation_prompt=True)
        return list(ids) if not isinstance(ids, str) else tokenizer.encode(ids)

    def check_pass(item, text):
        return mbpp.run_unit_tests(mbpp.extract_python_code(text), list(item["test_imports"]), list(item["test_list"]))

    def diagnose(inp, ref_rec, arm_rec, pos, cfg):
        """Re-score the reference prefix at the divergence with one full (cache-free) pass, k = whole sequence."""
        ref_ids, arm_ids = ref_rec["ids"], arm_rec["ids"]
        h = engine.model.model(mx.array([inp + ref_ids[:pos]]))[0, -1]
        logits = engine._logits(h[None])[0].astype(mx.float32)
        idx = mx.argsort(-logits)[:2]
        vals = logits[idx]
        mx.eval(idx, vals)
        i0, i1 = int(idx[0].item()), int(idx[1].item())
        base_tok = ref_ids[pos] if pos < len(ref_ids) else None
        arm_tok = arm_ids[pos] if pos < len(arm_ids) else None
        gap = float(vals[0].item() - vals[1].item())
        pair = {base_tok, arm_tok} == {i0, i1}
        return {"pos": pos, "kind": "argmax_tie" if pair and gap < args.near_tie else "argmax_mismatch",
                "base_tok": base_tok, "arm_tok": arm_tok, "top1_tok": i0, "top2_tok": i1, "top2_gap": gap}

    probe_inp = make_input({"prompt": PROBE_TASK[0], "test_list": PROBE_TASK[1]})

    def probe():
        r = engine.generate(probe_inp, max_new_tokens=96, enable_gear2=False)
        return {"tokens": r["tokens"], "elapsed": r["elapsed"], "tok_s": r["tokens"] / r["elapsed"]}

    def show(idx, rec):
        parts = []
        for n in arms:
            a = rec["arms"][n]
            flag = "" if a.get("diverges_at") is None else f" div@{a['diverges_at']}"
            parts.append(f"{n}={'PASS' if a['pass'] else 'FAIL'}({a['tokens'] / a['elapsed']:.0f}t/s{flag})")
        print(f"[{idx + 1:03d}/{len(problems)}] task={rec['task_id']:<4} " + " | ".join(parts), flush=True)

    print("Warming up...")
    for _ in range(2):
        engine.generate(probe_inp, max_new_tokens=32, enable_gear2=False)
        engine.generate(probe_inp, max_new_tokens=32, enable_gear2=True, h_low=10.0)
        engine.generate(probe_inp, max_new_tokens=32, enable_gear2=True, h_low=10.0, num_drafts=1)
        mote_mlx.generate_mlx_lm_greedy(engine.model, probe_inp, 32, eos)
        if draft_model is not None:
            generate_mlx_lm_draft(engine.model, draft_model, probe_inp, 32, eos, 2)
    mx.reset_peak_memory()

    protocol.run_eval(
        problems, arms=arms, generate_fn=generate, make_input=make_input, check_pass=check_pass,
        runlog=log, reps=args.reps, seed=args.seed, baseline="Greedy", equivalences=equivalences,
        diagnose_fn=diagnose, probe_fn=probe, probe_every=args.probe_every, on_problem=show,
    )
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # bytes on macOS
    log.append({"type": "memory", "mlx_peak_bytes": int(mx.get_peak_memory()), "max_rss_bytes": int(rss),
                "t_wall": time.time()})
    print(f"Peak MLX memory {mx.get_peak_memory() / 1e9:.2f} GB | max RSS {rss / 1e9:.2f} GB")
    print(f"\nDone. Summarize with:\n  uv run python scripts/report.py {args.out}")


if __name__ == "__main__":
    main()
