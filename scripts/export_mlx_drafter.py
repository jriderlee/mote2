#!/usr/bin/env python3
"""Export the trained Gear-2 drafter + the 12,288-token Python shortlist for the MLX engine.

  uv run --group mlx python scripts/export_mlx_drafter.py

Writes mote-mlx/src/mote_mlx/mote_drafter_mlx.safetensors (bundled with the `mote` package) with:
  drafter weights (FP16, same names as the PyTorch state_dict: norm_h.weight, fuse.weight, ...)
  shortlist_ids   int32 [12288]   (built exactly as mote.core.build_freq_shortlist does)
and metadata (hidden_size, model ids, source checkpoint sha256).

Then checks parity on a real hidden state from the 4-bit MLX base model:
  1. one mtp.step(): PyTorch (FP32) vs MLX (FP32) max abs diff < 1e-3, and FP16 vs FP16 reported
  2. a 4-step draft chain: same tokens from PyTorch and MLX given identical inputs
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lw_llm_lab.mote.core import TokenConditionedMTP, build_freq_shortlist  # noqa: E402

HF_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MLX_MODEL_ID = "mlx-community/Qwen2.5-1.5B-Instruct-4bit"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "mtp_v2_onpolicy_qwen1_5b.pt"))
    ap.add_argument("--out", default=str(ROOT / "mote-mlx/src/mote_mlx/mote_drafter_mlx.safetensors"))
    ap.add_argument("--mlx-model", default=MLX_MODEL_ID)
    ap.add_argument("--shortlist-tokens", type=int, default=12_288)
    args = ap.parse_args()

    from safetensors.torch import save_file
    from transformers import AutoTokenizer

    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    hidden = int(ckpt["hidden_size"])
    sd = {k: v.to(torch.float16).contiguous() for k, v in ckpt["state_dict"].items()}

    tok = AutoTokenizer.from_pretrained(HF_MODEL_ID)
    # build_freq_shortlist only uses lm_head_w for its row count and an index_select: a 1-column stand-in is enough.
    stand_in = torch.zeros((151_936, 1), dtype=torch.float16)
    shortlist_ids, _ = build_freq_shortlist(tok, stand_in, max_tokens=args.shortlist_tokens)
    ids32 = shortlist_ids.to(torch.int32).contiguous()
    tensors = {**sd, "shortlist_ids": ids32}
    meta = {
        "arch": "TokenConditionedMTP", "hidden_size": str(hidden), "base_model_hf": HF_MODEL_ID,
        "base_model_mlx": args.mlx_model, "shortlist_tokens": str(len(ids32)),
        "source_ckpt": Path(args.ckpt).name,
        "source_ckpt_sha256": hashlib.sha256(Path(args.ckpt).read_bytes()).hexdigest()[:16],
    }
    save_file(tensors, args.out, metadata=meta)
    size_mb = Path(args.out).stat().st_size / 1e6
    print(f"Wrote {args.out} ({size_mb:.1f} MB): {len(sd)} drafter tensors + shortlist_ids[{len(ids32)}]")

    parity(args.out, ckpt, hidden, tok, args.mlx_model)


def parity(path: str, ckpt: dict, hidden: int, hf_tok, mlx_model: str) -> None:
    import mlx.core as mx
    from mlx_lm import load

    from lw_llm_lab.mote.mote_mlx import MLXDrafter, load_drafter

    model, mtok = load(mlx_model)
    # Same tokenizer on both sides (the shortlist was built with the HF one)
    assert mtok.vocab_size == hf_tok.vocab_size if hasattr(mtok, "vocab_size") else True
    probe = "def fib(n):\n    if n < 2:\n        return n\n"
    assert list(mtok.encode(probe)) == list(hf_tok(probe).input_ids), "tokenizers disagree"

    weights, ids, _ = load_drafter(path)
    embed = model.model.embed_tokens
    ids_in = mx.array([hf_tok(probe).input_ids])
    h_seq = model.model(ids_in)[0]                       # post-norm hidden states, like HF last_hidden_state
    h_last = h_seq[-1]
    t0 = int(ids_in[0, -1].item())
    tok_emb = embed(mx.array([t0]))[0]

    pt = TokenConditionedMTP(hidden)
    pt.load_state_dict({k: v.float() for k, v in ckpt["state_dict"].items()})
    pt.eval()

    res = {}
    for name, mdt, tdt in (("fp32", mx.float32, torch.float32), ("fp16", mx.float16, torch.float16)):
        d = MLXDrafter(weights, embed, ids, dtype=mdt)
        out_mx = np.array(d.step(h_last.astype(mdt), tok_emb.astype(mdt)).astype(mx.float32))
        h_t = torch.from_numpy(np.array(h_last.astype(mx.float32))).to(tdt)
        e_t = torch.from_numpy(np.array(tok_emb.astype(mx.float32))).to(tdt)
        ptm = pt.to(tdt)
        with torch.no_grad():
            out_pt = ptm.step(h_t, e_t).float().numpy()
        diff = float(np.abs(out_mx - out_pt).max())
        res[name] = diff
        print(f"mtp.step parity {name}: max|MLX - PyTorch| = {diff:.2e}  (|h| max {np.abs(out_pt).max():.1f})")
    assert res["fp32"] < 1e-3, f"FP32 parity failed: {res['fp32']}"

    # Draft-chain parity: same h_last / t0 / embeddings / shortlist rows on both sides
    d16 = MLXDrafter(weights, embed, ids, dtype=mx.float16, quantized_head=False)
    drafts_mx = d16.draft(h_last, mx.array(t0), 4).tolist()
    sw = torch.from_numpy(np.array(d16.shortlist_weight.astype(mx.float32))).half()
    sid = torch.from_numpy(np.array(ids)).long()
    full_emb = torch.from_numpy(np.array(mx.dequantize(embed.weight, embed.scales, embed.biases,
                                                        embed.group_size, embed.bits).astype(mx.float32))).half()
    emb_mod = torch.nn.Embedding.from_pretrained(full_emb)
    pt16 = pt.to(torch.float16)
    with torch.no_grad():
        drafts_pt = pt16.draft(torch.from_numpy(np.array(h_last.astype(mx.float32))).half(), t0, emb_mod, sid, sw, 4)
    print(f"draft chain: MLX {drafts_mx} | PyTorch {drafts_pt} | {'MATCH' if drafts_mx == drafts_pt else 'MISMATCH'}")
    print("decoded:", repr(hf_tok.decode(drafts_mx)))


if __name__ == "__main__":
    main()
