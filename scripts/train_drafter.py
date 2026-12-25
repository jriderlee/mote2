#!/usr/bin/env python3
"""Train the Gear 2 drafter (TokenConditionedMTP) on the base model's own greedy answers.

  uv run python scripts/train_drafter.py --out drafter.pt        # needs an NVIDIA GPU with 16 GB, such as a T4

Phase 1 writes the data. Qwen2.5-1.5B-Instruct answers 1,280 Python instructions greedily, so the drafter
learns the text the base model really produces ("on-policy"). The answers are cached in --cache.

Phase 2 trains the drafter with the base model frozen. From the hidden state at position t and the true token
t+1 it predicts token t+2, then feeds its own state forward to predict t+3 and t+4. The three losses are
weighted 1, 0.8 and 0.64.

This is the Colab script behind checkpoints/mtp_v2_onpolicy_qwen1_5b.pt with its constants turned into flags.
The original run set no seed, so a new run gives a similar drafter and not the same bytes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mote.core import TokenConditionedMTP  # noqa: E402

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DATASET_ID = "iamtarun/python_code_instructions_18k_alpaca"
CODE_ONLY = "Return ONLY the Python code inside a ```python ... ``` block, with no extra explanation."


def parse_args(argv=None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="checkpoint to write")
    ap.add_argument("--cache", default="onpolicy_qwen1_5b_code.pt", help="phase 1 answers, reused if the file exists")
    ap.add_argument("--num-prompts", type=int, default=1280)
    ap.add_argument("--gen-batch-size", type=int, default=16)
    ap.add_argument("--max-prompt-tokens", type=int, default=128)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--max-seq-len", type=int, default=384)
    ap.add_argument("--unroll-steps", type=int, default=3, help="drafts chained per position during training")
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def build_prompts(tokenizer, examples) -> list[str]:
    prompts = []
    for ex in examples:
        p = ex["instruction"].strip()
        if ex.get("input"):
            p = f"{p}\n\nInput:\n{ex['input'].strip()}"
        prompts.append(tokenizer.apply_chat_template([{"role": "user", "content": f"{p}\n\n{CODE_ONLY}"}],
                                                     tokenize=False, add_generation_prompt=True))
    return prompts


def generate_answers(backbone, tokenizer, prompts: list[str], args, device: str) -> list[dict]:
    """Greedy answers as {input_ids, labels}; labels are -100 on the prompt."""
    tokenizer.padding_side = "left"
    encoded: list[dict] = []
    t0, bs = time.perf_counter(), args.gen_batch_size
    with torch.inference_mode():
        for i in range(0, len(prompts), bs):
            inputs = tokenizer(prompts[i:i + bs], return_tensors="pt", padding=True, truncation=True,
                               max_length=args.max_prompt_tokens).to(device)
            in_len = inputs.input_ids.shape[1]
            out_ids = backbone.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False, temperature=None,
                                        top_p=None, top_k=None, pad_token_id=tokenizer.pad_token_id,
                                        eos_token_id=tokenizer.eos_token_id)
            for b in range(out_ids.shape[0]):
                prompt = inputs.input_ids[b][inputs.attention_mask[b] == 1].tolist()
                answer = out_ids[b, in_len:].tolist()
                if tokenizer.eos_token_id in answer:
                    answer = answer[: answer.index(tokenizer.eos_token_id) + 1]
                if len(answer) < args.unroll_steps + 3:
                    continue
                ids = (prompt + answer)[: args.max_seq_len]
                p_len = min(len(prompt), len(ids))
                labels = [-100] * p_len + ids[p_len:]
                if any(x != -100 for x in labels):
                    encoded.append({"input_ids": ids, "labels": labels})
            if (i // bs + 1) % 10 == 0 or i + bs >= len(prompts):
                print(f"  {min(i + bs, len(prompts)):4d}/{len(prompts)} prompts | kept {len(encoded)} | "
                      f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return encoded


def make_collate(pad_id: int):
    def collate(batch):
        n = max(len(x["input_ids"]) for x in batch)
        pad = [n - len(x["input_ids"]) for x in batch]
        return (torch.tensor([x["input_ids"] + [pad_id] * k for x, k in zip(batch, pad)], dtype=torch.long),
                torch.tensor([[1] * len(x["input_ids"]) + [0] * k for x, k in zip(batch, pad)], dtype=torch.long),
                torch.tensor([x["labels"] + [-100] * k for x, k in zip(batch, pad)], dtype=torch.long))
    return collate


def train(backbone, encoded: list[dict], pad_id: int, args, device: str) -> TokenConditionedMTP:
    steps, cuda = args.unroll_steps, device == "cuda"
    embed, lm_head = backbone.model.embed_tokens, backbone.lm_head.weight
    loader = DataLoader(encoded, batch_size=args.batch_size, shuffle=True, collate_fn=make_collate(pad_id))
    mtp = TokenConditionedMTP(backbone.config.hidden_size).to(device)
    print(f"Training {sum(p.numel() for p in mtp.parameters()):,} parameters on {len(encoded)} answers")

    opt = torch.optim.AdamW(mtp.parameters(), lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max((len(loader) // args.grad_accum) * args.epochs, 1))
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    weights = [0.8 ** k for k in range(steps)]
    t0 = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        mtp.train()
        opt.zero_grad()
        running, correct, total = 0.0, [0] * steps, [0] * steps
        for i, (ids, mask, labels) in enumerate(loader, start=1):
            ids, mask, labels = ids.to(device), mask.to(device), labels.to(device)
            with torch.no_grad():
                hidden = backbone.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state.detach()
                emb = embed(ids).detach()
            n = hidden.shape[1] - steps - 1
            if n <= 0:
                continue
            h, loss, loss_sum = hidden[:, :n, :], None, 0.0
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=cuda):
                for k in range(steps):
                    target = labels[:, k + 2: k + 2 + n]
                    h = mtp.step(h, emb[:, k + 1: k + 1 + n, :])
                    valid = target != -100
                    if not valid.any():
                        continue
                    logits = F.linear(h[valid], lm_head)
                    loss_k = F.cross_entropy(logits.float(), target[valid])
                    loss = weights[k] * loss_k if loss is None else loss + weights[k] * loss_k
                    loss_sum += float(loss_k.item())
                    with torch.no_grad():
                        correct[k] += int((logits.argmax(dim=-1) == target[valid]).sum().item())
                        total[k] += int(valid.sum().item())
            if loss is not None:
                scaler.scale(loss / args.grad_accum).backward()
                running += loss_sum / steps
            if i % args.grad_accum == 0 or i == len(loader):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(mtp.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad()
                sched.step()
            if i % 160 == 0 or i == len(loader):
                acc = " ".join(f"d{k + 1} {correct[k] / max(total[k], 1):.1%}" for k in range(steps))
                print(f"epoch {epoch}/{args.epochs} batch {i}/{len(loader)} | loss {running / i:.3f} | {acc} | "
                      f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)
    return mtp


def main(argv=None) -> None:
    args = parse_args(argv)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    backbone = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device).eval()
    backbone.requires_grad_(False)

    cache = Path(args.cache)
    if cache.exists():
        print(f"Reusing answers from {cache}")
        encoded = torch.load(cache, weights_only=True)
    else:
        from datasets import load_dataset

        print(f"Generating answers to {args.num_prompts} prompts with {MODEL_ID}")
        examples = load_dataset(DATASET_ID, split=f"train[:{args.num_prompts}]")
        encoded = generate_answers(backbone, tokenizer, build_prompts(tokenizer, examples), args, device)
        torch.save(encoded, cache)

    mtp = train(backbone, encoded, tokenizer.pad_token_id, args, device)
    torch.save({"arch": "TokenConditionedMTP", "model_id": MODEL_ID, "hidden_size": backbone.config.hidden_size,
                "state_dict": {k: v.half().cpu() for k, v in mtp.state_dict().items()}}, args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
