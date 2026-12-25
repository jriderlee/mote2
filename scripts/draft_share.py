#!/usr/bin/env python3
"""Which kinds of token come from accepted drafts? (the table in docs/benchmarks.md)

  uv run python scripts/draft_share.py runs/s2c_tune170.jsonl

Only the tokenizer is downloaded. A token counts as drafted if the trace has no gate decision for it.
"""
from __future__ import annotations

import argparse
import json
import keyword
from collections import Counter
from pathlib import Path


def kind(s: str) -> str:
    w = s.strip()
    if not w:
        return "line breaks and indentation"
    if keyword.iskeyword(w):
        return "Python keywords"
    if not any(c.isalnum() for c in w):
        return "punctuation and operators"
    return "digits" if w.isdigit() else "names and other words"


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runlog")
    ap.add_argument("--arm", default="MoteV2_G2_D4")
    ap.add_argument("--tokenizer", default="Qwen/Qwen2.5-1.5B-Instruct")
    args = ap.parse_args(argv)

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    total, drafted = Counter(), Counter()
    for line in Path(args.runlog).read_text().splitlines():
        rec = json.loads(line)
        if "task_id" not in rec:
            continue
        arm = rec["arms"][args.arm]
        decided = {t[0] for t in arm["trace"]}
        for i, tid in enumerate(arm["ids"]):
            k = kind(tok.decode([tid]))
            total[k] += 1
            drafted[k] += i not in decided
    for k in sorted(total, key=lambda k: -drafted[k] / total[k]):
        print(f"{k:<28} {total[k]:>6,} {drafted[k] / total[k]:>5.0%}")
    print(f"{'all':<28} {sum(total.values()):>6,} {sum(drafted.values()) / sum(total.values()):>5.0%}")


if __name__ == "__main__":
    main()
