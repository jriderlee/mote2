#!/usr/bin/env python3
"""Summarize a harness run log. Exit code 1 if any goalpost FAILs.

  uv run python report.py runs/s0_repro50.jsonl --reference results_1_5b_mote_v2_mbpp.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from lw_llm_lab.evalkit.report import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
