"""A deterministic fake engine so the harness can be tested without a model.

Input objects are small ints ("prompt ids"). Each arm's output is a token list
derived from the input; arm configs can inject divergence and non-determinism.
"""
from __future__ import annotations

import itertools


class FakeEngine:
    def __init__(self, base_secs_per_tok: float = 0.03):
        self.calls: list[tuple[int, dict]] = []
        self.base = base_secs_per_tok
        self._counter = itertools.count()

    def generate(self, inp: int, **cfg) -> dict:
        self.calls.append((inp, dict(cfg)))
        n = cfg.get("max_new_tokens", 10)
        ids = [inp * 100 + i for i in range(n)]
        if inp in cfg.get("diverge_on", ()):          # flip one token
            ids[3] = -1
        if inp in cfg.get("nondeterministic_on", ()):   # changes every call
            ids[0] = -next(self._counter) - 10
        speed = cfg.get("speed", 1.0)
        elapsed = n * self.base / speed
        text = "PASS" if inp in cfg.get("passes", ()) else "FAIL"
        return {
            "ids": ids, "text": text, "tokens": len(ids), "elapsed": elapsed,
            "gear2": cfg.get("gear2", 0), "gear3": 0, "drafted": 4 * cfg.get("gear2", 0),
            "accepted": cfg.get("accepted", 0), "draft_sec": 0.004 * cfg.get("gear2", 0),
            "overturns": 0,
        }


def check_pass(item: dict, text: str) -> bool:
    return text == "PASS"
