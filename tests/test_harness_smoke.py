"""End-to-end: run_harness.main() + report on the tiny model (real wiring, fake model/tokenizer/data)."""
import importlib.util
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from tiny_model import OracleDrafter, make_model  # noqa: E402

import lw_llm_lab.mote.load as load_mod  # noqa: E402
from lw_llm_lab.evalkit.report import summarize  # noqa: E402
from lw_llm_lab.mote.engine import MoteEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FakeTokenizer:
    eos_token_id = -1

    def decode(self, ids, skip_special_tokens=True):
        return "```python\ndef f():\n    return 1\n```" if ids and ids[0] % 2 == 0 else "nope"


def test_harness_end_to_end_on_tiny_model(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_harness_smoke", ROOT / "run_harness.py")
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)

    model = make_model(0)
    engine = MoteEngine(model, eos_id=-1, drafter=OracleDrafter(model))
    monkeypatch.setattr(load_mod, "load_mote", lambda *a, **k: (engine, FakeTokenizer()))
    monkeypatch.setattr(load_mod, "format_mbpp_prompt",
                        lambda tok, prompt, tests, device: torch.tensor([[len(prompt) % 200 + 1, 7, 9]]))
    problems = [{"task_id": 900 + i, "prompt": "x" * (i * 13 + 3), "test_list": ["assert f() == 1"],
                 "test_imports": [], "split": "train"} for i in range(4)]
    monkeypatch.setattr(rh.mbpp, "load_problems", lambda pool, limit=None: problems[:limit] if limit else problems)
    # thresholds suited to the tiny model so every gear fires
    for name in ("MoteV2_G3_Only", "MoteV2_Unified_D4", "MoteV2_Unified_D4_Fixed", "MoteV2_Unified_D3_Fixed"):
        monkeypatch.setitem(rh.ARM_REGISTRY, name, {**rh.ARM_REGISTRY[name], "h_high": 2.3, "beta_margin": 0.5})
    for name in ("MoteV2_G2_D4", "MoteV2_Unified_D4", "MoteV2_Unified_D4_Fixed", "MoteV2_Unified_D3_Fixed"):
        monkeypatch.setitem(rh.ARM_REGISTRY, name, {**rh.ARM_REGISTRY[name], "h_low": 1e9})

    out = tmp_path / "smoke.jsonl"
    rh.main(["--pool", "tune", "--arms", "stage1", "--reps", "2", "--max-new-tokens", "30",
             "--probe-every", "2", "--out", str(out)])

    meta = json.loads(out.read_text().splitlines()[0])
    assert meta["config"]["equivalences"] == {"MoteV2_G2_D4": "Greedy", "MoteV2_Unified_D4_Fixed": "MoteV2_G3_Only",
                                              "MoteV2_Unified_D3_Fixed": "MoteV2_G3_Only"}
    s = summarize(out, n_boot=200, reference_run=out)
    goals = {g["name"].split()[0]: g["status"] for g in s["goalposts"]}
    assert goals["G0-1"] == "PASS"            # 2 reps, deterministic
    assert goals["G0-2"] == "PASS"            # FP32: G2 == greedy exactly
    assert goals["G1-2"] == "PASS"            # FP32: fixed Unified == G3-only exactly
    assert goals["G1-1"] == "PASS"            # a run is trivially faithful to itself
    a = s["arms"]
    assert a["MoteV2_G2_D4"]["equiv_exact"] == 4
    assert a["MoteV2_Unified_D4_Fixed"]["equiv_exact"] == 4 and a["MoteV2_Unified_D4_Fixed"]["gear3_cuts"] > 0
    assert a["MoteV2_Unified_D4"]["gear3_per_problem"] < a["MoteV2_G3_Only"]["gear3_per_problem"]   # the bug, visible
    assert a["Greedy"]["passes"] + a["Greedy"]["n"] > 0
    rec = json.loads(out.read_text().splitlines()[2])
    assert "trace" in rec["arms"]["MoteV2_G3_Only"] and rec["arms"]["MoteV2_G3_Only"]["trace"]


def test_harness_final_preset_with_cooldown(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("run_harness_smoke2", ROOT / "run_harness.py")
    rh = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rh)
    model = make_model(0)
    engine = MoteEngine(model, eos_id=-1, drafter=OracleDrafter(model))
    monkeypatch.setattr(load_mod, "load_mote", lambda *a, **k: (engine, FakeTokenizer()))
    monkeypatch.setattr(load_mod, "format_mbpp_prompt",
                        lambda tok, prompt, tests, device: torch.tensor([[len(prompt) % 200 + 1, 7, 9]]))
    problems = [{"task_id": 950 + i, "prompt": "y" * (i * 7 + 2), "test_list": ["assert f() == 1"],
                 "test_imports": [], "split": "train"} for i in range(3)]
    monkeypatch.setattr(rh.mbpp, "load_problems", lambda pool, limit=None: problems)
    out = tmp_path / "final.jsonl"
    rh.main(["--pool", "tune", "--arms", "final", "--kernel", "mvgemv", "--kernel-backend", "reference",
             "--reps", "1", "--max-new-tokens", "20", "--cooldown", "--cooldown-every", "1",
             "--cooldown-wait", "0", "--cooldown-max", "0", "--out", str(out)])
    lines = [json.loads(x) for x in out.read_text().splitlines()]
    assert sum(1 for r in lines if r.get("type") == "cooldown") >= 3
    s = summarize(out, n_boot=100)
    assert s["thermal"]["cooldown"]["checks"] >= 3
    goals = {g["name"].split()[0]: g["status"] for g in s["goalposts"]}
    assert goals["G0-2"] == "PASS" and goals["G1-2"] == "PASS"
    assert s["arms"]["MoteV2_G2_D4_Torch"]["equiv_ref"] == "Greedy_Torch"
