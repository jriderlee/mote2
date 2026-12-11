import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_harness", ROOT / "run_harness.py")
rh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rh)   # must NOT load the model at import time


def test_importing_harness_does_not_load_engine_or_torch_model():
    """Checked in a fresh interpreter: other test files may import the loader during collection."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('rh', r'{ROOT / 'run_harness.py'}')\n"
        "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
        "bad = [k for k in ('milestone8_mote_v2_eval', 'lw_llm_lab.mote.load', 'torch') if k in sys.modules]\n"
        "print(bad); sys.exit(1 if bad else 0)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stdout + out.stderr


def test_default_arms_match_old_results_file():
    arms = rh.select_arms(rh.DEFAULT_ARMS, "Greedy")
    assert list(arms) == ["Greedy", "MoteV2_G2_D4", "MoteV2_Unified_D4"]
    # same configs milestone8 used for results_1_5b_mote_v2_mbpp.json; old names keep the OLD gating
    assert arms["MoteV2_G2_D4"] == dict(enable_gear2=True, enable_gear3=False, num_drafts=4, h_low=0.8)
    assert arms["MoteV2_Unified_D4"]["gear3_aware_acceptance"] is False


def test_equivalences():
    arms = rh.select_arms("stage1", "Greedy")
    assert rh.equivalences_of(arms, "Greedy") == {
        "MoteV2_G2_D4": "Greedy",
        "MoteV2_Unified_D4_Fixed": "MoteV2_G3_Only",
        "MoteV2_Unified_D3_Fixed": "MoteV2_G3_Only",
    }   # old-gating Unified_D4 claims nothing; G3_Only is a reference, not a claimant


def test_no_equivalence_without_matching_g3_arm():
    arms = rh.select_arms("Greedy,MoteV2_Unified_D4_Fixed", "Greedy")
    assert rh.equivalences_of(arms, "Greedy") == {}


def test_fixed_and_old_arms_differ_only_in_the_flag():
    a, b = rh.ARM_REGISTRY["MoteV2_Unified_D4"], rh.ARM_REGISTRY["MoteV2_Unified_D4_Fixed"]
    assert {k: v for k, v in a.items() if k != "gear3_aware_acceptance"} == \
           {k: v for k, v in b.items() if k != "gear3_aware_acceptance"}


def test_bad_arm_and_bad_baseline_rejected():
    with pytest.raises(SystemExit):
        rh.select_arms("Greedy,Nope", "Greedy")
    with pytest.raises(SystemExit):
        rh.select_arms("MoteV2_G2_D4", "Greedy")


def test_pool_is_required():
    with pytest.raises(SystemExit):
        rh.parse_args(["--out", "x.jsonl"])


def test_report_cli_runs_and_exit_code_reflects_goalposts(tmp_path):
    # Build a tiny clean run with the fake engine, then call report.py as a subprocess.
    sys.path.insert(0, str(ROOT / "tests"))
    from fakes import FakeEngine, check_pass
    from lw_llm_lab.evalkit import protocol
    from lw_llm_lab.evalkit.runlog import RunLog

    arms = {"Greedy": {"max_new_tokens": 6}, "G2": {"max_new_tokens": 6, "speed": 1.3}}
    p = tmp_path / "r.jsonl"
    meta = {"config": {"arms": arms, "baseline": "Greedy", "lossless_arms": ["G2"]}, "env": {}}
    eng = FakeEngine()
    protocol.run_eval([{"task_id": i, "inp": i} for i in range(1, 4)], arms=arms, generate_fn=eng.generate,
                      make_input=lambda it: it["inp"], check_pass=check_pass, runlog=RunLog(p, meta),
                      reps=1, seed=0, baseline="Greedy", lossless_arms=["G2"])
    out = subprocess.run([sys.executable, str(ROOT / "report.py"), str(p), "--n-boot", "200"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert "1.30x" in out.stdout and "G0-2 lossless" in out.stdout


def test_stage2d_arms_all_claim_losslessness():
    arms = rh.select_arms("stage2d", "Greedy")
    eq = rh.equivalences_of(arms, "Greedy")
    assert set(eq) == {n for n in arms if n != "Greedy"} and set(eq.values()) == {"Greedy"}
    pytest.importorskip("torch")
    from lw_llm_lab.mote.tree import PRESETS
    assert all(arms[n].get("tree") in PRESETS for n in arms if "Tree" in n)


def test_final_preset_equivalences_respect_kernels():
    arms = rh.select_arms("final", "Greedy")
    assert rh.equivalences_of(arms, "Greedy", "mvgemv") == {
        "MoteV2_G2_D4": "Greedy",
        "MoteV2_Unified_D4_Fixed": "MoteV2_G3_Only",
        "MoteV2_G2_D4_Torch": "Greedy_Torch",       # torch arm compared with torch greedy, never the kernel's
    }


def test_older_presets_keep_their_equivalences():
    arms = rh.select_arms("stage1", "Greedy")
    assert rh.equivalences_of(arms, "Greedy") == {
        "MoteV2_G2_D4": "Greedy", "MoteV2_Unified_D4_Fixed": "MoteV2_G3_Only",
        "MoteV2_Unified_D3_Fixed": "MoteV2_G3_Only"}
