import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_harness", ROOT / "run_harness.py")
rh = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rh)   # must NOT load the model at import time


def test_importing_harness_does_not_load_engine():
    assert "milestone8_mote_v2_eval" not in sys.modules


def test_default_arms_match_old_results_file():
    arms = rh.select_arms(rh.DEFAULT_ARMS, "Greedy")
    assert list(arms) == ["Greedy", "MoteV2_G2_D4", "MoteV2_Unified_D4"]
    # same configs milestone8 used for results_1_5b_mote_v2_mbpp.json
    assert arms["MoteV2_G2_D4"] == dict(enable_gear2=True, enable_gear3=False, num_drafts=4, h_low=0.8)


def test_lossless_arms_are_exactly_the_gear3_off_arms():
    arms = rh.select_arms(",".join(rh.ARM_REGISTRY), "Greedy")
    assert rh.lossless_arms_of(arms) == ["Greedy", "MoteV2_G2_D4", "MoteV2_G2_D3"]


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
