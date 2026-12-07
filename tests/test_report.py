import json
from pathlib import Path

import pytest

from fakes import FakeEngine, check_pass
from lw_llm_lab.evalkit import protocol
from lw_llm_lab.evalkit.report import format_report, load_reference, summarize
from lw_llm_lab.evalkit.runlog import RunLog

ARMS = {
    "Greedy": {"max_new_tokens": 8, "passes": (1, 2, 3)},
    "Fast": {"max_new_tokens": 8, "speed": 1.5, "passes": (1, 2, 3), "diverge_on": (4,),
             "gear2": 2, "accepted": 3},
    "Branchy": {"max_new_tokens": 8, "passes": (1, 2, 5)},
}


def _run(tmp_path, gap=0.05, probe_values=(32.0, 32.0, 32.0, 32.0), nondet=(), pair=(7, 9, 9, 7)):
    eng = FakeEngine()
    arms = {k: dict(v) for k, v in ARMS.items()}
    if nondet:
        arms["Greedy"]["nondeterministic_on"] = nondet
    probes = iter(probe_values)
    p = tmp_path / "run.jsonl"
    meta = {"config": {"arms": arms, "baseline": "Greedy", "lossless_arms": ["Fast"]}, "env": {"chip": "fake"}}
    protocol.run_eval(
        [{"task_id": 10 + i, "split": "test", "inp": i + 1} for i in range(6)],
        arms=arms, generate_fn=eng.generate, make_input=lambda it: it["inp"],
        check_pass=check_pass, runlog=RunLog(p, meta), reps=2, seed=0,
        baseline="Greedy", lossless_arms=["Fast"],
        diagnose_fn=lambda inp, b, a, pos: {"pos": pos, "top2_gap": gap, "base_tok": pair[0], "arm_tok": pair[1],
                                            "top1_tok": pair[2], "top2_tok": pair[3]},
        probe_fn=lambda: {"tokens": 64, "elapsed": 2.0, "tok_s": next(probes)}, probe_every=3,
    )
    return p


def _goal(summary, prefix):
    return next(g for g in summary["goalposts"] if g["name"].startswith(prefix))


def test_summary_numbers(tmp_path):
    s = summarize(_run(tmp_path), n_boot=300)
    g, f, b = (s["arms"][k] for k in ("Greedy", "Fast", "Branchy"))
    assert (g["passes"], g["n"]) == (3, 6)
    assert f["speedup"][0] == pytest.approx(1.5)
    assert f["speedup"][1] == pytest.approx(1.5) and f["speedup"][2] == pytest.approx(1.5)
    assert f["exact_matches"] == 5
    assert f["divergences"] == [{"task_id": 13, "pos": 3, "top2_gap": 0.05, "pair_is_top2": True}]
    assert (b["fixed"], b["broke"]) == (1, 1) and b["mcnemar_p"] == 1.0
    # tau = tokens committed per Gear-2 pass = (bursts + accepted) / bursts
    assert f["tau_g2"] == pytest.approx((6 * 2 + 6 * 3) / (6 * 2))
    assert f["accept_rate"] == pytest.approx(18 / 48)


def test_goalposts_pass_on_clean_run(tmp_path):
    s = summarize(_run(tmp_path), n_boot=200)
    assert _goal(s, "G0-1")["status"] == "PASS"
    assert _goal(s, "G0-2")["status"] == "PASS"
    assert _goal(s, "G0-3")["status"] == "PASS"
    assert _goal(s, "G0-4")["status"] == "SKIP"   # no reference given
    text = format_report(s)
    assert "G0-2" in text and "Fast" in text


def test_lossless_goalpost_fails_on_real_disagreement(tmp_path):
    s = summarize(_run(tmp_path, gap=1.7), n_boot=200, near_tie=0.25)
    assert _goal(s, "G0-2")["status"] == "FAIL"


def test_determinism_goalpost_fails(tmp_path):
    s = summarize(_run(tmp_path, nondet=(2,)), n_boot=200)
    assert _goal(s, "G0-1")["status"] == "FAIL"


def test_thermal_goalpost_fails_on_drift(tmp_path):
    s = summarize(_run(tmp_path, probe_values=(32.0, 31.0, 29.0, 28.0)), n_boot=200, drift_tol=0.03)
    goal = _goal(s, "G0-3")
    assert goal["status"] == "FAIL"
    assert s["thermal"]["drift"] == pytest.approx(28.0 / 32.0 - 1)


def test_reference_reproduction(tmp_path):
    p = _run(tmp_path)
    ref_path = tmp_path / "old.json"
    old = [{"task_id": 10 + i, "Greedy": {"pass": i + 1 in (1, 2, 3), "tokens": 8}} for i in range(6)]
    ref_path.write_text(json.dumps(old))
    s = summarize(p, n_boot=200, reference=load_reference(ref_path, "Greedy"))
    assert _goal(s, "G0-4")["status"] == "PASS"

    old[0]["Greedy"]["pass"] = False
    ref_path.write_text(json.dumps(old))
    s = summarize(p, n_boot=200, reference=load_reference(ref_path, "Greedy"))
    assert _goal(s, "G0-4")["status"] == "FAIL"


def test_load_reference_reads_real_milestone_file():
    ref = load_reference(Path(__file__).resolve().parents[1] / "results_1_5b_mote_v2_mbpp.json", "Greedy")
    assert len(ref) == 50
    assert sum(r["pass"] for r in ref.values()) == 29


def test_baseline_listed_as_lossless_is_ignored(tmp_path):
    """Regression: run_harness marks Greedy itself as lossless (gear3 off). The report
    must not audit the baseline against itself (it has no divergence list)."""
    p = _run(tmp_path)
    lines = p.read_text().splitlines()
    meta = json.loads(lines[0])
    meta["config"]["lossless_arms"] = ["Greedy", "Fast"]
    lines[0] = json.dumps(meta)
    p.write_text("\n".join(lines) + "\n")
    s = summarize(p, n_boot=200)
    goal = _goal(s, "G0-2")
    assert goal["status"] == "PASS"
    assert "Greedy" not in goal["detail"]


def test_determinism_goalpost_is_skip_with_one_rep(tmp_path):
    """With reps=1 there is nothing to compare, so G0-1 must not claim PASS."""
    p = _run(tmp_path)
    lines = p.read_text().splitlines()
    meta = json.loads(lines[0])
    meta["config"]["reps"] = 1
    lines[0] = json.dumps(meta)
    p.write_text("\n".join(lines) + "\n")
    assert _goal(summarize(p, n_boot=200), "G0-1")["status"] == "SKIP"


def test_lossless_goalpost_fails_when_arm_token_is_not_in_the_top2_pair(tmp_path):
    """Tiny top-1/top-2 gap does not excuse a divergence if the arm chose some third token."""
    s = summarize(_run(tmp_path, gap=0.0156, pair=(7, 42, 7, 9)), n_boot=200)
    assert _goal(s, "G0-2")["status"] == "FAIL"


def test_thermal_reports_worst_dip(tmp_path):
    s = summarize(_run(tmp_path, probe_values=(32.0, 29.0, 32.0, 32.0)), n_boot=200)
    assert s["thermal"]["worst_dip"] == pytest.approx(29.0 / 32.0 - 1)
