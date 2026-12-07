import json

import pytest

from fakes import FakeEngine, check_pass
from lw_llm_lab.evalkit import protocol
from lw_llm_lab.evalkit.runlog import RunLog, config_hash, read_runlog

META = {"config": {"split": "test", "arms": {"A": {}}, "reps": 2}, "env": {"chip": "fake"}}


# --- RunLog ---------------------------------------------------------------

def test_runlog_roundtrip_and_resume(tmp_path):
    p = tmp_path / "run.jsonl"
    log = RunLog(p, META)
    log.append({"type": "problem", "task_id": 5, "arms": {}})
    log.append({"type": "probe", "tok_s": 30.0})
    assert RunLog(p, META).done_task_ids() == {5}       # reopening resumes
    meta, problems, probes = read_runlog(p)
    assert meta["config_hash"] == config_hash(META["config"])
    assert [r["task_id"] for r in problems] == [5]
    assert probes[0]["tok_s"] == 30.0


def test_runlog_refuses_config_change(tmp_path):
    p = tmp_path / "run.jsonl"
    RunLog(p, META)
    changed = {"config": {**META["config"], "reps": 3}, "env": {"chip": "other"}}
    with pytest.raises(RuntimeError, match="config"):
        RunLog(p, changed)


def test_runlog_env_change_is_allowed_on_resume(tmp_path):
    p = tmp_path / "run.jsonl"
    RunLog(p, META)
    RunLog(p, {"config": META["config"], "env": {"chip": "rebooted"}})


def test_read_runlog_keeps_last_record_per_task(tmp_path):
    p = tmp_path / "run.jsonl"
    log = RunLog(p, META)
    log.append({"type": "problem", "task_id": 1, "v": 1})
    log.append({"type": "problem", "task_id": 1, "v": 2})
    _, problems, _ = read_runlog(p)
    assert len(problems) == 1 and problems[0]["v"] == 2


def test_read_runlog_tolerates_truncated_last_line(tmp_path):
    p = tmp_path / "run.jsonl"
    log = RunLog(p, META)
    log.append({"type": "problem", "task_id": 1})
    with open(p, "a") as f:
        f.write('{"type": "problem", "task_id": 2, "arm')   # crash mid-write
    _, problems, _ = read_runlog(p)
    assert [r["task_id"] for r in problems] == [1]


# --- Protocol -------------------------------------------------------------

def test_arm_order_is_seeded_per_problem_and_a_permutation():
    names = ["Greedy", "G2", "Unified"]
    o1 = protocol.arm_order(11, names, seed=0)
    assert sorted(o1) == sorted(names)
    assert o1 == protocol.arm_order(11, names, seed=0)
    orders = {tuple(protocol.arm_order(t, names, seed=0)) for t in range(40)}
    assert len(orders) > 1, "order must actually vary across problems"


def test_run_problem_interleaves_reps_and_takes_median():
    eng = FakeEngine()
    arms = {"A": {"max_new_tokens": 4}, "B": {"max_new_tokens": 4, "speed": 2.0}}
    order, res = protocol.run_problem(1, 1, arms, eng.generate, reps=3, seed=0)
    # 3 reps x 2 arms, and each rep runs every arm before the next rep starts
    called = [("A" if c[1].get("speed") is None else "B") for c in eng.calls]
    assert called == order * 3
    assert res["A"]["elapsed_reps"] == pytest.approx([0.12] * 3)
    assert res["B"]["elapsed"] == pytest.approx(0.06)
    assert res["A"]["reps_consistent"] is True
    assert res["A"]["ids"] == [100, 101, 102, 103]


def test_run_problem_flags_nondeterminism():
    eng = FakeEngine()
    arms = {"A": {"max_new_tokens": 4, "nondeterministic_on": (1,)}}
    _, res = protocol.run_problem(1, 1, arms, eng.generate, reps=2, seed=0)
    assert res["A"]["reps_consistent"] is False


def _problems(n):
    return [{"task_id": 100 + i, "split": "test", "inp": i + 1} for i in range(n)]


def test_run_eval_end_to_end_with_resume(tmp_path):
    eng = FakeEngine()
    arms = {
        "Greedy": {"max_new_tokens": 6, "passes": (1, 2)},
        "Fast": {"max_new_tokens": 6, "speed": 1.5, "passes": (1, 3), "diverge_on": (2,),
                 "gear2": 2, "accepted": 3},
    }
    gaps = []

    def diagnose(inp, ref_rec, arm_rec, pos, cfg):
        gaps.append(pos)
        return {"pos": pos, "top2_gap": 0.01}

    p = tmp_path / "run.jsonl"
    log = RunLog(p, {"config": {"arms": arms}, "env": {}})
    kwargs = dict(
        arms=arms, generate_fn=eng.generate, make_input=lambda it: it["inp"],
        check_pass=check_pass, reps=2, seed=0, baseline="Greedy",
        lossless_arms=["Fast"], diagnose_fn=diagnose,
        probe_fn=lambda: {"tokens": 64, "elapsed": 2.0, "tok_s": 32.0}, probe_every=2,
    )
    protocol.run_eval(_problems(2), runlog=log, **kwargs)
    # resume with a longer list: only the new problem runs
    n_calls = len(eng.calls)
    protocol.run_eval(_problems(3), runlog=RunLog(p, {"config": {"arms": arms}, "env": {}}), **kwargs)
    assert len(eng.calls) - n_calls == 2 * 2      # 1 problem x 2 arms x 2 reps

    _, problems, probes = read_runlog(p)
    assert [r["task_id"] for r in problems] == [100, 101, 102]
    by = {r["task_id"]: r for r in problems}
    assert by[100]["arms"]["Greedy"]["pass"] is True
    assert by[100]["arms"]["Fast"]["pass"] is True
    assert by[101]["arms"]["Fast"]["diverges_at"] == 3
    assert by[101]["arms"]["Fast"]["divergence"]["top2_gap"] == 0.01
    assert by[100]["arms"]["Fast"]["diverges_at"] is None
    assert "divergence" not in by[100]["arms"]["Fast"]
    assert gaps == [3]
    assert len(probes) >= 2
    assert sorted(by[100]["arm_order"]) == ["Fast", "Greedy"]
