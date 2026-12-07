from lw_llm_lab.evalkit.divergence import classify_decisions

CFG = {"h_high": 1.2, "beta_margin": 0.15}


def test_identical_decisions_defer_to_argmax():
    t = [[0, 1, 0.5, 0.9], [1, 3, 1.5, 0.05, 0, 0.3, 77], [6, 2, 0.4, 0.8]]
    assert classify_decisions(t, t, pos=7, cfg=CFG)["kind"] == "argmax"


def test_gate_tie_entropy_at_threshold():
    ref = [[0, 1, 0.5, 0.9], [1, 3, 1.205, 0.05, 0, 0.3, 77]]
    arm = [[0, 1, 0.5, 0.9], [1, 1, 1.195, 0.05]]
    r = classify_decisions(ref, arm, pos=1, cfg=CFG)
    assert r["kind"] == "gate_tie" and r["decision_pos"] == 1


def test_gate_tie_margin_at_threshold():
    ref = [[3, 3, 2.0, 0.149, 1, 0.3, 5]]
    arm = [[3, 4, 2.0, 0.151]]
    assert classify_decisions(ref, arm, pos=3, cfg=CFG)["kind"] == "gate_tie"


def test_gate_mismatch_far_from_threshold_is_unexplained():
    ref = [[2, 3, 2.5, 0.01, 0, 0.3, 5]]
    arm = [[2, 4, 2.5, 0.01]]     # e.g. the old bug: an accepted draft where Gear 3 clearly should fire
    assert classify_decisions(ref, arm, pos=2, cfg=CFG)["kind"] == "gate_mismatch"


def test_branch_score_tie():
    ref = [[1, 3, 1.5, 0.05, 0, 0.004, 77]]
    arm = [[1, 3, 1.5, 0.05, 1, 0.003, 78]]
    r = classify_decisions(ref, arm, pos=1, cfg=CFG)
    assert r["kind"] == "branch_score_tie" and r["decision_pos"] == 1


def test_branch_mismatch_with_clear_scores():
    ref = [[1, 3, 1.5, 0.05, 0, 0.4, 77]]
    arm = [[1, 3, 1.5, 0.05, 1, 0.5, 78]]
    assert classify_decisions(ref, arm, pos=1, cfg=CFG)["kind"] == "branch_mismatch"


def test_decisions_after_divergence_are_ignored():
    ref = [[0, 1, 0.5, 0.9], [9, 3, 2.5, 0.01, 0, 0.3, 5]]
    arm = [[0, 1, 0.5, 0.9], [9, 1, 2.5, 0.01]]
    assert classify_decisions(ref, arm, pos=4, cfg=CFG)["kind"] == "argmax"


def test_missing_traces():
    assert classify_decisions(None, [], pos=0, cfg=CFG)["kind"] == "no_trace"
