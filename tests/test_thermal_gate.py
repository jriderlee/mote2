import pytest

from lw_llm_lab.evalkit.protocol import ThermalGate


def gate_with(values, **kw):
    it = iter(values)
    slept = []
    g = ThermalGate(lambda: {"tokens": 64, "elapsed": 2.0, "tok_s": next(it)}, sleep=slept.append, **kw)
    return g, slept


def test_reference_is_first_probe_and_fast_machine_never_waits():
    g, slept = gate_with([32.0, 31.8, 32.1], threshold=0.03, every=1)
    assert g(0)["waited_s"] == 0 and g.reference == 32.0
    assert g(1)["waited_s"] == 0 and g(2)["waited_s"] == 0
    assert slept == []


def test_waits_until_recovered():
    # ref 32; 30.0 is 6% low -> wait; 30.5 still low -> wait; 31.2 within 3% -> go
    g, slept = gate_with([32.0, 30.0, 30.5, 31.2], threshold=0.03, every=1, wait_s=10)
    g(0)
    rec = g(1)
    assert slept == [10, 10] and rec["waited_s"] == 20 and rec["recovered"] is True
    assert rec["probes"] == [30.0, 30.5, 31.2]


def test_gives_up_after_max_wait_and_says_so():
    g, slept = gate_with([32.0] + [29.0] * 10, threshold=0.03, every=1, wait_s=10, max_wait_s=30)
    g(0)
    rec = g(1)
    assert rec["waited_s"] == 30 and rec["recovered"] is False


def test_only_checks_every_n_problems():
    g, slept = gate_with([32.0, 31.9, 31.9], every=5)
    assert g(0) is not None          # first call always probes (sets the reference)
    assert all(g(i) is None for i in (1, 2, 3, 4))
    assert g(5) is not None
