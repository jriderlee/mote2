"""The docs quote numbers and draw figures from runs/. Fail when any of them drifts from the logs."""
import importlib.util
import json
import re
from pathlib import Path

import pytest

from mote.evalkit.report import summarize

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text()
BENCH = (ROOT / "docs/benchmarks.md").read_text()

spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts/make_figures.py")
figs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(figs)

# run, arm, baseline, documents that quote the speedup and its interval
QUOTED = [
    ("s3_mlx_tune60_quiet", "Mote_G2_D4", "Greedy_MLXLM", (README, BENCH)),
    ("s3_mlx_tune60_quiet", "Greedy", "Greedy_MLXLM", (BENCH,)),
    ("s0_tune170", "MoteV2_G2_D4", "Greedy", (BENCH,)),
    ("s2c_tune170", "MoteV2_G2_D4", "Greedy", (README, BENCH)),
    ("s2d_tune170", "MoteV2_G2_D4", "Greedy", (README, BENCH)),
    ("s2d_tune170", "MoteV2_G2_Tree_Chain4", "Greedy", (BENCH,)),
    ("s2d_tune170", "MoteV2_G2_Tree_Chain7", "Greedy", (BENCH,)),
    ("s2d_tune170", "MoteV2_G2_Tree_W2D4", "Greedy", (BENCH,)),
    ("s2d_tune170", "MoteV2_G2_Tree_W3D3", "Greedy", (BENCH,)),
]


@pytest.mark.parametrize("run,arm,baseline,docs", QUOTED, ids=lambda v: v if isinstance(v, str) else "")
def test_quoted_speedups_match_the_logs(run, arm, baseline, docs):
    s = summarize(ROOT / f"runs/{run}.jsonl", baseline=baseline)
    x, lo, hi = s["arms"][arm]["speedup"]
    for doc in docs:
        assert f"{x:.2f}× ({lo:.2f} to {hi:.2f})" in doc


@pytest.mark.parametrize("run,arm,docs", [
    ("s3_mlx_tune60_quiet", "Greedy_MLXLM", (README, BENCH)), ("s3_mlx_tune60_quiet", "Mote_G2_D4", (README, BENCH)),
    ("s3_mlx_tune60_quiet", "Greedy", (BENCH,)), ("s2c_tune170", "Greedy", (README, BENCH)),
    ("s2c_tune170", "MoteV2_G2_D4", (README, BENCH)), ("s2d_tune170", "Greedy", (BENCH,)),
    ("s2d_tune170", "MoteV2_G2_D4", (BENCH,)), ("s0_tune170", "MoteV2_G2_D4", (BENCH,))])
def test_quoted_speeds_match_the_logs(run, arm, docs):
    for doc in docs:
        assert f"{figs.tok_s(run, arm):.1f}" in doc


def test_gear3_table_matches_the_logs():
    s = summarize(ROOT / "runs/s1_tune170.jsonl")["arms"]
    for label, arm in (("Gear 2", "MoteV2_G2_D4"), ("Gear 3", "MoteV2_G3_Only"), ("Gears 2 and 3", "MoteV2_Unified_D4_Fixed")):
        a = s[arm]
        row = (f"| {label} | {a['passes']}/{a['n']} | {a['fixed']} / {a['broke']} | {a['mcnemar_p']:.1f} | "
               f"{a['speedup'][0]:.2f}× |")
        assert row in BENCH


def test_drafted_share_matches_the_logs():
    flags = [f for p in figs.problems("s2c_tune170") for f in figs.drafted_flags(p["arms"]["MoteV2_G2_D4"])]
    assert f"{sum(flags):,} of the {len(flags):,} tokens" in BENCH
    assert f"{sum(flags) / len(flags):.0%} of all tokens" in README


def test_kernel_table_matches_the_profiles():
    for label, run in (("Stock PyTorch", "s2a_profile"), ("Mote's Metal kernel", "s2c_profile")):
        cells = " | ".join(f"{v:.1f}" for v in figs.verify_ms(run).values())
        assert f"| {label} | {cells} |" in BENCH


def test_step_times_and_estimates_match_the_logs():
    """The 'Prompt style' estimates: refit the step times, recompute every row, and check the quoted table."""
    np = pytest.importorskip("numpy")
    A, y = [], []
    for p in figs.problems("s3_mlx_tune60_quiet"):
        m, g = p["arms"]["Mote_G2_D4"], p["arms"]["Greedy"]
        A += [[1, max(m["tokens"] - m["gear2"] - m["accepted"], 0), m["gear2"]], [1, g["tokens"], 0]]
        y += [1000 * m["elapsed"], 1000 * g["elapsed"]]
    (fixed, step, burst), *_ = np.linalg.lstsq(np.array(A, float), np.array(y), rcond=None)
    assert (f"{step:.1f}", f"{burst:.1f}", f"{fixed:.0f}") == ("8.6", "12.2", "34")
    assert f"{burst / step - 1:.2f}" == "0.42"
    for r in json.loads((ROOT / "runs/prompt_acceptance.json").read_text())["rows"]:
        greedy_steps = r["tokens"] - r["bursts"] - r["accepted"]
        x = (fixed + step * r["tokens"]) / (fixed + step * greedy_steps + burst * r["bursts"])
        assert abs(x - r["estimated_speedup_vs_own_greedy"]) < 0.02
        assert f"| {r['accepted'] / r['bursts']:.2f} | {r['estimated_speedup_vs_own_greedy']:.2f}× |" in BENCH


def test_answer_figure_is_the_logged_answer():
    d = json.loads((ROOT / "docs/figures/data/answer.json").read_text())
    arm = next(p for p in figs.problems("s2c_tune170") if p["task_id"] == 585)["arms"]["MoteV2_G2_D4"]
    assert "".join(t for t, _ in d["tokens"]) == arm["text"]
    assert [f for _, f in d["tokens"]] == figs.drafted_flags(arm)[:-1]
    assert (d["total"], d["drafted"]) == (arm["tokens"], sum(figs.drafted_flags(arm)))


def test_figures_are_up_to_date():
    assert figs.main(["--check"]) == 0


@pytest.mark.parametrize("doc", ["README.md", "mote-mlx/README.md", "research/README.md", "docs/architecture.md",
                                 "docs/benchmarks.md", "docs/reproducing.md"])
def test_relative_links_resolve(doc):
    path = ROOT / doc
    body = path.read_text()
    links = re.findall(r"\]\(([^)\s]+)\)", body) + re.findall(r'(?:src|srcset)="([^"]+)"', body)
    for link in links:
        if link.startswith("http"):
            continue
        target, _, anchor = link.partition("#")
        dest = (path.parent / target).resolve() if target else path
        assert dest.exists(), f"{doc}: {link}"
        if anchor:
            heads = [re.sub(r"[^\w\- ]", "", h).strip().lower().replace(" ", "-")
                     for h in re.findall(r"^#+ (.+)$", dest.read_text(), re.M)]
            assert anchor in heads, f"{doc}: {link}"
