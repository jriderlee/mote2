"""CLI behaviour on a tiny random model (no download): plain and rich runs, --compare, and the helpers."""
import io

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from rich.console import Console  # noqa: E402

from mote_mlx import cli  # noqa: E402
from mote_mlx.engine import MoteMLXEngine  # noqa: E402

from test_engine import V, drafter, tiny_model  # noqa: E402


class FakeDetok:
    """Like mlx-lm's streaming detokenizers, last_segment is consumed when read."""

    def reset(self):
        self._seg = ""

    def add_token(self, t):
        self._seg += chr(97 + t % 26)

    def finalize(self):
        pass

    @property
    def last_segment(self):
        seg, self._seg = self._seg, ""
        return seg


class FakeTokenizer:
    detokenizer = FakeDetok()

    def apply_chat_template(self, messages, add_generation_prompt=True):
        return [3 + ord(c) % 50 for c in messages[0]["content"]][:12]


def loader_for(seed=0):
    model = tiny_model(seed)
    eng = MoteMLXEngine(model, eos_id=V + 1, drafter=drafter(model, seed + 10))
    return lambda console, repo, plain: (eng, FakeTokenizer())


def rich_console():
    return Console(file=io.StringIO(), force_terminal=True, width=100, height=30, record=True)


def test_plain_run_streams_text(capsys):
    con = Console(file=io.StringIO(), force_terminal=False)
    assert cli.main(["--plain", "--max-tokens", "20", "hello"], console=con, loader=loader_for()) == 0
    out, err = capsys.readouterr()
    assert len(out.strip()) == 20 and "20 tokens" in err


def test_rich_run_shows_measured_panels():
    con = rich_console()
    assert cli.main(["--max-tokens", "24", "--h-low", "1e9", "hello"], console=con, loader=loader_for()) == 0
    text = con.export_text()
    for label in ("OUTPUT", "THROUGHPUT", "DRAFT ACCEPTANCE", "TOKENS", "24 tokens", "greedy-verified", "peak memory"):
        assert label in text
    assert "vs greedy" not in text and "speedup" not in text      # a normal run claims no comparison


def test_compare_runs_both_and_checks_identity():
    con = rich_console()
    assert cli.main(["--compare", "--max-tokens", "24", "--h-low", "1e9", "hi"], console=con, loader=loader_for(1)) == 0
    text = con.export_text()
    assert "BASELINE · GREEDY" in text and "MOTE · SPECULATIVE" in text and "RESULT" in text
    assert "24/24 tokens identical" in text       # Gear 2 is lossless on the tiny model


def test_result_panel_reports_a_difference_honestly():
    g, m = cli.RunState(ids=[1, 2, 3, 4]), cli.RunState(ids=[1, 2, 9, 4])
    g.t0 = m.t0 = 1.0
    g.t_end, m.t_end = 2.0, 1.5
    con = rich_console()
    con.print(cli.result_panel(g, m))
    out = con.export_text()
    assert "differ from token 2 of 4" in out and "identical" not in out and "2.00x" in out


def test_tail_markdown_reopens_code_fence():
    text = "intro\n```python\n" + "\n".join(f"x{i} = {i}" for i in range(10)) + "\n```\nend"
    tail = cli.tail_markdown(text, 5)
    assert tail.startswith("```python") and tail.endswith("end")
    assert cli.tail_markdown("a\nb", 5) == "a\nb"


def test_small_helpers():
    assert cli.first_difference([1, 2], [1, 2]) is None
    assert cli.first_difference([1, 2], [1, 3]) == 1
    assert cli.first_difference([1, 2], [1, 2, 3]) == 2
    assert len(cli.sparkline([1, 2, 3, 4], width=3)) == 3 and cli.sparkline([]) == ""
    st = cli.RunState(stats={"accepted": 3, "drafted": 12, "gear2": 4})
    assert st.acceptance == 0.25 and st.tokens_per_pass == 1.75
