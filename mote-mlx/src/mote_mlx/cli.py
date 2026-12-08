"""`mote` command line: stream a coding answer from 4-bit Qwen2.5-1.5B with Mote speculative decoding.

  mote "write a python function that checks if a string is a palindrome"
  mote --compare "..."          # plain greedy, then Mote, back to back; speedup + identical-token check
  echo "..." | mote --plain     # no UI, just the text (also used automatically when piped)
  mote chat                     # multi-turn conversation, KV cache kept across turns (see chat.py)

Every number on screen is measured in this run: tok/s = generated tokens / wall time (prompt
processing included), draft acceptance = accepted drafts / proposed drafts, tokens per pass =
tokens committed per Gear-2 verify pass, peak memory = MLX's peak allocation.
"""
from __future__ import annotations

import argparse
import io
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import __version__

AMBER, TEXT, DIM, GREEN, LINE = "#F2B24C", "#D8D8D3", "#8C8F96", "#7FD18B", "#3A3B40"
SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
SPARK = "▁▂▃▄▅▆▇█"
MODEL_LABEL = "qwen2.5-1.5b-instruct · 4bit"


# ----------------------------------------------------------------------------- pieces
def spaced(label: str) -> str:
    """Instrument-style panel label: uppercase, letter-spaced."""
    return label.upper()


def panel(body: Any, title: Optional[str] = None, accent: bool = False, title_accent: bool = False,
          expand: bool = True) -> Panel:
    t = None if title is None else Text(spaced(title), style=AMBER if title_accent else DIM)
    return Panel(body, title=t, title_align="left", box=box.SQUARE, border_style=AMBER if accent else LINE,
                 padding=(0, 1), expand=expand, style=TEXT)


def spinner(t: Optional[float] = None) -> str:
    return SPIN[int((time.perf_counter() if t is None else t) * 12) % len(SPIN)]


def sparkline(values: list[float], width: int = 14) -> str:
    v = values[-width:]
    if not v:
        return ""
    hi = max(v) or 1.0
    return "".join(SPARK[min(len(SPARK) - 1, int(x / hi * (len(SPARK) - 1) + 0.5))] for x in v)


def meter(frac: float, width: int = 24) -> Text:
    n = max(0, min(width, round(frac * width)))
    return Text.assemble(("▮" * n, AMBER), ("▮" * (width - n), LINE))


def bar(frac: float, width: int, style: str) -> Text:
    n = max(0, min(width, round(frac * width)))
    return Text.assemble(("━" * n, style), ("━" * (width - n), LINE))


def fmt_mb(b: float) -> str:
    return f"{b / 1e6:,.0f}"


def tail_markdown(text: str, max_lines: int) -> str:
    """Last max_lines lines of a markdown answer, re-opening a code fence the cut fell inside."""
    lines = text.split("\n")
    if len(lines) <= max_lines:
        return text
    cut = len(lines) - max_lines
    head, rest = lines[:cut], lines[cut:]
    fences = [ln for ln in head if ln.lstrip().startswith("```")]
    if len(fences) % 2 == 1:                       # cut is inside a code block
        rest = [fences[-1].strip()] + rest[1:]
    return "\n".join(rest)


# ----------------------------------------------------------------------------- run state
@dataclass
class RunState:
    label: str = ""
    text: str = ""
    ids: list[int] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
    t0: float = 0.0
    t_end: Optional[float] = None
    rates: list[float] = field(default_factory=list)
    _last_sample: tuple[float, int] = (0.0, 0)

    @property
    def elapsed(self) -> float:
        return ((self.t_end or time.perf_counter()) - self.t0) if self.t0 else 0.0

    @property
    def tok_s(self) -> float:
        e = self.elapsed
        return len(self.ids) / e if e > 0 else 0.0

    @property
    def acceptance(self) -> Optional[float]:
        d = self.stats.get("drafted", 0)
        return self.stats.get("accepted", 0) / d if d else None

    @property
    def tokens_per_pass(self) -> Optional[float]:
        g2 = self.stats.get("gear2", 0)
        return 1 + self.stats.get("accepted", 0) / g2 if g2 else None

    def sample(self) -> None:
        """Windowed tok/s for the sparkline (called by the UI thread)."""
        now, n = time.perf_counter(), len(self.ids)
        t_prev, n_prev = self._last_sample
        if t_prev and now - t_prev >= 0.2:
            self.rates.append((n - n_prev) / (now - t_prev))
            self._last_sample = (now, n)
        elif not t_prev:
            self._last_sample = (now, n)


def _append(state: RunState, seg: str, on_text: Optional[Callable[[str], None]]) -> None:
    if seg:
        state.text += seg
        if on_text:
            on_text(seg)


def run_generation(engine: Any, tokenizer: Any, prompt_ids: list[int], state: RunState, *,
                   max_tokens: int, gear2: bool, h_low: float,
                   on_text: Optional[Callable[[str], None]] = None) -> None:
    """Decode into `state` (text, ids, counters), streaming. Runs on the calling thread: MLX streams
    are per-thread, so decoding stays on the main thread and only the UI refresh runs elsewhere."""
    import mlx.core as mx

    detok = tokenizer.detokenizer
    detok.reset()
    eos = engine.eos_id
    mx.synchronize()
    state.t0 = time.perf_counter()
    for tok in engine.stream(prompt_ids, max_new_tokens=max_tokens, enable_gear2=gear2, h_low=h_low,
                             stats=state.stats):
        state.ids.append(tok)
        if tok == eos:
            break
        detok.add_token(tok)
        _append(state, detok.last_segment, on_text)      # last_segment is consumed on read: read it once
    detok.finalize()
    _append(state, detok.last_segment, on_text)
    mx.synchronize()
    state.t_end = time.perf_counter()


# ----------------------------------------------------------------------------- views
def header(first_run: bool) -> Panel:
    rest = "  │  lossless speculative decoding  │  apple silicon · metal" + ("  │  first run" if first_run else "")
    return panel(Text.assemble(("MOTE", f"bold {AMBER}"), (f" {__version__}", DIM), (rest, DIM)), accent=True)


def stats_row(st: RunState) -> Table:
    acc, tpp = st.acceptance, st.tokens_per_pass
    thr = Group(Text.assemble((f"{st.tok_s:.1f}", f"bold {AMBER}"), (" tok/s", DIM)),
                Text(sparkline(st.rates) or " ", style=AMBER))
    if acc is None:
        dacc = Group(Text("—", style=f"bold {DIM}"), Text("no drafts yet", style=DIM))
    else:
        dacc = Group(Text.assemble((f"{acc * 100:.0f}%", f"bold {AMBER}"),
                                   (f"  {st.stats.get('accepted', 0)}/{st.stats.get('drafted', 0)} drafts", DIM)),
                     meter(acc))
    toks = Group(Text.assemble((f"{len(st.ids)}", "bold"), (f" tokens · {st.elapsed:.1f} s", DIM)),
                 Text(f"{tpp:.2f} tokens per verify pass" if tpp else "greedy steps only", style=DIM))
    grid = Table.grid(expand=True, padding=(0, 1))
    for _ in range(3):
        grid.add_column(ratio=1)
    grid.add_row(panel(thr, "throughput"), panel(dacc, "draft acceptance"), panel(toks, "tokens"))
    return grid


def spec_line(status: str) -> Text:
    return Text(f"{MODEL_LABEL} │ drafter head │ greedy-verified │ {status}", style=DIM)


def output_panel(text: str, title: str, max_lines: Optional[int] = None) -> Panel:
    src = tail_markdown(text, max_lines) if max_lines else text
    body = Markdown(src or " ", code_theme="monokai", inline_code_theme="monokai")
    return panel(body, title)


class StreamView:
    def __init__(self, console: Console, st: RunState):
        self.console, self.st = console, st

    def __rich__(self):
        self.st.sample()
        budget = max(6, self.console.height - 12)
        return Group(output_panel(self.st.text, "output · streaming", budget), stats_row(self.st),
                     spec_line(f"{spinner()} generating"))


def compare_panel(st: RunState, title: str, mote: bool, max_rate: float, state: str) -> Panel:
    style = AMBER if mote else DIM
    if state == "waiting":
        body = Group(Text("—", style=f"bold {DIM}"), bar(0, 30, style), Text("waiting", style=DIM))
    else:
        rate = Text.assemble((f"{st.tok_s:.1f}", f"bold {AMBER if mote else TEXT}"), (" tok/s", DIM))
        tail = f"{len(st.ids)} tokens · {st.elapsed:.2f} s" + (f"   {spinner()}" if state == "running" else "")
        body = Group(rate, bar(st.tok_s / max_rate if max_rate else 0, 30, style), Text(tail, style=DIM))
    return panel(body, title, accent=mote, title_accent=mote)


class CompareView:
    def __init__(self, greedy: RunState, mote: RunState):
        self.g, self.m = greedy, mote
        self.phase = "greedy"

    def row(self) -> Table:
        top = max(self.g.tok_s, self.m.tok_s, 1e-9)
        gs = "running" if self.phase == "greedy" else "done"
        ms = "waiting" if self.phase == "greedy" else ("running" if self.phase == "mote" else "done")
        grid = Table.grid(expand=True, padding=(0, 1))
        grid.add_column(ratio=1)
        grid.add_column(ratio=1)
        grid.add_row(compare_panel(self.g, "baseline · greedy", False, top, gs),
                     compare_panel(self.m, "mote · speculative", True, top, ms))
        return grid

    def __rich__(self):
        return self.row()


def first_difference(a: list[int], b: list[int]) -> Optional[int]:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def result_panel(g: RunState, m: RunState) -> Panel:
    speed = m.tok_s / g.tok_s if g.tok_s else 0.0
    diff = first_difference(g.ids, m.ids)
    if diff is None:
        same = Text.assemble(("✓", GREEN), (f" {len(m.ids)}/{len(g.ids)} tokens identical", TEXT))
    else:
        same = Text.assemble(("≠", AMBER), (f" outputs differ from token {diff} of {len(g.ids)}", TEXT))
    body = Text.assemble((f"{speed:.2f}x", f"bold {AMBER}"), (" speedup   │  ", DIM), same,
                         ("   │  same prompt, run back to back", DIM))
    return panel(body, "result", accent=True, title_accent=True)


# ----------------------------------------------------------------------------- model download / setup
class _ByteBars:
    """Collects the byte counters huggingface_hub's download progress bars report (drawn by us, not tqdm)."""
    bars: list = []

    @classmethod
    def make(cls):
        from tqdm import tqdm

        class Silent(tqdm):
            def __init__(self, *a, **k):
                k.pop("name", None)
                k["file"] = io.StringIO()
                k["disable"] = False
                super().__init__(*a, **k)
                cls.bars.append(self)

        return Silent

    @classmethod
    def done_bytes(cls) -> float:
        b = [float(x.n) for x in cls.bars if getattr(x, "unit", "") == "B"]
        return max(b) if b else 0.0


def cached_model_path(repo: str) -> Optional[str]:
    from huggingface_hub import snapshot_download

    try:
        return snapshot_download(repo, local_files_only=True,
                                 allow_patterns=["*.json", "*.safetensors", "*.py", "tokenizer.model", "*.tiktoken", "*.txt"])
    except Exception:
        return None


def setup_view(rows: list[Text]) -> Panel:
    return panel(Group(*rows), "setup")


def download_model(console: Console, repo: str, live: Live, rows: list[Text], row_idx: int) -> str:
    from huggingface_hub import HfApi, snapshot_download

    patterns = ["*.json", "*.safetensors", "*.py", "tokenizer.model", "*.tiktoken", "*.txt"]
    try:
        info = HfApi().model_info(repo, files_metadata=True)
        total = float(sum((s.size or 0) for s in info.siblings or []
                          if any(s.rfilename.endswith(p.lstrip("*")) for p in patterns)))
    except Exception:
        total = 0.0
    out: dict[str, Any] = {}

    def work():
        try:
            out["path"] = snapshot_download(repo, allow_patterns=patterns, tqdm_class=_ByteBars.make())
        except Exception as e:  # noqa: BLE001
            out["err"] = e

    th = threading.Thread(target=work, daemon=True)
    t_start = time.perf_counter()
    th.start()
    name = repo.split("/")[-1].lower().replace("-instruct-4bit", " 4bit")
    while th.is_alive():
        done = _ByteBars.done_bytes()
        el = time.perf_counter() - t_start
        speed = done / el if el > 0 else 0.0
        frac = min(1.0, done / total) if total else 0.0
        eta = (total - done) / speed if speed > 0 and total else 0.0
        rows[row_idx] = Text.assemble(("↓", AMBER), (f" {name:<20}", TEXT), bar(frac, 30, AMBER),
                                      (f"  {frac * 100:3.0f}%  {fmt_mb(done)}/{fmt_mb(total)} MB", TEXT),
                                      (f"  {speed / 1e6:.1f} MB/s · {eta:.0f} s", DIM))
        live.update(setup_view(rows))
        time.sleep(0.12)
    th.join()
    if "err" in out:
        raise out["err"]
    rows[row_idx] = Text.assemble(("✓", GREEN), (f" {name:<20}", TEXT), (f"downloaded · {fmt_mb(total)} MB", DIM))
    live.update(setup_view(rows))
    return out["path"]


def prepare(console: Console, model_repo: str, plain: bool) -> tuple[Any, Any]:
    """Find or download the base model, load it with the bundled drafter, warm up. Shows the SETUP panel."""
    import mlx.core as mx

    from .engine import load_mote_mlx

    path = cached_model_path(model_repo)
    first_run = path is None
    if plain:
        if first_run:
            print(f"mote: downloading {model_repo} (one time)...", file=sys.stderr)
            from huggingface_hub import snapshot_download
            path = snapshot_download(model_repo)
        engine, tok = load_mote_mlx(model_path=path)
        warm_up(engine, tok)
        return engine, tok

    console.print(header(first_run))
    name = model_repo.split("/")[-1].lower().replace("-instruct-4bit", " 4bit")
    rows = [Text.assemble(("✓", GREEN), (" drafter head        ", TEXT), ("bundled · ready", DIM)),
            Text.assemble(("✓", GREEN), (f" {name:<20}", TEXT), ("cached", DIM)) if not first_run
            else Text.assemble(("↓", AMBER), (f" {name:<20}", TEXT), ("starting", DIM)),
            Text.assemble(("·", DIM), (" warm-up             ", TEXT), ("waiting", DIM))]
    with Live(setup_view(rows), console=console, refresh_per_second=10, transient=not first_run) as live:
        if first_run:
            path = download_model(console, model_repo, live, rows, 1)
        rows[2] = Text.assemble((spinner(), AMBER), (" loading + warm-up   ", TEXT), ("compiling kernels", DIM))
        live.update(setup_view(rows))
        engine, tok = load_mote_mlx(model_path=path)
        warm_up(engine, tok)
        rows[2] = Text.assemble(("✓", GREEN), (" warm-up             ", TEXT), ("done", DIM))
        live.update(setup_view(rows))
    if first_run:
        console.print(Text("  one-time download, cached in ~/.cache/huggingface", style=DIM))
    mx.reset_peak_memory()
    return engine, tok


def warm_up(engine: Any, tok: Any) -> None:
    """Compile kernels (k=1 steps, k=5 verify, the draft chain) so the first timed run isn't charged for it."""
    ids = chat_ids(tok, "Hi")
    for gear2 in (False, True):
        engine.generate(ids, max_new_tokens=12, enable_gear2=gear2, h_low=10.0)


def chat_ids(tokenizer: Any, prompt: str) -> list[int]:
    ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True)
    return list(ids) if not isinstance(ids, str) else tokenizer.encode(ids)


# ----------------------------------------------------------------------------- commands
def cmd_run(console: Console, engine: Any, tok: Any, prompt: str, args: argparse.Namespace) -> RunState:
    import mlx.core as mx

    st = RunState()
    ids = chat_ids(tok, prompt)
    if args.plain:
        def emit(seg: str) -> None:
            sys.stdout.write(seg)
            sys.stdout.flush()

        run_generation(engine, tok, ids, st, max_tokens=args.max_tokens, gear2=not args.greedy, h_low=args.h_low,
                       on_text=emit)
        sys.stdout.write("\n")
        acc = st.acceptance
        print(f"[{len(st.ids)} tokens · {st.elapsed:.2f} s · {st.tok_s:.1f} tok/s"
              + (f" · draft acceptance {acc * 100:.0f}%" if acc is not None else "") + "]", file=sys.stderr)
        return st

    with Live(StreamView(console, st), console=console, refresh_per_second=10, transient=True):
        run_generation(engine, tok, ids, st, max_tokens=args.max_tokens, gear2=not args.greedy, h_low=args.h_low)
    console.print(output_panel(st.text, "output"))
    console.print(stats_row(st))
    console.print(spec_line(f"done · peak memory {mx.get_peak_memory() / 1e9:.2f} GB"))
    return st


def cmd_compare(console: Console, engine: Any, tok: Any, prompt: str, args: argparse.Namespace) -> tuple[RunState, RunState]:
    ids = chat_ids(tok, prompt)
    g, m = RunState(label="greedy"), RunState(label="mote")
    view = CompareView(g, m)
    if not args.plain:
        console.print(Text("  greedy first, then mote: same prompt, never at the same time", style=DIM))
    live = None if args.plain else Live(view, console=console, refresh_per_second=10, transient=True)
    if live:
        live.start()
    try:
        run_generation(engine, tok, ids, g, max_tokens=args.max_tokens, gear2=False, h_low=args.h_low)
        view.phase = "mote"
        run_generation(engine, tok, ids, m, max_tokens=args.max_tokens, gear2=True, h_low=args.h_low)
        view.phase = "done"
    finally:
        if live:
            live.stop()
    if args.plain:
        diff = first_difference(g.ids, m.ids)
        print(m.text)
        print(f"greedy {g.tok_s:.1f} tok/s | mote {m.tok_s:.1f} tok/s | {m.tok_s / g.tok_s:.2f}x | "
              + ("identical" if diff is None else f"differ from token {diff}"), file=sys.stderr)
        return g, m
    console.print(output_panel(m.text, "output"))
    console.print(view.row())
    console.print(result_panel(g, m))
    return g, m


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    from .engine import MLX_MODEL_ID

    ap = argparse.ArgumentParser(prog="mote", description="Lossless speculative decoding for a 4-bit coder on Apple Silicon.",
                                 epilog="multi-turn conversation: mote chat (mote chat --help)")
    ap.add_argument("prompt", nargs="*", help="what to ask (reads stdin if empty)")
    ap.add_argument("--compare", action="store_true", help="run plain greedy, then Mote, and compare speed and tokens")
    ap.add_argument("--greedy", action="store_true", help="plain greedy decoding only (no drafting)")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--h-low", type=float, default=0.8, help="entropy gate: draft when entropy is below this")
    ap.add_argument("--model", default=MLX_MODEL_ID, help=argparse.SUPPRESS)
    ap.add_argument("--plain", action="store_true", help="no UI: stream plain text (automatic when piped)")
    ap.add_argument("--version", action="version", version=f"mote {__version__}")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None, console: Optional[Console] = None,
         loader: Optional[Callable[[Console, str, bool], tuple[Any, Any]]] = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "chat":
        from .chat import main as chat_main
        return chat_main(argv[1:], console=console, loader=loader)
    args = parse_args(argv)
    console = console or Console(highlight=False)
    prompt = " ".join(args.prompt).strip()
    if not prompt and not sys.stdin.isatty():
        prompt = sys.stdin.read().strip()
    if not prompt:
        console.print("usage: mote \"your coding question\"   (mote --help for options)")
        return 2
    args.plain = args.plain or not console.is_terminal
    try:
        engine, tok = (loader or prepare)(console, args.model, args.plain)
        if args.compare:
            cmd_compare(console, engine, tok, prompt, args)
        else:
            cmd_run(console, engine, tok, prompt, args)
    except KeyboardInterrupt:
        console.print(Text("\n  stopped", style=DIM))
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
