"""`mote chat`: multi-turn conversation with Mote, keeping the KV cache across turns.

  mote chat                       # interactive REPL (/reset, /save [path], /exit)
  printf 'q1\\nq2\\n' | mote chat  # piped: one turn per line, plain output

History is Qwen2.5's chat template, built token by token:

  <|im_start|>system\\n{system}<|im_end|>\\n
  <|im_start|>user\\n{msg}<|im_end|>\\n<|im_start|>assistant\\n   (one per turn)
  {generated ids, ending in <|im_end|>}\\n

Each assistant reply is kept as the exact ids the model generated, so the conversation is never
re-tokenized and the KV cache stays valid: a turn prefills only the tokens past the longest common
prefix of the cached ids and the new conversation. When history + message + max_tokens would pass
the context budget (default 8,192 of Qwen2.5's 32,768), the oldest user/assistant pairs are dropped,
which costs one re-prefill of what is left.

Losslessness is the engine's: every reply token is the base model's argmax given the conversation
prefix in the cache, in Gear 2 exactly as in Gear 1.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
DEFAULT_CONTEXT = 8192


class ContextFull(ValueError):
    """The system prompt + this message + max_tokens alone do not fit the context budget."""


@dataclass
class TurnStats:
    turn: int
    tokens: int = 0
    elapsed: float = 0.0
    prefill_new: int = 0
    reused: int = 0
    context_used: int = 0
    dropped_turns: int = 0
    gear1: int = 0
    gear2: int = 0
    drafted: int = 0
    accepted: int = 0
    finished: bool = True          # False: hit max_tokens before <|im_end|>

    @property
    def tok_s(self) -> float:
        return self.tokens / self.elapsed if self.elapsed > 0 else 0.0

    @property
    def acceptance(self) -> Optional[float]:
        return self.accepted / self.drafted if self.drafted else None


@dataclass
class _Pair:
    user: str
    user_ids: list[int]
    reply: str = ""
    reply_ids: list[int] = field(default_factory=list)   # generated ids + <|im_end|> + "\n"


def common_prefix(a: list[int], b: list[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


class ChatSession:
    """Conversation state + a live KV cache. No UI; the REPL and the tests drive it."""

    def __init__(self, engine: Any, tokenizer: Any, system: Optional[str] = None,
                 context: int = DEFAULT_CONTEXT):
        self.engine, self.tok = engine, tokenizer
        self.system = DEFAULT_SYSTEM if system is None else system
        self.context = int(context)
        self.system_ids = self._encode(f"<|im_start|>system\n{self.system}<|im_end|>\n")
        self.newline_ids = self._encode("\n")
        self.pairs: list[_Pair] = []
        self.turns: list[TurnStats] = []
        self.cache: Optional[list] = None
        self.cache_ids: list[int] = []          # exactly the tokens held by self.cache

    # ------------------------------------------------------------------ tokens
    def _encode(self, text: str) -> list[int]:
        try:
            return list(self.tok.encode(text, add_special_tokens=False))
        except TypeError:
            return list(self.tok.encode(text))

    def user_ids(self, msg: str) -> list[int]:
        return self._encode(f"<|im_start|>user\n{msg}<|im_end|>\n<|im_start|>assistant\n")

    def history_ids(self) -> list[int]:
        ids = list(self.system_ids)
        for p in self.pairs:
            ids += p.user_ids + p.reply_ids
        return ids

    @property
    def messages(self) -> list[dict]:
        out = [{"role": "system", "content": self.system}]
        for p in self.pairs:
            out += [{"role": "user", "content": p.user}, {"role": "assistant", "content": p.reply}]
        return out

    # ------------------------------------------------------------------ cache
    def _new_cache(self) -> None:
        from mlx_lm.models.cache import make_prompt_cache
        self.cache, self.cache_ids = make_prompt_cache(self.engine.model), []

    def _trim_to(self, k: int) -> None:
        """Cut every layer back to k tokens (per layer: an interrupted forward can leave them uneven)."""
        for c in self.cache:
            if c.offset > k:
                c.trim(c.offset - k)
        self.cache_ids = self.cache_ids[:k]

    def reset(self) -> None:
        self.pairs, self.turns = [], []
        self.cache, self.cache_ids = None, []

    def plan(self, msg: str, max_tokens: int) -> tuple[list[int], int]:
        """Drop oldest pairs until history + msg + max_tokens fits. Returns (prompt ids, pairs dropped)."""
        uid = self.user_ids(msg)
        if len(self.system_ids) + len(uid) + max_tokens > self.context:
            raise ContextFull(f"message ({len(uid)} tokens) + max tokens ({max_tokens}) does not fit "
                              f"the {self.context:,}-token context")
        dropped = 0
        while self.pairs and len(self.history_ids()) + len(uid) + max_tokens > self.context:
            self.pairs.pop(0)
            dropped += 1
        return self.history_ids() + uid, dropped

    # ------------------------------------------------------------------ one turn
    def turn(self, msg: str, *, max_tokens: int = 1024, gear2: bool = True, h_low: float = 0.8,
             on_start: Optional[Callable[[TurnStats], None]] = None,
             on_token: Optional[Callable[[int], None]] = None, stats: Optional[dict] = None) -> TurnStats:
        """Generate the reply to `msg`, prefilling only uncached tokens. On KeyboardInterrupt (or any
        error) the turn is discarded: history unchanged, cache rolled back to its pre-turn prefix."""
        import mlx.core as mx

        eng, eos = self.engine, self.engine.eos_id
        target, dropped = self.plan(msg, max_tokens)
        if self.cache is None:
            self._new_cache()
        k = common_prefix(self.cache_ids, target)
        k = min(k, len(target) - 1)              # always prefill >= 1 token (we need its logits)
        if k == 0:
            self._new_cache()
        else:
            self._trim_to(k)
        self.cache_ids = target[:k]
        ts = TurnStats(turn=len(self.turns) + 1, prefill_new=len(target) - k, reused=k, dropped_turns=dropped)
        if on_start:
            on_start(ts)
        emitted: list[int] = []
        engine_stats: dict = stats if stats is not None else {}     # live engine counters
        mx.synchronize()
        t0 = time.perf_counter()
        try:
            for tok in eng.stream(target[k:], max_new_tokens=max_tokens, enable_gear2=gear2, h_low=h_low,
                                  stats=engine_stats, cache=self.cache):
                emitted.append(tok)
                if on_token:
                    on_token(tok)
                if tok == eos:
                    break
            mx.synchronize()
        except BaseException:
            self._trim_to(k)
            self.cache_ids = target[:k]
            raise
        ts.elapsed = time.perf_counter() - t0
        ts.tokens = len(emitted)
        for key in ("gear1", "gear2", "drafted", "accepted"):
            setattr(ts, key, engine_stats.get(key, 0))
        ts.finished = bool(emitted) and emitted[-1] == eos
        offset = self.cache[0].offset
        self.cache_ids = (target + emitted)[:offset]
        reply_ids = emitted if ts.finished else emitted + [eos]       # close an unfinished reply
        text_ids = reply_ids[:-1]
        self.pairs.append(_Pair(user=msg, user_ids=target[len(self.history_ids()):],
                                reply=self.tok.decode(text_ids), reply_ids=reply_ids + self.newline_ids))
        ts.context_used = len(target) + len(emitted)
        self.turns.append(ts)
        return ts

    # ------------------------------------------------------------------ save
    def save(self, path: str, model: str = "") -> Path:
        p = Path(path).expanduser()
        if p.suffix.lower() == ".md":
            lines = [f"# mote chat · {time.strftime('%Y-%m-%d %H:%M')}", ""]
            if model:
                lines += [f"model: {model}", ""]
            for m, ts in zip(self.pairs, self.turns[-len(self.pairs):] if self.pairs else []):
                acc = f" · draft acceptance {ts.acceptance * 100:.0f}%" if ts.acceptance is not None else ""
                lines += ["## you", "", m.user, "", "## mote", "", m.reply, "",
                          f"_{ts.tokens} tokens · {ts.tok_s:.1f} tok/s{acc}_", ""]
            p.write_text("\n".join(lines))
        else:
            data = {"model": model, "context": self.context, "messages": self.messages,
                    "turns": [dict(asdict(t), tok_s=round(t.tok_s, 2)) for t in self.turns]}
            p.write_text(json.dumps(data, indent=2, ensure_ascii=False))
        return p


# ============================================================================= REPL
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    from . import __version__
    from .engine import MLX_MODEL_ID

    ap = argparse.ArgumentParser(prog="mote chat", description="Multi-turn chat with Mote (KV cache kept across turns).")
    ap.add_argument("--greedy", action="store_true", help="plain greedy decoding only (no drafting)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="per reply")
    ap.add_argument("--h-low", type=float, default=0.8, help="entropy gate: draft when entropy is below this")
    ap.add_argument("--context", type=int, default=DEFAULT_CONTEXT,
                    help="token budget for history + reply; oldest turns are dropped past it (model max 32768)")
    ap.add_argument("--system", default=None, help="system prompt (default: Qwen2.5's)")
    ap.add_argument("--model", default=MLX_MODEL_ID, help=argparse.SUPPRESS)
    ap.add_argument("--plain", action="store_true", help="no UI (automatic when piped)")
    ap.add_argument("--version", action="version", version=f"mote {__version__}")
    a = ap.parse_args(argv)
    if not 0 < a.context <= 32768:
        ap.error("--context must be in 1..32768")
    return a


def stats_line(ts: TurnStats, context: int) -> Any:
    from rich.text import Text

    from .cli import AMBER, DIM, TEXT

    sep = ("  │  ", DIM)
    acc = ts.acceptance
    parts: list = [("THROUGHPUT ", DIM), (f"{ts.tok_s:.1f}", f"bold {AMBER}"), (" tok/s", DIM), sep,
                   ("DRAFT ACCEPTANCE ", DIM)]
    parts += ([(f"{acc * 100:.0f}%", f"bold {AMBER}"), (f" {ts.accepted}/{ts.drafted}", DIM)] if acc is not None
              else [("—", DIM)])
    parts += [sep, ("TOKENS ", DIM), (f"{ts.tokens}", f"bold {TEXT}"), (f" · {ts.elapsed:.1f} s", DIM), sep,
              ("PREFILL ", DIM), (f"{ts.prefill_new:,}", TEXT), (f" new · {ts.reused:,} reused", DIM), sep,
              ("CONTEXT ", DIM), (f"{ts.context_used:,}", TEXT), (f"/{context:,}", DIM)]
    if not ts.finished:
        parts += [sep, ("cut at max tokens", AMBER)]
    return Text.assemble(*parts)


def plain_stats(ts: TurnStats, context: int) -> str:
    acc = f" · draft acceptance {ts.acceptance * 100:.0f}%" if ts.acceptance is not None else ""
    return (f"[turn {ts.turn} · {ts.tokens} tokens · {ts.elapsed:.2f} s · {ts.tok_s:.1f} tok/s{acc} · "
            f"prefill {ts.prefill_new} new / {ts.reused} reused · context {ts.context_used}/{context}"
            + ("" if ts.finished else " · cut at max tokens") + "]")


HELP = "/reset clears history · /save [path] writes json (or .md) · /exit quits · end a line with \\ to continue"


def read_message(input_fn: Callable[[str], str], first_prompt: str, cont_prompt: str) -> str:
    """One message; a line ending in a backslash continues on the next line."""
    lines = []
    line = input_fn(first_prompt)
    while line.endswith("\\"):
        lines.append(line[:-1])
        line = input_fn(cont_prompt)
    lines.append(line)
    return "\n".join(lines).strip()


class _TurnView:
    def __init__(self, console: Any, st: Any, n: int, session: ChatSession):
        self.console, self.st, self.n, self.session = console, st, n, session

    def __rich__(self):
        from rich.console import Group

        from .cli import output_panel, spec_line, spinner, stats_row
        self.st.sample()
        budget = max(6, self.console.height - 12)
        return Group(output_panel(self.st.text, f"mote · turn {self.n} · streaming", budget), stats_row(self.st),
                     spec_line(f"{spinner()} generating"))


def handle_command(line: str, session: ChatSession, args: argparse.Namespace,
                   say: Callable[[str], None]) -> Optional[str]:
    """Run a /command. Returns 'exit' to quit, 'done' if handled, None if not a command."""
    if not line.startswith("/"):
        return None
    cmd, _, rest = line.partition(" ")
    cmd = cmd.lower()
    if cmd in ("/exit", "/quit"):
        return "exit"
    if cmd == "/reset":
        session.reset()
        say("history cleared · kv cache dropped")
        return "done"
    if cmd == "/save":
        path = rest.strip() or time.strftime("mote-chat-%Y%m%d-%H%M%S.json")
        try:
            p = session.save(path, model=args.model)
            say(f"saved {len(session.pairs)} turns → {p}")
        except OSError as e:
            say(f"could not save: {e}")
        return "done"
    if cmd in ("/help", "/?"):
        say(HELP)
        return "done"
    say(f"unknown command {cmd} · {HELP}")
    return "done"


def run_turn_rich(console: Any, session: ChatSession, msg: str, args: argparse.Namespace) -> None:
    from rich.live import Live
    from rich.text import Text

    from .cli import DIM, RunState, _append, output_panel

    st = RunState()
    detok = session.tok.detokenizer
    detok.reset()
    eos = session.engine.eos_id

    def on_start(ts: TurnStats) -> None:
        if ts.dropped_turns:
            console.print(Text(f"  context: dropped {ts.dropped_turns} oldest turn(s) to stay under "
                               f"{session.context:,} tokens · history re-prefilled", style=DIM))
        st.t0 = time.perf_counter()

    def on_token(tok: int) -> None:
        st.ids.append(tok)
        if tok != eos:
            detok.add_token(tok)
            _append(st, detok.last_segment, None)

    n = len(session.turns) + 1
    with Live(_TurnView(console, st, n, session), console=console, refresh_per_second=10, transient=True):
        ts = session.turn(msg, max_tokens=args.max_tokens, gear2=not args.greedy, h_low=args.h_low,
                          on_start=on_start, on_token=on_token, stats=st.stats)
    detok.finalize()
    _append(st, detok.last_segment, None)
    console.print(output_panel(st.text, f"mote · turn {ts.turn}"))
    console.print(stats_line(ts, session.context))


def run_turn_plain(session: ChatSession, msg: str, args: argparse.Namespace) -> None:
    detok = session.tok.detokenizer
    detok.reset()
    eos = session.engine.eos_id

    def on_token(tok: int) -> None:
        if tok != eos:
            detok.add_token(tok)
            sys.stdout.write(detok.last_segment)
            sys.stdout.flush()

    ts = session.turn(msg, max_tokens=args.max_tokens, gear2=not args.greedy, h_low=args.h_low, on_token=on_token)
    detok.finalize()
    sys.stdout.write(detok.last_segment + "\n")
    sys.stdout.flush()
    print(plain_stats(ts, session.context), file=sys.stderr)


def main(argv: Optional[list[str]] = None, console: Any = None,
         loader: Optional[Callable[[Any, str, bool], tuple[Any, Any]]] = None,
         input_fn: Optional[Callable[[str], str]] = None) -> int:
    from rich.console import Console
    from rich.text import Text

    from .cli import AMBER, DIM, prepare

    args = parse_args(argv)
    console = console or Console(highlight=False)
    interactive = input_fn is not None or (sys.stdin.isatty() and console.is_terminal)
    args.plain = args.plain or not console.is_terminal
    try:
        engine, tok = (loader or prepare)(console, args.model, args.plain)
    except KeyboardInterrupt:
        return 130
    session = ChatSession(engine, tok, system=args.system, context=args.context)

    if args.plain:
        def say(s: str) -> None:
            print(f"mote: {s}", file=sys.stderr)
    else:
        def say(s: str) -> None:
            console.print(Text(f"  {s}", style=DIM))
        console.print(Text(f"  chat · {HELP}", style=DIM))

    if input_fn is None:
        if interactive and not args.plain:
            input_fn = lambda p: console.input(p)      # noqa: E731
        elif interactive:
            input_fn = input
        else:
            lines = iter(sys.stdin.read().splitlines())

            def input_fn(_p: str) -> str:
                try:
                    return next(lines)
                except StopIteration:
                    raise EOFError from None

    first = "" if args.plain else f"[bold {AMBER}]›[/] "
    cont = "" if args.plain else f"[{DIM}]·[/] "
    while True:
        try:
            msg = read_message(input_fn, first, cont)
        except (EOFError, KeyboardInterrupt):
            if not args.plain:
                console.print()
            break
        if not msg:
            continue
        r = handle_command(msg, session, args, say)
        if r == "exit":
            break
        if r == "done":
            continue
        try:
            if args.plain:
                run_turn_plain(session, msg, args)
            else:
                run_turn_rich(console, session, msg, args)
        except KeyboardInterrupt:
            say("turn stopped · history unchanged")
        except ContextFull as e:
            say(str(e))
    if not args.plain and session.turns:
        import mlx.core as mx
        console.print(Text(f"  {len(session.turns)} turns · peak memory {mx.get_peak_memory() / 1e9:.2f} GB",
                           style=DIM))
    return 0
