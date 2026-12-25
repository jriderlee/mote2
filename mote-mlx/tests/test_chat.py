"""`mote chat` on a tiny random Qwen2 (no download): multi-turn losslessness, KV-cache reuse equal to a
fresh prefill, EOS-mid-block trim, context trimming, Ctrl-C rollback, commands and the REPL."""
import io
import json
import re

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from mlx_lm.models.cache import make_prompt_cache  # noqa: E402
from rich.console import Console  # noqa: E402

from mote_mlx import chat, cli  # noqa: E402
from mote_mlx.chat import ChatSession, ContextFull  # noqa: E402
from mote_mlx.engine import MoteMLXEngine  # noqa: E402

from test_cli import FakeDetok  # noqa: E402
from test_engine import V, drafter, tiny_model  # noqa: E402

IM_START, IM_END = 500, 501          # inside the tiny model's vocab, so EOS can really be generated
SPECIAL = re.compile(r"(<\|im_start\|>|<\|im_end\|>)")


class ChatTokenizer:
    """Char-level stand-in for Qwen's tokenizer: the two chat specials are single ids."""
    detokenizer = FakeDetok()

    def encode(self, text, add_special_tokens=False):
        out = []
        for part in SPECIAL.split(text):
            if part == "<|im_start|>":
                out.append(IM_START)
            elif part == "<|im_end|>":
                out.append(IM_END)
            else:
                out += [3 + ord(c) % 400 for c in part]
        return out

    def apply_chat_template(self, messages, add_generation_prompt=True):
        return self.encode(f"<|im_start|>user\n{messages[-1]['content']}<|im_end|>\n<|im_start|>assistant\n")

    def decode(self, ids):
        return "".join(chr(97 + t % 26) for t in ids)


def engine(seed=0, eos=IM_END):
    model = tiny_model(seed)
    return MoteMLXEngine(model, eos_id=eos, drafter=drafter(model, seed + 10))


def emitted(session, i):
    """The ids the model actually generated in pair i (reply_ids minus the appended <|im_end|>/newline)."""
    return session.pairs[i].reply_ids[:session.turns[i].tokens]


TURNS = ["hello there", "and now a second question?", "third"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_multiturn_gear2_equals_gear1(seed):
    eng = engine(seed)
    g, m = ChatSession(eng, ChatTokenizer()), ChatSession(eng, ChatTokenizer())
    for msg in TURNS:
        g.turn(msg, max_tokens=24, gear2=False)
        m.turn(msg, max_tokens=24, gear2=True, h_low=1e9)
    assert [p.reply_ids for p in m.pairs] == [p.reply_ids for p in g.pairs]
    assert sum(t.drafted for t in m.turns) > sum(t.accepted for t in m.turns)   # rejections + trims happened


@pytest.mark.parametrize("gear2", [False, True])
def test_each_turn_equals_fresh_greedy_on_full_prefix(gear2):
    """A reply decoded on the reused cache equals plain greedy run from scratch on the whole conversation."""
    eng = engine(3)
    s = ChatSession(eng, ChatTokenizer())
    for i, msg in enumerate(TURNS):
        prompt = s.history_ids() + s.user_ids(msg)
        s.turn(msg, max_tokens=24, gear2=gear2, h_low=1e9)
        fresh = eng.generate(prompt, max_new_tokens=24, enable_gear2=False)["ids"]
        assert emitted(s, i) == fresh


def test_later_turns_prefill_only_new_tokens():
    s = ChatSession(engine(4), ChatTokenizer())
    t1 = s.turn(TURNS[0], max_tokens=16, h_low=1e9)
    assert t1.reused == 0
    cached_before = len(s.cache_ids)
    prompt = s.history_ids() + s.user_ids(TURNS[1])
    t2 = s.turn(TURNS[1], max_tokens=16, h_low=1e9)
    assert t2.reused == cached_before > 0
    assert t2.prefill_new == len(prompt) - cached_before
    assert t2.prefill_new < len(s.user_ids(TURNS[1])) + 3      # only the new user turn (+ reply close)


def test_reused_cache_equals_fresh_prefill():
    eng = engine(5)
    s = ChatSession(eng, ChatTokenizer())
    for msg in TURNS[:2]:
        s.turn(msg, max_tokens=20, h_low=1e9)
    assert s.cache[0].offset == len(s.cache_ids)
    assert s.history_ids()[:len(s.cache_ids)] == s.cache_ids          # cache is an exact history prefix
    fresh = make_prompt_cache(eng.model)
    eng._forward(mx.array(s.cache_ids), fresh)
    probe = mx.array(s.history_ids()[len(s.cache_ids):] + s.user_ids("next"))
    h_reused = eng._forward(probe, s.cache)
    h_fresh = eng._forward(probe, fresh)
    assert mx.allclose(h_reused, h_fresh, atol=1e-4).item()
    assert eng._logits(h_reused).argmax(-1).tolist() == eng._logits(h_fresh).argmax(-1).tolist()
    assert all(a.offset == b.offset for a, b in zip(s.cache, fresh))


class _Oracle:
    """Proposes greedy's own continuation `ref`, so every draft is accepted."""

    def __init__(self, ref):
        self.ref, self.pos = ref, 0

    def draft(self, h_last, t0, m):
        return mx.array((self.ref[self.pos + 1:self.pos + 1 + m] + [0] * m)[:m], dtype=mx.int32)


def _run_oracle(eng, prompt, ref, cache=None):
    oracle, out = _Oracle(ref), []
    eng.drafter = oracle
    for tok in eng.stream(prompt, max_new_tokens=len(ref), enable_gear2=True, h_low=1e9, cache=cache):
        out.append(tok)
        oracle.pos = len(out)
    return out


def test_eos_mid_block_leaves_cache_at_prompt_plus_emitted():
    """With EOS accepted inside a Gear-2 block, the drafts after it must not stay in the cache."""
    # Find a greedy run with a token whose first occurrence falls strictly inside a 5-token block
    # with drafts after it (blocks are [t0, d1..d4] at 0-4, 5-9, ... when all drafts are accepted), skipping
    # runs where the k=5 verify and k=1 greedy split a near-tie on this random model.
    for seed in range(6, 60):
        model = tiny_model(seed)
        prompt = [5 + seed, 6, 7, 8]
        ref = MoteMLXEngine(model, eos_id=V + 1).generate(prompt, max_new_tokens=30, enable_gear2=False)["ids"]
        firsts = [i for i, t in enumerate(ref) if ref.index(t) == i and i % 5 in (1, 2, 3) and i < 25]
        if firsts and _run_oracle(MoteMLXEngine(model, eos_id=V + 1), prompt, ref) == ref:
            break
    else:
        pytest.skip("no suitable greedy sequence")
    stop = firsts[-1]
    eng = MoteMLXEngine(model, eos_id=ref[stop])
    cache = make_prompt_cache(model)
    out = _run_oracle(eng, prompt, ref, cache)
    assert out == ref[:stop + 1]
    assert cache[0].offset == len(prompt) + len(out)        # through the EOS, nothing after it
    fresh = make_prompt_cache(model)
    eng._forward(mx.array(prompt + out), fresh)
    assert mx.allclose(eng._forward(mx.array([9, 10]), cache), eng._forward(mx.array([9, 10]), fresh),
                       atol=1e-5).item()


def test_context_trim_drops_oldest_and_stays_lossless():
    eng = engine(7)
    s = ChatSession(eng, ChatTokenizer(), system="sys", context=160)
    dropped = 0
    for i in range(6):
        msg = f"question number {i}"
        before = list(s.pairs)
        ts = s.turn(msg, max_tokens=20, h_low=1e9)
        dropped += ts.dropped_turns
        assert ts.context_used <= s.context
        # losslessness after a trim: equal to fresh greedy on what was actually kept
        kept = s.history_ids()[:len(s.history_ids()) - len(s.pairs[-1].reply_ids)]
        fresh = eng.generate(kept, max_new_tokens=20, enable_gear2=False)["ids"]
        assert emitted(s, len(s.pairs) - 1) == fresh
        if ts.dropped_turns:
            assert s.pairs[0].user != before[0].user
    assert dropped > 0
    with pytest.raises(ContextFull):
        s.turn("x" * 400, max_tokens=20)


def test_interrupt_rolls_back_turn():
    eng = engine(8)
    s, ref = ChatSession(eng, ChatTokenizer()), ChatSession(eng, ChatTokenizer())
    s.turn(TURNS[0], max_tokens=16, h_low=1e9)
    ref.turn(TURNS[0], max_tokens=16, h_low=1e9)
    n = [0]

    def boom(_tok):
        n[0] += 1
        if n[0] == 5:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        s.turn("interrupted", max_tokens=16, h_low=1e9, on_token=boom)
    assert len(s.pairs) == 1 and len(s.turns) == 1
    assert s.cache[0].offset == len(s.cache_ids)
    s.turn(TURNS[1], max_tokens=16, h_low=1e9)
    ref.turn(TURNS[1], max_tokens=16, h_low=1e9)
    assert s.pairs[-1].reply_ids == ref.pairs[-1].reply_ids


def test_unfinished_reply_is_closed_with_im_end():
    s = ChatSession(engine(9, eos=V + 1), ChatTokenizer())     # EOS never generated: always hits max
    ts = s.turn("hi", max_tokens=8, h_low=1e9)
    assert not ts.finished and ts.tokens == 8
    assert s.pairs[0].reply_ids[8] == V + 1 and len(s.pairs[0].reply_ids) == 10   # + <|im_end|> + "\n"


def test_save_and_reset(tmp_path):
    s = ChatSession(engine(10), ChatTokenizer())
    s.turn("hello", max_tokens=8, h_low=1e9)
    s.turn("again", max_tokens=8, h_low=1e9)
    data = json.loads(s.save(str(tmp_path / "c.json"), model="m").read_text())
    assert [m["role"] for m in data["messages"]] == ["system", "user", "assistant", "user", "assistant"]
    assert len(data["turns"]) == 2 and "tok_s" in data["turns"][0]
    md = s.save(str(tmp_path / "c.md")).read_text()
    assert md.count("## you") == 2 and "tok/s" in md
    s.reset()
    assert s.pairs == [] and s.cache is None and s.turns == []
    assert s.turn("fresh", max_tokens=4, h_low=1e9).reused == 0


# ----------------------------------------------------------------------------- REPL
def loader(seed=0):
    eng = engine(seed)
    return lambda console, repo, plain: (eng, ChatTokenizer())


def scripted(lines):
    it = iter(lines)

    def fn(_prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None
    return fn


def test_rich_repl(tmp_path):
    con = Console(file=io.StringIO(), force_terminal=True, width=140, height=40, record=True)
    path = tmp_path / "chat.json"
    lines = ["hello", "two line\\", "question", f"/save {path}", "/nope", "/reset", "after reset", "/exit", "never"]
    assert chat.main(["--max-tokens", "12", "--h-low", "1e9"], console=con, loader=loader(), input_fn=scripted(lines)) == 0
    text = con.export_text()
    for s in ("MOTE · TURN 1", "MOTE · TURN 2", "THROUGHPUT", "DRAFT ACCEPTANCE", "TOKENS", "PREFILL", "reused",
              "CONTEXT", "saved 2 turns", "unknown command /nope", "history cleared", "peak memory"):
        assert s in text, s
    saved = json.loads(path.read_text())
    assert saved["messages"][3]["content"] == "two line\nquestion"
    assert "TURN 3" not in text                       # numbering restarts after /reset


def test_plain_chat_via_cli(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("first\nsecond\n/exit\nthird\n"))
    con = Console(file=io.StringIO(), force_terminal=False)
    assert cli.main(["chat", "--max-tokens", "10", "--h-low", "1e9"], console=con, loader=loader(1)) == 0
    out, err = capsys.readouterr()
    assert err.count("[turn ") == 2 and "prefill" in err and "reused" in err
    assert "[turn 2" in err and "[turn 3" not in err


def test_one_shot_still_works_and_chat_word_inside_prompt(capsys):
    con = Console(file=io.StringIO(), force_terminal=False)
    assert cli.main(["--plain", "--max-tokens", "5", "let's", "chat"], console=con, loader=loader()) == 0
    assert "5 tokens" in capsys.readouterr().err


# ----------------------------------------------------------------------------- real template (if cached)
def test_token_built_history_matches_qwen_template():
    """With the real Qwen2.5 tokenizer: the incremental history equals apply_chat_template's ids."""
    path = cli.cached_model_path("mlx-community/Qwen2.5-1.5B-Instruct-4bit")
    if path is None:
        pytest.skip("Qwen2.5 tokenizer not cached")
    from pathlib import Path

    from mlx_lm.utils import load_tokenizer
    tok = load_tokenizer(Path(path))             # the same wrapper mote loads in production

    class Eng:
        eos_id = tok.convert_tokens_to_ids("<|im_end|>")

    s = ChatSession(Eng(), tok)
    assert s.history_ids() + s.user_ids("Hi") == cli.chat_ids(tok, "Hi")
    convo = [("write fizzbuzz in python", "```python\nfor i in range(1, 16):\n    print(i)\n```\nDone."),
             ("now  in rust,\nplease", "Sure:\n\nfn main() {}")]
    msgs = []
    for u, a in convo:
        reply = tok.encode(a, add_special_tokens=False) + [Eng.eos_id]
        s.pairs.append(chat._Pair(user=u, user_ids=s.user_ids(u), reply=a, reply_ids=reply + s.newline_ids))
        msgs += [{"role": "user", "content": u}, {"role": "assistant", "content": a}]
    msgs.append({"role": "user", "content": "and go?"})
    ref = list(tok.apply_chat_template(msgs, add_generation_prompt=True))
    assert s.history_ids() + s.user_ids("and go?") == ref
