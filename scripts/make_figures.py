#!/usr/bin/env python3
"""Draw the README and docs figures, light and dark, from the saved run logs.

  python scripts/make_figures.py          # rewrites docs/figures/*.svg
  python scripts/make_figures.py --check  # exit 1 if any committed figure is out of date

Standard library only. Every number drawn is read from runs/ at draw time. The two figures that
show token text read docs/figures/data/*.json, which name the run or model they came from.
"""
from __future__ import annotations

import argparse
import json
import sys
from html import escape
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RUNS, OUT = ROOT / "runs", ROOT / "docs/figures"
DATA = OUT / "data"
W = 880
SANS = "-apple-system,BlinkMacSystemFont,'Segoe UI',Helvetica,Arial,sans-serif"
MONO = "ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace"

# amber = came from a draft / is Mote; gray = everything it is compared with
THEMES = {
    "light": dict(ink="#1f2328", soft="#59636e", grid="#d8dee4", rest="#a5adb6", accent="#b86e00",
                  speck="#d98a0b", speck_rest="#c3cad1", cell="#ffe2ad", line="#8c959f"),
    "dark": dict(ink="#e6edf3", soft="#9198a1", grid="#30363d", rest="#6e7681", accent="#cf8d22",
                 speck="#f2b24c", speck_rest="#474e57", cell="#5c4213", line="#7d8590"),
}


# ------------------------------------------------------------------ data
def problems(run: str) -> list[dict]:
    rows = [json.loads(x) for x in (RUNS / f"{run}.jsonl").read_text().splitlines() if x.strip()]
    return [r for r in rows if "task_id" in r]


def tok_s(run: str, arm: str) -> float:
    recs = [p["arms"][arm] for p in problems(run)]
    return sum(r["tokens"] for r in recs) / sum(r["elapsed"] for r in recs)


def drafted_flags(rec: dict) -> list[bool]:
    """True where the token was an accepted draft: the trace has one entry per token the model
    decided itself (a greedy step or the first token of a burst), so accepted drafts are the gaps."""
    decided = {t[0] for t in rec["trace"]}
    return [i not in decided for i in range(rec["tokens"])]


def verify_ms(run: str) -> dict[int, float]:
    d = json.loads((RUNS / f"{run}.json").read_text())
    return {k: mean(r["passes"][str(k)]["total_ms_median"] for r in d["runs"]) for k in (1, 2, 4, 8)}


# ------------------------------------------------------------------ svg helpers
def svg(h: int, title: str, body: list[str]) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {h}" width="{W}" height="{h}" '
            f'role="img" aria-label="{escape(title, quote=True)}">\n<title>{escape(title)}</title>\n'
            + "\n".join(body) + "\n</svg>\n")


def text(x: float, y: float, s: str, fill: str, size: float = 15, anchor: str = "start", weight: int = 400,
         font: str = SANS) -> str:
    return (f'<text x="{x:g}" y="{y:g}" font-family="{font}" font-size="{size:g}" font-weight="{weight}" '
            f'text-anchor="{anchor}" fill="{fill}">{escape(s)}</text>')


def mono(x: float, y: float, s: str, fill: str, cw: float, size: float = 15, weight: int = 400) -> str:
    """Monospace text pinned to a character grid, so it lines up whatever font the viewer has."""
    lead = len(s) - len(s.lstrip(" "))
    s = s.strip(" ")
    if not s:
        return ""
    xs = " ".join(f"{x + (lead + i) * cw:g}" for i in range(len(s)))
    return (f'<text x="{xs}" y="{y:g}" font-family="{MONO}" font-size="{size:g}" font-weight="{weight}" '
            f'fill="{fill}">{escape(s)}</text>')


def rect(x: float, y: float, w: float, h: float, fill: str = "none", stroke: str = "none", r: float = 0,
         extra: str = "") -> str:
    return f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{r:g}" fill="{fill}" stroke="{stroke}" {extra}/>'


def specks(points: list[tuple[float, float]], r: float, color: str) -> str:
    """Many dots as one path (zero-length, round-capped strokes)."""
    d = "".join(f"M{x:.4g} {y:.4g}h0" for x, y in points)
    return f'<path d="{d}" stroke="{color}" stroke-width="{2 * r:g}" stroke-linecap="round" fill="none"/>'


# ------------------------------------------------------------------ figures
GLYPHS = {   # 7 rows, baseline at the bottom
    "m": [".....", ".....", "####.", "#.#.#", "#.#.#", "#.#.#", "#.#.#"],
    "o": ["....", "....", ".##.", "#..#", "#..#", "#..#", ".##."],
    "t": [".#.", ".#.", "###", ".#.", ".#.", ".#.", "..#"],
    "e": ["....", "....", ".##.", "#..#", "####", "#...", ".###"],
}
HEADER_ROWS = 38


def fig_header(t: dict) -> str:
    """The wordmark beside a real run: one row per answer, one dot per token."""
    rows = [drafted_flags(p["arms"]["MoteV2_G2_D4"]) for p in problems("s2c_tune170")[:HEADER_ROWS]]
    pitch, x0, y0 = 5.3, 276, 6
    amber = [(x0 + c * pitch, y0 + r * pitch) for r, row in enumerate(rows) for c, f in enumerate(row) if f]
    gray = [(x0 + c * pitch, y0 + r * pitch) for r, row in enumerate(rows) for c, f in enumerate(row) if not f]
    h = round(2 * y0 + (HEADER_ROWS - 1) * pitch)
    p, x, word = 11.4, 6.0, []
    top = (h - 6 * p) / 2 - p / 2
    for ch in "mote":
        g = GLYPHS[ch]
        word += [(x + c * p, top + r * p) for r, line in enumerate(g) for c, v in enumerate(line) if v == "#"]
        x += (len(g[0]) + 1) * p
    share = sum(map(sum, rows)) / sum(map(len, rows))
    return svg(h, f"mote. Beside the name, {HEADER_ROWS} real benchmark answers drawn as rows of dots, one dot per "
                  f"token; the {share:.0%} that came from accepted drafts are amber.",
               [specks(word, 4.3, t["ink"]), specks(gray, 1.25, t["speck_rest"]), specks(amber, 1.95, t["speck"])])


def fig_burst(t: dict) -> str:
    """One real draft-and-verify burst."""
    d = json.loads((DATA / "burst.json").read_text())
    n, drafts, argmax = d["accepted"], d["drafts"], d["argmax"]
    cw, ch, gap, x0 = 9.3, 40, 12, 176
    cells = [d["t0"], *drafts]
    widths = [max(len(show(a)), len(show(b))) * cw + 26 for a, b in zip(cells, [d["t0"], *argmax])]
    xs = [x0]
    for w in widths[:-1]:
        xs.append(xs[-1] + w + gap)

    def cell(i: int, y: float, s: str, fill: str, stroke: str, ink: str, extra: str = "") -> list[str]:
        s = show(s)
        tx = xs[i] + (widths[i] - len(s) * cw) / 2
        return [rect(xs[i] + .75, y + .75, widths[i] - 1.5, ch - 1.5, fill, stroke, 4, 'stroke-width="1.5" ' + extra),
                mono(tx, y + 25.5, s, ink, cw, 15.5)]

    y1, y2, y3 = 12, 88, 164
    b = [text(0, y1 + 25, "Drafter guesses", t["ink"], 15.5, weight=600), text(0, y2 + 25, "Model checks", t["ink"], 15.5, weight=600),
         text(0, y3 + 25, "Text grows by", t["ink"], 15.5, weight=600)]
    b += cell(0, y1, d["t0"], "none", t["line"], t["ink"])
    for i, s in enumerate(drafts, 1):
        b += cell(i, y1, s, t["cell"] if i <= n else "none", t["accent"] if i <= n else t["rest"], t["ink"] if i <= n else t["soft"],
                  "" if i <= n else 'stroke-dasharray="4 4"')
    for i in range(1, len(cells)):
        ok, cx = i <= n, xs[i] + widths[i] / 2
        if i > n + 1:
            continue                     # rows after the first miss were scored on a wrong prefix: discarded
        b += cell(i, y2, argmax[i - 1], "none", t["accent"] if ok else t["line"], t["ink"])
        if ok:
            b.append(f'<path d="M{cx:g} {y1 + ch + 6:g}V{y2 - 6:g}" stroke="{t["accent"]}" stroke-width="2"/>')
        else:
            my = (y1 + ch + y2) / 2
            b.append(f'<path d="M{cx - 6:g} {my - 6:g}l12 12m0 -12l-12 12" stroke="{t["ink"]}" stroke-width="2.2" stroke-linecap="round"/>')
    for i in range(n + 1):
        b += cell(i, y3, cells[i], t["cell"] if i else "none", t["accent"] if i else t["line"], t["ink"])
    end = xs[n] + widths[n] + 18
    b.append(text(end, y3 + 25, f"{n + 1} tokens from one pass of the model", t["soft"], 15.5))
    if n < len(drafts):
        b.append(text(xs[n + 1] + widths[n + 1] + 18, y2 + 25, "the model's own choice starts the next step", t["soft"], 15.5))
    title = (f"One burst: the drafter guesses {len(drafts)} tokens after {show(d['t0'])!r}, the model checks them in one pass, "
             f"agrees with the first {n}, and the text grows by {n + 1} tokens.")
    return svg(y3 + ch + 8, title, b)


def show(s: str) -> str:
    return s.replace("\n", "⏎").replace(" ", "·") if not s.strip() else s.strip(" ").replace("\n", "⏎")


def fig_tokens(t: dict) -> str:
    """A real answer with the tokens that came from accepted drafts shaded."""
    d = json.loads((DATA / "answer.json").read_text())
    cw, lh, size, x, y = 8.7, 25, 14.5, 0.0, 19.0
    back, front = [], []
    for tok, free in d["tokens"]:
        parts = tok.split("\n")
        for i, part in enumerate(parts):
            if i:
                if free:                  # the newline itself was drafted
                    back.append(rect(x + 1, y - 15.5, cw - 2, 20, t["cell"], r=3))
                x, y = 0.0, y + lh
            if part:
                if free:
                    back.append(rect(x + .6, y - 15.5, len(part) * cw - 1.2, 20, t["cell"], r=3))
                front.append(mono(x, y, part, t["ink"], cw, size))
                x += len(part) * cw
    return svg(round(y + 12), f"A generated Python function. The {d['drafted']} of its {d['total']} tokens that came from accepted drafts are shaded.",
               [s for s in back + front if s])


def bar(x: float, y: float, w: float, h: float, fill: str) -> str:
    r = 4
    return f'<path d="M{x:g} {y:g}h{w - r:.1f}a{r} {r} 0 0 1 {r} {r}v{h - 2 * r:g}a{r} {r} 0 0 1 -{r} {r}h-{w - r:.1f}z" fill="{fill}"/>'


def fig_speed(t: dict) -> str:
    groups = [
        ("The mote command: 4-bit weights on MLX", [
            ("mlx-lm greedy", tok_s("s3_mlx_tune60_quiet", "Greedy_MLXLM"), False),
            ("Mote", tok_s("s3_mlx_tune60_quiet", "Mote_G2_D4"), True)]),
        ("The research engine: FP16 weights on PyTorch", [
            ("Greedy", tok_s("s2c_tune170", "Greedy"), False),
            ("Mote", tok_s("s2c_tune170", "MoteV2_G2_D4"), True)]),
    ]
    x0, scale, bh = 130, (W - 130 - 70) / 140, 22
    b, y = [], 18.0
    for name, bars in groups:
        b.append(text(0, y, name, t["ink"], 15.5, weight=600))
        y += 14
        for label, v, hot in bars:
            b += [text(x0 - 14, y + 16, label, t["ink"] if hot else t["soft"], 15, "end"),
                  bar(x0, y, v * scale, bh, t["accent"] if hot else t["rest"]),
                  text(x0 + v * scale + 9, y + 16, f"{v:.1f}", t["ink"], 15, weight=600 if hot else 400)]
            y += bh + 7
        y += 26
    desc = "; ".join(f"{n}: " + ", ".join(f"{lab} {v:.1f}" for lab, v, _ in bs) for n, bs in groups)
    b.append(text(x0, y - 8, "Tokens per second, prompt processing included. Apple M5, MBPP tune split.", t["soft"], 13.5))
    return svg(round(y + 2), f"Tokens per second. {desc}.", b)


def fig_verify(t: dict) -> str:
    stock, ours = verify_ms("s2a_profile"), verify_ms("s2c_profile")
    x0, x1, y0, y1, hi = 52, 640, 262, 34, 45
    X = lambda k: x0 + 24 + (k - 1) / 7 * (x1 - x0 - 24)       # noqa: E731
    Y = lambda v: y0 - v / hi * (y0 - y1)                      # noqa: E731
    b = [text(0, 14, "Milliseconds per forward pass", t["soft"], 14)]
    for v in (0, 10, 20, 30, 40):
        b += [f'<path d="M{x0} {Y(v):g}H{x1 + 8}" stroke="{t["grid"]}" stroke-width="1"/>', text(x0 - 12, Y(v) + 5, str(v), t["soft"], 14, "end")]
    for k in (1, 2, 4, 8):
        b.append(text(X(k), y0 + 24, str(k), t["soft"], 14, "middle"))
    b.append(text((X(1) + X(8)) / 2, y0 + 48, "Tokens checked in the pass", t["soft"], 14, "middle"))
    for data, col, name, wt in ((stock, t["rest"], "Stock PyTorch", 400), (ours, t["accent"], "Mote's Metal kernel", 600)):
        pts = " ".join(f"{X(k):.1f},{Y(v):.1f}" for k, v in data.items())
        b.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.5" stroke-linejoin="round" stroke-linecap="round"/>')
        b += [f'<circle cx="{X(k):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{col}"/>' for k, v in data.items()]
        b += [text(x1 + 22, Y(data[8]) + 1, name, t["ink"], 15, weight=wt),
              text(x1 + 22, Y(data[8]) + 20, f"8 tokens cost {data[8] / data[1] - 1:+.0%} vs one", t["soft"], 14)]
    vals = "; ".join(f"{k}: {stock[k]:.1f} vs {ours[k]:.1f}" for k in stock)
    return svg(y0 + 58, f"Milliseconds per pass by tokens checked, stock PyTorch vs Mote's kernel. {vals}.", b)


FIGURES = {"header": fig_header, "burst": fig_burst, "tokens": fig_tokens, "speed": fig_speed, "verify-cost": fig_verify}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)
    stale = []
    for name, draw in FIGURES.items():
        for theme, tokens in THEMES.items():
            path, new = OUT / f"{name}-{theme}.svg", draw(tokens)
            if args.check:
                if not path.exists() or path.read_text() != new:
                    stale.append(path.name)
            else:
                path.write_text(new)
    if stale:
        print("out of date, run scripts/make_figures.py:", ", ".join(stale), file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
