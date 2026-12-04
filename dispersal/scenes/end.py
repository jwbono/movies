"""End card: title, provenance lines, source list taken from FACTS.md."""
import os, re
from lib.core import *


def setup(sc):
    src = []
    p = os.path.join(ROOT, "FACTS.md")
    if os.path.exists(p):
        m = re.search(r"<!-- endcard -->(.*?)<!-- /endcard -->", open(p).read(), re.S)
        if m:
            src = [l.strip("- ").strip() for l in m.group(1).strip().splitlines() if l.strip()]
    return {"src": src}


def frame(ctx, t, sc, st, q):
    ctx.set_source_rgba(*hexc(SLATE)); ctx.paint()
    a1 = fade(t, 0.3, 5.2, 1.2, 0.8)
    text(ctx, "DISPERSAL", W / 2, H / 2 - 10, 96, INK, a1, SANS_L, anchor="c", track=18)
    ctx.set_source_rgba(*hexc(EMBER, a1)); ctx.set_line_width(2)
    ctx.move_to(W / 2 - 40, H / 2 + 40); ctx.line_to(W / 2 + 40, H / 2 + 40); ctx.stroke()
    text(ctx, "All imagery generated from code and public elevation data.", W / 2, H / 2 + 100, 30, MUTED, a1, SANS_L, anchor="c")
    text(ctx, "Wolf tracks and territories approximate.", W / 2, H / 2 + 142, 30, MUTED, a1, SANS_L, anchor="c")
    a2 = fade(t, 5.4, sc["duration"] + 1, 0.8, 0.8) * (1 - smooth(ramp(t, sc["duration"] - 1.0, sc["duration"])))
    text(ctx, "SOURCES", 140, 150, 30, EMBER, a2, MONO, track=4)
    y = 210
    for s in st["src"][:17]:
        text(ctx, s, 140, y, 28, INK, a2 * 0.9, SANS_L)
        y += 42
    text(ctx, "Narration delivered as on-screen text. Full citations with URLs: FACTS.md", 140, H - 70, 28, MUTED, a2, SANS_L)
