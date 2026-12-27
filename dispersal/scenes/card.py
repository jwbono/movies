"""Intertitle: a cut to near-black, a sentence or two set plainly, held, then a cut back."""
from lib.core import *

BG = "#07090C"


def setup(sc):
    return {}


def frame(ctx, t, sc, st, q):
    D = sc["duration"]
    ctx.set_source_rgba(*hexc(BG)); ctx.paint()
    lines = sc["text"].split("\n")
    size, lh = sc.get("size", 50), sc.get("size", 50) * 1.45
    a = smooth(ramp(t, 0.35, 1.05)) * (1 - smooth(ramp(t, D - 0.55, D - 0.1)))
    y0 = H / 2 - (len(lines) - 1) * lh / 2 + size * 0.35
    for i, ln in enumerate(lines):
        text(ctx, ln, W / 2, y0 + i * lh, size, INK, a, SANS_L, anchor="c")
