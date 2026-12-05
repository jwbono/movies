"""End card: title, the honesty statement, sources (all text >= 28 px)."""
from lib.core import *

SOURCES = [
    "Dalege, Galesic & Olsson, Psych. Review 2025 · Centola et al., Science 2018 · Kuran, Public Choice 1989",
    "Wlezien, AJPS 1995 · Brookings Vital Statistics on Congress · AP (2026, provisional)",
    "Voteview DW-NOMINATE (Lewis, Poole, Rosenthal et al.) · General Social Survey 1972–2024 (NORC)",
    "DellaPosta, ASR 2020 · Kiley & Vaisey, ASR 2020 · Restrepo Ochoa & Vaisey 2024 · Rosenfeld, Socius 2017 · Gallup",
    "Seshat (Whitehouse et al., Nature 2019, retracted 2021) · Beheim et al., Nature 2021",
    "Lin et al., Nature 2025 · Hackenburg et al., Science 2025 · full list: FACTS.md",
]


def setup(sc):
    return {}


def frame(ctx, t, sc, st, scale):
    paint_bg(ctx)
    a = fade(t, 0.5, 16.0, 1.2, 1.5)
    text(ctx, "Belief Weather", W / 2, 260, 84, INK, a, SANS_L, anchor="c", track=2)
    text(ctx, sc["screen"][0], W / 2, 350, 34, INK, a * smooth(ramp(t, 1.5, 2.5)), SANS_L, anchor="c")
    dot(ctx, W / 2 - 340, 430, 7, "#9FD4A3", a); text(ctx, "DATA", W / 2 - 320, 440, 28, "#9FD4A3", a, MONO)
    text(ctx, "real measurements", W / 2 - 240, 440, 28, MUTED, a, SANS_L)
    dot(ctx, W / 2 + 110, 430, 7, "#B9A6FF", a); text(ctx, "MODEL", W / 2 + 130, 440, 28, "#B9A6FF", a, MONO)
    text(ctx, "simulations and illustrations", W / 2 + 230, 440, 28, MUTED, a, SANS_L)
    text(ctx, "SOURCES", W / 2, 560, 28, MUTED, a, MONO, anchor="c", track=3)
    for i, s in enumerate(SOURCES):
        text(ctx, s, W / 2, 620 + i * 50, 28, "#C9CED8", a * smooth(ramp(t, 2.5 + 0.3 * i, 3.5 + 0.3 * i)), SANS_L, anchor="c")
    text(ctx, "Narration: ElevenLabs · everything else: code", W / 2, 980, 28, MUTED, a, SANS_L, anchor="c")
