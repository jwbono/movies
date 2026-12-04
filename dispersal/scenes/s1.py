"""Scene 1 — Silence. California dark; the 1924 dot fades; the HUD year spins to 2011."""
from lib.core import *
from lib import wolfdata as WD


def setup(sc):
    return {"c0": Cam(-119.6, 37.35, 1.12), "c1": Cam(-119.9, 37.6, 1.02)}


def frame(ctx, t, sc, st, q):
    b = sc["beats"]
    cam = cam_lerp(st["c0"], st["c1"], smooth(t / sc["duration"]))
    a_map = smooth(ramp(t, 0.5, 4.0))
    draw_terrain(ctx, cam, ("west",), a_map, q)
    draw_states(ctx, cam, 0.35 * a_map, names=["Oregon", "Nevada", "Arizona", "Baja California"], color="#3A4452")
    draw_states(ctx, cam, 0.9 * a_map, names=["California"], color="#6B7686", width=1.8)
    # 1924: a single ember dot, fading out
    x, y = cam.xy(*WD.LAST_1924)
    a = smooth(ramp(t, b["dot_on"], b["dot_on"] + 1.2)) * (1 - smooth(ramp(t, b["dot_off"] - 2.5, b["dot_off"])))
    flick = 1 - 0.25 * smooth(ramp(t, b["dot_off"] - 3.0, b["dot_off"])) * (0.5 + 0.5 * math.sin(t * 23))
    glow_dot(ctx, x, y, 7, alpha=a * flick)
    label(ctx, "1924", x + 26, y - 6, a, 34, EMBER, face=MONO)
    label(ctx, "Last known wild wolf in California", x + 26, y + 30, a * 0.95, 28, INK, face=SANS_L)
    label(ctx, "Lassen County", x + 26, y + 64, a * 0.9, 28, MUTED, face=SANS_L)
    # HUD year spins forward; the map stays empty
    s = ease(t, b["spin0"], b["spin1"])
    year = int(round(lerp(1924, 2011, s)))
    ha = smooth(ramp(t, 4.0, 6.0))
    hud(ctx, [("ID", "—"), ("YEAR", str(year)), ("WOLVES", "0")], ha)
    # state name, quiet
    cx, cy = cam.xy(-121.2, 36.4)
    text(ctx, "C A L I F O R N I A", cx, cy, 30, MUTED, a_map * 0.55, SANS_L, anchor="c")
    vignette(ctx)
    draw_captions(ctx, sc["captions"], t)
    fade_black(ctx, 1 - smooth(ramp(t, 0, 1.5)))
