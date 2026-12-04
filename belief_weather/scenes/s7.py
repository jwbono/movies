"""Scene 7, a new force (NOW). Present-day cloud; a gold node (the only gold in the film) wires filaments
to many points at once. Effect sizes from the 2025 experiments as vectors; persistence as what remains.
Hackenburg et al.'s two findings as direction-only schematics. Then the open question: one coupling,
two possible outcomes (damped vs synchronized), both drawn as models."""
import math
import numpy as np
from lib.core import *

T_NODE, T_FIL, T_VEC, T_PERS, T_HACK, T_END0, T_Q, T_OUT = 3.0, 5.0, 14.0, 22.0, 30.0, 43.0, 53.0, 61.5
GX, GY = W / 2, H / 2 + 20


def setup(sc):
    rng = np.random.default_rng(77)
    n = 6000
    b = np.c_[rng.normal(0, 0.55, n), rng.normal(0, 0.33, n)]
    lobe = rng.random(n) < 0.5
    b[:, 0] += np.where(lobe, -0.35, 0.35)
    return dict(b=b, ph=rng.uniform(0, 6.28, n), fil=rng.permutation(n), sp=rng.uniform(0.5, 1.5, n))


def cloud_xy(st, t, cx, cy, s, mode=None, k=0.0):
    b = st["b"]
    x = b[:, 0] + 0.03 * np.sin(t * 0.7 * st["sp"] + st["ph"])
    y = b[:, 1] + 0.03 * np.cos(t * 0.6 * st["sp"] + st["ph"])
    if mode == "damp":
        x = x * (1 - 0.75 * k); y = y * (1 - 0.35 * k)
    elif mode == "sync":
        x = x * (1 - 0.3 * k) + k * 0.55 * math.sin(t * 1.6)
    return cx + x * s, cy - y * s, x


def arrow(ctx, x0, y, length, col, a, w=6):
    if a <= 0 or length <= 0: return
    line(ctx, x0, y, x0 + length, y, col, a, w)
    ctx.set_source_rgba(*hexc(col, a)); ctx.move_to(x0 + length + 14, y); ctx.line_to(x0 + length - 4, y - 11)
    ctx.line_to(x0 + length - 4, y + 11); ctx.close_path(); ctx.fill()


def frame(ctx, t, sc, st, scale):
    cv = Canvas(scale)
    warp(cv, t, 0.0, 1.8, +1, n=1500, seed=7)
    end = ease(t, T_END0, T_END0 + 2.0)
    main = smooth(ramp(t, 0.6, 2.4)) * (1 - end)
    shift = ease(t, T_VEC - 1.0, T_VEC + 1.0) * (1 - ease(t, T_END0 - 1.5, T_END0))
    cx = lerp(GX, 560, shift); s = lerp(560, 380, shift)
    if main > 0:
        X, Y, xv = cloud_xy(st, t, cx, GY, s)
        cv.points(X, Y, diverge(xv / 0.9), 1.3 * main, size=2.2)
    # final: one coupling, two outcomes
    if end > 0:
        for side, mode in ((0, "damp"), (1, "sync")):
            ccx = 520 + side * 880
            k = ease(t, T_END0 + 2.5, T_END0 + 8.0)
            X, Y, xv = cloud_xy(st, t, ccx, 520, 300, mode, k)
            cv.points(X, Y, diverge(xv / 0.9), 1.1 * end, size=2.0)
    cv.blit(ctx, glow_amt=0.6)
    gx = cx
    na = smooth(ramp(t, T_NODE, T_NODE + 1.2)) * (1 - end)
    if main > 0:
        X, Y, _ = cloud_xy(st, t, cx, GY, s)
        nf = int(clamp((t - T_FIL) / 6.0) ** 2 * 900)
        idx = st["fil"][:nf]
        ctx.set_line_width(0.7)
        for j, i in enumerate(idx):
            ph = (t * 0.8 + j * 0.013) % 1.0
            ctx.set_source_rgba(*hexc(GOLD, 0.10 * na * (0.5 + 0.5 * math.sin(6.28 * ph))))
            ctx.move_to(gx, GY); ctx.line_to(X[i], Y[i]); ctx.stroke()
        if na > 0:
            glow(ctx, gx, GY, 60, GOLD, 0.5 * na); dot(ctx, gx, GY, 9, GOLD, na)
        if nf > 0:
            text(ctx, "one system, many conversations at once", gx, GY - s * 0.62 - 10, 28, GOLD, na * fade(t, T_FIL, T_VEC - 1.0, 1.0, 0.8), SANS_L, anchor="c")
    if end > 0:
        for side, (lab, sub) in enumerate((("DAMPED", "coupling pulls everyone toward the middle"),
                                           ("SYNCHRONIZED", "coupling makes everyone swing together"))):
            ccx = 520 + side * 880
            glow(ctx, ccx, 520 - 250, 40, GOLD, 0.4 * end); dot(ctx, ccx, 520 - 250, 7, GOLD, end)
            text(ctx, lab, ccx, 205, 34, INK, end, MONO, anchor="c", track=3)
            text(ctx, sub, ccx, 820, 28, MUTED, end, SANS_L, anchor="c")
        qa = smooth(ramp(t, T_Q, T_Q + 1.5))
        text(ctx, "more stable, or more turbulent?", W / 2, 110, 46, INK, qa * (1 - ease(t, T_OUT, 64)), SANS_L, anchor="c")
    # evidence: effect vectors
    va = smooth(ramp(t, T_VEC, T_VEC + 1.0)) * (1 - ease(t, T_HACK - 1.0, T_HACK))
    if va > 0:
        x0, y0, unit = 1040, 300, 62
        text(ctx, "shift after one conversation (points, 100-pt scale)", x0, y0 - 60, 28, MUTED, va, SANS_L)
        line(ctx, x0, y0 - 30, x0, y0 + 330, DIM, va, 1.5)
        for v in (0, 5, 10):
            text(ctx, str(v), x0 + v * unit, y0 + 370, 28, MUTED, va, MONO, anchor="c")
        pers = ease(t, T_PERS + 1.0, T_PERS + 3.0)
        rows = [("political ads (2016/20)", 3.9 / 4, MUTED, 0.0), ("U.S. 2024", 3.9, GOLD, 0.5),
                ("Canada 2025", 10.0, GOLD, 1.0), ("Poland 2025", 10.0, GOLD, 1.5)]
        for j, (lab, v, col, dl) in enumerate(rows):
            yy = y0 + 30 + j * 82
            k = ease(t, T_VEC + 1.0 + dl, T_VEC + 2.2 + dl)
            text(ctx, lab, x0 - 20, yy + 10, 28, INK if col == GOLD else MUTED, va * k, SANS_L, anchor="r")
            if j == 1 and pers > 0:   # persistence: about a third remains after a month
                arrow(ctx, x0, yy, v * unit * k, MUTED, va * 0.35 * pers, 6)
                arrow(ctx, x0, yy, v * unit * lerp(1.0, 0.36, pers), GOLD, va, 6)
                text(ctx, "one month later", x0 + v * unit * 0.36 + 30, yy + 10, 28, GOLD, va * pers, SANS_L)
            else:
                arrow(ctx, x0, yy, v * unit * k, col, va * (1 - 0.6 * pers * (j > 1)), 6)
        text(ctx, sc["screen"][1], x0, y0 + 430, 28, MUTED, va * (1 - pers), SANS_L)
        text(ctx, sc["screen"][2], x0, y0 + 430, 28, GOLD, va * pers, SANS_L)
        cite(ctx, sc["screen"][0], va)
    # evidence: Hackenburg et al., direction-only schematics
    ha = smooth(ramp(t, T_HACK, T_HACK + 1.0)) * (1 - ease(t, T_END0 - 1.5, T_END0))
    if ha > 0:
        text(ctx, "76,977 people · 19 models · 707 issues", 1040, 230, 32, INK, ha, MONO)
        for j, (xl, yl, up, dl) in enumerate((("information density →", "persuasion", True, 0.0),
                                              ("persuasiveness →", "accuracy", False, 3.0))):
            k = smooth(ramp(t, T_HACK + 1.5 + dl, T_HACK + 3.5 + dl))
            px, py, pw, ph = 1040 + j * 420, 330, 320, 260
            line(ctx, px, py + ph, px + pw, py + ph, MUTED, ha * k, 1.5); line(ctx, px, py, px, py + ph, MUTED, ha * k, 1.5)
            text(ctx, xl, px + pw, py + ph + 40, 28, MUTED, ha * k, SANS_L, anchor="r")
            text(ctx, yl, px, py - 16, 28, MUTED, ha * k, SANS_L)
            y_a, y_b = (py + ph - 30, py + 30) if up else (py + 30, py + ph - 30)
            d = smooth(ramp(t, T_HACK + 2.0 + dl, T_HACK + 4.0 + dl))
            line(ctx, px + 20, y_a, px + 20 + (pw - 40) * d, lerp(y_a, y_b, d), GOLD if up else CORAL, ha, 4)
        text(ctx, "direction only: schematic, not the fitted estimates", 1040, 690, 28, MUTED, ha, SANS_L)
        text(ctx, "most persuasive: more information, not psychological tricks", 1040, 740, 28, INK, ha * smooth(ramp(t, T_HACK + 2.5, T_HACK + 3.5)), SANS_L)
        cite(ctx, sc["screen"][3], ha)
    clock(ctx, t, "NOW", counter="2026", prev_unit="MILLENNIA", switch=(0.3, 1.6))
    if va > 0.05 or ha > 0.05:
        tag(ctx, "DATA", "EXPERIMENT", "effect sizes as reported", alpha=max(va, ha))
    else:
        tag(ctx, "MODEL", "COUPLING", "illustration: one node linked to many", alpha=fade(t, 0.8, 64, 0.6, 1.5))
    captions(ctx, sc, t)
    fade_black(ctx, ease(t, T_OUT + 0.5, 64.0))
