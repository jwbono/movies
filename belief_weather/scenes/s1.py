"""Scene 1, inside one head (HOURS): the point opens into an 8-belief Ising network. Relax, shock (one
belief flipped against its neighbours: energy spikes), frozen at low attention, heated, resettled."""
import json, math, os
import numpy as np
from lib.core import *
from lib.sims import CACHE

CX, CY = W / 2 + 120, H / 2 - 10


def setup(sc):
    d = json.load(open(os.path.join(CACHE, "s1_ising.json")))
    ang = np.radians([200, 150, 105, 245, 20, 335, 290, 65])
    rad = np.array([250, 300, 230, 300, 250, 300, 230, 300]) * 0.95
    xy = np.c_[CX + np.cos(ang) * rad * 1.15, CY - np.sin(ang) * rad * 0.95]
    # cluster A on the left, B on the right
    order = [0, 1, 2, 3]
    return dict(d=d, xy=xy, J=np.array(d["J"]))


def state_at(d, t):
    f = int(clamp(t * d["fps"], 0, len(d["states"]) - 1))
    return np.array(d["states"][f]), d["energy"][f], d["T"][f], f


def frame(ctx, t, sc, st, scale):
    d, xy, J = st["d"], st["xy"], st["J"]
    s, E, T, f = state_at(d, t)
    open_k = ease(t, 0.6, 4.5)               # the point opens into the network
    close_k = ease(t, 56.5, 60.0)             # pull back out (into Scene 2)
    k = open_k * (1 - close_k)
    cv = Canvas(scale)
    warp(cv, t, 0.0, 1.6, +1, n=1800, seed=1)
    # far field: other people appear as we pull back
    if close_k > 0:
        rng = np.random.default_rng(4)
        n = 900
        px = rng.normal(0, 1, n) * 520; py = rng.normal(0, 1, n) * 300
        z = lerp(4.0, 1.0, close_k)
        cv.points(CX + px * z * 0.5 + (W / 2 - CX) * close_k, CY + py * z * 0.5, diverge(px / 900), 3.0 * close_k, size=3.0)
    cv.blit(ctx, exposure=1.0, glow_amt=0.6)
    # node positions scale from the centre point
    P = np.c_[CX + (xy[:, 0] - CX) * k, CY + (xy[:, 1] - CY) * k]
    if k > 0.01:
        # edges
        for i, j, w in d["edges"]:
            sat = J[i, j] * s[i] * s[j] > 0
            x0, y0 = P[i]; x1, y1 = P[j]
            a = 0.85 * k
            if sat:
                col = "#5A6372"; wd = 1.5 + 3.0 * abs(w)
            else:
                col = RED; wd = 2.0 + 3.5 * abs(w)
                glow(ctx, (x0 + x1) / 2, (y0 + y1) / 2, 70, RED, 0.5 * k * (0.75 + 0.25 * math.sin(t * 9)))
            line(ctx, x0, y0, x1, y1, col, a, wd, dash=None if w > 0 else [10, 8])
        # nodes
        for i in range(8):
            x, y = P[i]
            c = diverge1(0.95 * s[i])
            glow(ctx, x, y, 90 * k, c, 0.55)
            dot(ctx, x, y, 34 * k, c, 0.95)
            ring(ctx, x, y, 40 * k, INK, 0.25 * k, 1.2)
            if k > 0.85:
                text(ctx, "+1" if s[i] > 0 else "−1", x, y + 11, 30, BG, smooth(ramp(k, 0.85, 1.0)), MONO, anchor="c")
        # flip pulses
        for (ff, node, kind) in d["flips"]:
            dt = t - ff / d["fps"]
            if 0 <= dt < 0.9:
                x, y = P[node]
                ring(ctx, x, y, 40 + 70 * dt, CORAL if kind == "shock" else INK, (1 - dt / 0.9) * 0.8 * k, 2.0)
    # ------------------------------------------------ readouts
    ua = fade(t, 5.0, 56.0, 1.0, 1.0)
    if ua > 0:
        x0, y0 = 64, 210
        panel(ctx, x0, y0, 470, 470, ua)
        text(ctx, "DISSONANCE (ENERGY)", x0 + 26, y0 + 52, 28, MUTED, ua, MONO, track=1)
        hot = E > -6
        text(ctx, f"{E:+.1f}", x0 + 26, y0 + 130, 72, RED if hot else INK, ua, MONO)
        # sparkline of energy so far
        es = d["energy"][: f + 1]
        if len(es) > 2:
            n = len(d["energy"])
            ctx.set_line_width(2.0)
            for i0 in range(0, len(es) - 1, 3):
                xa = x0 + 26 + 418 * i0 / n; xb = x0 + 26 + 418 * min(i0 + 3, len(es) - 1) / n
                ya = y0 + 250 - (es[i0] + 10) * 9; yb = y0 + 250 - (es[min(i0 + 3, len(es) - 1)] + 10) * 9
                ctx.set_source_rgba(*hexc(RED if es[i0] > -6 else INK, 0.8 * ua))
                ctx.move_to(xa, ya); ctx.line_to(xb, yb); ctx.stroke()
        text(ctx, "low = consistent", x0 + 26, y0 + 300, 28, MUTED, ua * 0.9, SANS_L)
        # attention / temperature slider
        text(ctx, "ATTENTION ≈ TEMPERATURE", x0 + 26, y0 + 365, 28, MUTED, ua, MONO, track=1)
        sx0, sx1, sy = x0 + 26, x0 + 444, y0 + 415
        line(ctx, sx0, sy, sx1, sy, DIM, ua, 6)
        kx = sx0 + (sx1 - sx0) * clamp(T / 2.0)
        line(ctx, sx0, sy, kx, sy, CORAL if T > 1 else INK, ua * 0.9, 6)
        dot(ctx, kx, sy, 13, INK, ua)
        state = "FLUID" if T > 1.0 else ("FROZEN" if T < 0.1 else "SETTLING")
        text(ctx, state, sx1, sy + 50, 28, CORAL if T > 1 else MUTED, ua, MONO, anchor="r")
    # beat annotations
    text(ctx, "one belief flips against its neighbours", CX, 128, 32, RED, fade(t, 21.0, 27.0, 0.4, 0.8), SANS_L, anchor="c")
    text(ctx, "low attention: the contradiction stays put", CX, 128, 32, MUTED, fade(t, 27.0, 33.0, 0.6, 0.8), SANS_L, anchor="c")
    text(ctx, "attention up: the network heats and moves", CX, 128, 32, CORAL, fade(t, 34.0, 42.0, 0.6, 0.8), SANS_L, anchor="c")
    text(ctx, "cooled again, somewhere new", CX, 128, 32, INK, fade(t, 47.0, 55.5, 0.8, 0.8), SANS_L, anchor="c")
    clock(ctx, t, "HOURS", counter=f"T + {t * 0.12:04.1f} h", prev_unit="—", switch=(0.5, 1.6), alpha=fade(t, 0, 60, 0.6, 0.5))
    tag(ctx, "MODEL", "THEORY", "tested on 2 large surveys", alpha=fade(t, 1.0, 59.6, 0.8, 0.6))
    cite(ctx, sc["screen"][0], fade(t, 6.0, 20.0, 1.0, 1.0))
    captions(ctx, sc, t)
