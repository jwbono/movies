"""Scene 2, between heads (WEEKS).
A: ten groups of 20 hold a convention; committed minorities of 10-35% push a new one; a cliff at ~25%.
B: two-layer points (core = private, ring = public). Most dissent privately; one spark; prairie fire."""
import json, math, os
import numpy as np
from lib.core import *
from lib.sims import CACHE

T_IN, T_MIN, T_R0, T_R1, T_CHART, T_CHART_OFF = 2.0, 9.0, 11.5, 25.5, 25.5, 36.0
T_B, T_SPARK, STEP_S, T_NOBODY = 36.5, 48.0, 0.1, 57.5


def setup(sc):
    ng = json.load(open(os.path.join(CACHE, "s2_naming.json")))
    k = np.load(os.path.join(CACHE, "s2_kuran.npz"))
    gxy = []
    for g in range(10):
        r, c = divmod(g, 5)
        gxy.append((330 + c * 315, 330 + r * 330))
    ang = np.linspace(0, 2 * np.pi, 20, endpoint=False) - np.pi / 2
    return dict(ng=ng, gxy=gxy, ang=ang, xy=k["xy"], private=k["private"], flip=k["flip_step"], spark=int(k["spark"]))


def part_a(ctx, t, sc, st):
    ng = st["ng"]
    R = ng["rounds"]
    shrink = ease(t, T_CHART, T_CHART + 1.6)
    out = 1 - ease(t, T_CHART_OFF - 1.0, T_CHART_OFF)
    rnd = clamp((t - T_R0) / (T_R1 - T_R0)) * R
    ri = int(rnd)
    for g, grp in enumerate(ng["groups"]):
        gx, gy = st["gxy"][g]
        # groups shrink into a strip at the top when the chart arrives
        sx = lerp(gx, 330 + g * 140, shrink); sy = lerp(gy, 200, shrink); sc_ = lerp(1.0, 0.4, shrink)
        ga = smooth(ramp(t, T_IN + g * 0.25, T_IN + 1.0 + g * 0.25)) * out
        if ga <= 0: continue
        hist = grp["hist"]; kmin = grp["k"]
        say = hist[min(ri, len(hist) - 1)]
        for i in range(20):
            x = sx + math.cos(st["ang"][i]) * 92 * sc_; y = sy + math.sin(st["ang"][i]) * 92 * sc_
            committed = i < kmin
            vis = 1.0 if not committed else smooth(ramp(t, T_MIN + g * 0.12, T_MIN + 0.6 + g * 0.12))
            if committed and vis <= 0: continue
            v = 0.95 if say[i] == 1 else -0.95
            if t < T_MIN + 0.6 and not committed: v = -0.95
            c = diverge1(v)
            dot(ctx, x, y, 11 * sc_, c, ga * vis)
            if committed:
                ring(ctx, x, y, 17 * sc_, INK, 0.8 * ga * vis, 1.6)
        pct = f"{round(100 * grp['frac'])}%"
        text(ctx, pct, sx, sy + 12 * sc_ ** 0.3, 34 if shrink < 0.5 else 28, INK, ga * smooth(ramp(t, T_MIN, T_MIN + 1)), MONO, anchor="c")
    # legend
    la = fade(t, T_MIN, T_CHART, 0.6, 0.8)
    dot(ctx, 90, 110, 10, diverge1(-0.95), la); text(ctx, "old convention", 112, 120, 28, MUTED, la, SANS_L)
    dot(ctx, 340, 110, 10, diverge1(0.95), la); text(ctx, "new convention", 362, 120, 28, MUTED, la, SANS_L)
    ring(ctx, 620, 110, 15, INK, la, 1.6); text(ctx, "committed minority", 646, 120, 28, MUTED, la, SANS_L)
    text(ctx, f"round {min(ri, R)} of {R}", W / 2, 520, 28, MUTED, fade(t, T_R0, T_CHART, 0.4, 0.6), MONO, anchor="c")
    # dose-response chart
    ca = smooth(ramp(t, T_CHART + 0.8, T_CHART + 2.0)) * out
    if ca > 0:
        x0, y0, cw, ch = 420, 330, 1080, 440
        line(ctx, x0, y0 + ch, x0 + cw, y0 + ch, MUTED, ca, 1.5)
        line(ctx, x0, y0, x0, y0 + ch, MUTED, ca, 1.5)
        for f in (0, 0.1, 0.2, 0.3, 0.4):
            xx = x0 + cw * f / 0.4
            text(ctx, f"{int(f * 100)}%", xx, y0 + ch + 44, 28, MUTED, ca, MONO, anchor="c")
        text(ctx, "size of committed minority", x0 + cw / 2, y0 + ch + 92, 28, MUTED, ca, SANS_L, anchor="c")
        text(ctx, "100%", x0 - 16, y0 + 10, 28, MUTED, ca, MONO, anchor="r")
        text(ctx, "0%", x0 - 16, y0 + ch + 8, 28, MUTED, ca, MONO, anchor="r")
        text(ctx, "group adopts new convention", x0 + 18, y0 - 22, 28, MUTED, ca, SANS_L)
        # experiment's reported threshold band
        bx = x0 + cw * 0.25 / 0.4
        ba = ca * smooth(ramp(t, T_CHART + 3.0, T_CHART + 4.0))
        ctx.set_source_rgba(*hexc(CORAL, 0.10 * ba)); ctx.rectangle(bx - 6, y0, 12, ch); ctx.fill()
        line(ctx, bx, y0, bx, y0 + ch, CORAL, ba, 2, dash=[6, 6])
        text(ctx, "experiment: tipping at ≈ 25%", bx + 300, y0 + ch - 150, 32, CORAL, ba, SANS)
        text(ctx, sc["screen"][1], bx + 300, y0 + ch - 106, 28, INK, ba * 0.9, SANS_L)
        # model curve, drawn left to right
        cur = ng["curve"]; draw = smooth(ramp(t, T_CHART + 1.0, T_CHART + 3.0))
        pts = [(x0 + cw * c["frac"] / 0.4, y0 + ch - ch * c["adopt"]) for c in cur]
        ctx.set_source_rgba(*hexc(INK, 0.85 * ca)); ctx.set_line_width(3)
        n = max(2, int(len(pts) * draw))
        ctx.move_to(*pts[0])
        for p in pts[1:n]: ctx.line_to(*p)
        ctx.stroke()
        for grp in ng["groups"]:
            px = x0 + cw * grp["frac"] / 0.4; py = y0 + ch - ch * grp["final_mean"]
            dot(ctx, px, py, 8, diverge1(0.95 * (2 * grp["final_mean"] - 1)), ca * draw)
        text(ctx, "curve + dots: naming-game model (20 agents, memory 12)", x0 + cw, y0 + ch - 40, 28, MUTED, ca * draw, SANS_L, anchor="r")


def part_b(ctx, t, sc, st, scale):
    a = smooth(ramp(t, T_B, T_B + 1.5))
    pull = ease(t, 71.5, 75.0)
    xy, private, flip = st["xy"], st["private"], st["flip"]
    zoom = lerp(1.0, 0.45, pull)
    X = W / 2 + xy[:, 0] * 560 * zoom; Y = H / 2 + 10 - xy[:, 1] * 560 * zoom
    tf = (t - T_SPARK) / STEP_S
    pub = (flip >= 0) & (flip <= tf)
    r = lerp(5.0, 2.6, pull)
    blue, coral = diverge1(-0.9), diverge1(0.9)
    for i in range(len(X)):
        pc = coral if private[i] else blue
        if pub[i]:
            k = clamp((tf - flip[i]) / 3.0)
            qc = tuple(lerp(b, c, k) for b, c in zip(blue, coral))
        else:
            qc = blue
        two_layer(ctx, X[i], Y[i], r, pc, qc, a, t, i)
    # spark
    if T_SPARK - 0.5 <= t <= T_SPARK + 1.6:
        i = st["spark"]; dt = t - T_SPARK
        if dt > 0: ring(ctx, X[i], Y[i], 10 + 120 * dt, INK, max(0, 1 - dt / 1.6), 2.5)
    # legend
    la = fade(t, T_B + 1.0, T_NOBODY, 0.8, 0.6)
    two_layer(ctx, 96, 112, 9, coral, blue, la, t, 0)
    text(ctx, "core = what they think   ring = what they say", 126, 122, 30, INK, la, SANS_L)
    share = pub[private].mean()
    text(ctx, f"saying it out loud: {100 * share:4.0f}% of dissenters", 64, 176, 28, MUTED, la, MONO)
    na = fade(t, T_NOBODY, T_NOBODY + 8.0, 0.8, 1.2)
    text(ctx, "Nobody saw it coming.", W / 2, 150, 56, INK, na, SANS_L, anchor="c")


def frame(ctx, t, sc, st, scale):
    cv = Canvas(scale)
    warp(cv, t, 0.0, 1.8, -1, n=1500, seed=2)
    cv.blit(ctx, glow_amt=0.5)
    if t < T_CHART_OFF + 0.1:
        part_a(ctx, t, sc, st)
    if t > T_B - 0.1:
        part_b(ctx, t, sc, st, scale)
    clock(ctx, t, "WEEKS", counter=f"T + {t * 0.25:04.1f} wk", prev_unit="HOURS", switch=(0.3, 1.5))
    if t < T_B:
        tag(ctx, "DATA", "EXPERIMENT", "result: Centola et al. 2018 · dots: model", alpha=fade(t, 1.0, T_B, 0.6, 0.5))
        cite(ctx, sc["screen"][0], fade(t, 4.0, T_CHART + 9, 1.0, 1.0))
    else:
        tag(ctx, "MODEL", "THRESHOLD CASCADE", "after Kuran 1989", alpha=fade(t, T_B, 75.0, 0.6, 0.5))
        cite(ctx, sc["screen"][3], fade(t, T_B + 4, 70.0, 1.0, 1.0))
    captions(ctx, sc, t)
