"""Scene 4, the dimension that disappeared (DECADES).
A: every House member, Congress by Congress 1931-2025, in DW-NOMINATE space (real data). The vertical
   spread halves and the parties stop overlapping; then the camera tilts so the flattening is felt.
B: GSS belief network per decade (real data): items correlated with ideology spread like an oil spill."""
import json, math, os
import numpy as np
from lib.core import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T_A0, T_A1 = 5.5, 29.0          # Congress 72 -> 119
T_TILT0, T_TILT1 = 29.5, 33.0
T_B0, T_DEC0, T_DEC1 = 34.0, 38.5, 61.0
C0, C1 = 72, 119
LABELS = {"abany": "abortion", "grass": "marijuana", "cappun": "death penalty", "gunlaw": "gun permits",
          "natenvir": "environment $", "polviews": "IDEOLOGY", "trust": "trust others", "spkcom": "free speech"}


def setup(sc):
    v = np.load(os.path.join(ROOT, "data", "voteview_house.npz"))
    stats = {s["congress"]: s for s in json.load(open(os.path.join(ROOT, "data", "voteview_stats.json")))}
    by = {}
    for c in range(C0, C1 + 1):
        m = v["congress"] == c
        by[c] = dict(zip(v["icpsr"][m].tolist(), zip(v["d1"][m].tolist(), v["d2"][m].tolist())))
    net = json.load(open(os.path.join(ROOT, "data", "gss_network.json")))
    return dict(by=by, stats=stats, net=net)


def congress_at(t):
    return C0 + clamp((t - T_A0) / (T_A1 - T_A0)) * (C1 - C0)


def members(st, cf):
    """positions at fractional Congress cf: matched members glide, others fade."""
    c = int(cf); a = cf - c
    A = st["by"][c]; B = st["by"].get(min(c + 1, C1), A)
    xs, ys, al = [], [], []
    for k, (x, y) in A.items():
        if k in B:
            x2, y2 = B[k]; xs.append(lerp(x, x2, smooth(a))); ys.append(lerp(y, y2, smooth(a))); al.append(1.0)
        else:
            xs.append(x); ys.append(y); al.append(1 - smooth(a))
    for k, (x, y) in B.items():
        if k not in A:
            xs.append(x); ys.append(y); al.append(smooth(a))
    return np.array(xs), np.array(ys), np.array(al)


def part_a(ctx, t, sc, st, scale):
    cf = congress_at(t)
    x, y, al = members(st, cf)
    tilt = ease(t, T_TILT0, T_TILT1) * math.radians(68)
    out = 1 - ease(t, T_B0 - 1.2, T_B0 + 0.6)
    a0 = smooth(ramp(t, 1.2, 3.0)) * out
    cx, cy, sx, sy = 1130, 500, 500, 330
    yy = cy - y * sy * math.cos(tilt)
    xx = cx + x * sx
    cv = Canvas(scale)
    warp(cv, t, 0.0, 1.8, -1, n=1500, seed=4)
    cv.points(xx, yy, diverge(x / 0.6), 3.2 * al * a0, size=6.0)
    cv.blit(ctx, exposure=1.0, glow_amt=0.8)
    # unit circle + axes (tilt with the plane)
    ctx.save()
    ctx.translate(cx, cy); ctx.scale(sx, sy * max(math.cos(tilt), 0.02))
    ctx.arc(0, 0, 1, 0, 2 * math.pi); ctx.restore()
    ctx.set_source_rgba(*hexc(DIM, 0.8 * a0)); ctx.set_line_width(1.2); ctx.stroke()
    for gy in (-0.5, 0, 0.5):   # grid lines on the plane, so the tilt reads as a camera move
        line(ctx, cx - sx, cy - gy * sy * math.cos(tilt), cx + sx, cy - gy * sy * math.cos(tilt), DIM, a0 * (0.9 if gy == 0 else 0.5), 1)
    line(ctx, cx, cy - sy * math.cos(tilt), cx, cy + sy * math.cos(tilt), DIM, a0 * 0.7, 1)
    text(ctx, "← liberal        DIMENSION 1: ECONOMIC        conservative →", cx, cy - sy - 26, 28, MUTED, a0, SANS_L, anchor="c")
    ctx.save(); ctx.translate(cx - sx - 30, cy); ctx.rotate(-math.pi / 2)
    text(ctx, "DIMENSION 2: CROSS-CUTTING", 0, 0, 28, MUTED, a0 * (1 - smooth(tilt / 1.0)), SANS_L, anchor="c")
    ctx.restore()
    if tilt > 0.3:
        text(ctx, "camera tilt: same data, seen edge-on", cx, cy + 120, 28, MUTED, a0 * smooth(ramp(tilt, 0.3, 1.0)), SANS_L, anchor="c")
    # readouts
    c = int(round(cf)); s = st["stats"][c]
    year = 1789 + 2 * (c - 1)
    ra = a0
    text(ctx, f"{year}", 64, 150, 64, INK, ra, MONO)
    text(ctx, f"{c}th Congress · {s['n']} members", 64, 196, 28, MUTED, ra, SANS_L)
    # dim-2 spread sparkline
    px, py, pw, ph = 64, 260, 360, 120
    text(ctx, "vertical spread (SD, dim 2)", px, py, 28, MUTED, ra, SANS_L)
    vals = [st["stats"][k]["sd2"] for k in range(C0, c + 1)]
    ctx.set_source_rgba(*hexc(INK, 0.85 * ra)); ctx.set_line_width(2)
    for i, v_ in enumerate(vals):
        X = px + pw * i / (C1 - C0); Y = py + 20 + ph - (v_ - 0.2) / 0.45 * ph
        (ctx.move_to if i == 0 else ctx.line_to)(X, Y)
    ctx.stroke()
    text(ctx, f"{s['sd2']:.2f}", px + pw + 16, py + 20 + ph - (s['sd2'] - 0.2) / 0.45 * ph + 10, 30, INK, ra, MONO)
    text(ctx, "party overlap on dim 1", px, py + 200, 28, MUTED, ra, SANS_L)
    text(ctx, f"{s['overlap']:3d} members", px, py + 246, 36, CORAL if s["overlap"] == 0 else INK, ra, MONO)
    cite(ctx, sc["screen"][0], ra)


def robust(xy):
    xy = xy - np.median(xy, 0)
    r = np.hypot(xy[:, 0], xy[:, 1])
    s = np.percentile(r, 80) + 1e-9
    rn = r / s
    f = np.tanh(rn * 0.9) / 0.9 / np.maximum(rn, 1e-9)
    return xy / s * f[:, None] * 0.95


def part_b(ctx, t, sc, st, scale):
    net = st["net"]; items = net["items"]; decs = net["decades"]
    a = smooth(ramp(t, T_B0, T_B0 + 2.0)) * (1 - ease(t, 67.0, 70.0))
    if a <= 0: return
    f = clamp((t - T_DEC0) / (T_DEC1 - T_DEC0)) * (len(decs) - 1)
    i = int(min(f, len(decs) - 2)); k = smooth(clamp((f - i - 0.35) / 0.65))   # hold each decade, then glide
    D0, D1 = decs[i], decs[i + 1]
    xy = robust(np.array(D0["xy"])) * (1 - k) + robust(np.array(D1["xy"])) * k
    r = np.array(D0["r"]) * (1 - k) + np.array(D1["r"]) * k
    pol = np.array(D0["pol"]) * (1 - k) + np.array(D1["pol"]) * k
    cx, cy, R = W / 2 + 200, 500, 360
    X = cx + xy[:, 0] * R; Y = cy - xy[:, 1] * R * 0.85
    n = len(items)
    tied = np.abs(pol) > 0.15; tied[:2] = True
    # the oil spill: soft glow under items tied to ideology
    cv = Canvas(scale)
    cv.points(X[tied], Y[tied], diverge(np.sign(pol[tied]) * 0.8), 6.0 * a * np.minimum(1, np.abs(pol[tied]) * 3 + 0.2), size=26)
    cv.blit(ctx, exposure=0.9, glow_amt=1.6, glow_sigma=16)
    for p in range(n):
        for q in range(p + 1, n):
            w = abs(r[p, q])
            if w < 0.15: continue
            both = tied[p] and tied[q]
            line(ctx, X[p], Y[p], X[q], Y[q], diverge1(0.7 * np.sign(pol[p] + pol[q])) if both else hexc(MUTED),
                 a * min(0.9, (w - 0.1) * 2.2), 0.8 + 3 * w)
    for p in range(n):
        c = diverge1(np.clip(pol[p] * 3.0, -1, 1))
        rad = 7 + 26 * min(abs(pol[p]), 0.5)
        if p == 0: rad = 22
        dot(ctx, X[p], Y[p], rad, c, a)
        if items[p]["id"] in LABELS:
            lab = LABELS[items[p]["id"]]
            ctx.set_source_rgba(*hexc(BG, 0.65 * a)); font(ctx, 28, SANS_L); tw = ctx.text_extents(lab)[4]
            rounded(ctx, X[p] + rad + 4, Y[p] - 16, tw + 10, 36, 4); ctx.fill()
            text(ctx, lab, X[p] + rad + 9, Y[p] + 10, 28, INK, a * 0.9, SANS_L)
    ring(ctx, X[0], Y[0], 32, INK, a, 2)
    # readouts
    dd = D0 if k < 0.5 else D1
    text(ctx, f"{dd['decade']}s", 64, 150, 64, INK, a, MONO)
    text(ctx, "General Social Survey, 42 attitudes", 64, 196, 28, MUTED, a, SANS_L)
    nt = int(round(D0["n_tied_to_ideology"] * (1 - k) + D1["n_tied_to_ideology"] * k))
    text(ctx, "attitudes tied to ideology", 64, 270, 28, MUTED, a, SANS_L)
    text(ctx, "(|r| > 0.15)", 64, 304, 28, MUTED, a, SANS_L)
    text(ctx, f"{nt:2d} / 40", 64, 356, 44, CORAL if nt > 20 else INK, a, MONO)
    for j in range(40):
        dot(ctx, 70 + (j % 10) * 26, 400 + (j // 10) * 26, 8, CORAL if j < nt else DIM, a)
    hist = [d["n_tied_to_ideology"] for d in decs]
    text(ctx, "  ".join(f"’{str(d['decade'])[2:]}:{h}" for d, h in zip(decs, hist)), 64, 540, 28, MUTED, a * 0.9, MONO)
    text(ctx, "colour: correlation with ideology (blue = liberal, coral = conservative)", 64, 1000 - 360 + 60, 28, MUTED, a * 0.0, SANS_L)
    cite(ctx, sc["screen"][1], a)


def frame(ctx, t, sc, st, scale):
    if t < T_B0 + 0.7:
        part_a(ctx, t, sc, st, scale)
    else:
        paint_bg(ctx)
    if t > T_B0 - 0.1:
        part_b(ctx, t, sc, st, scale)
    clock(ctx, t, "DECADES", counter=None, prev_unit="YEARS", switch=(0.3, 1.5))
    if t < T_B0:
        tag(ctx, "DATA", "ROLL-CALL RECORD", "Voteview DW-NOMINATE", alpha=fade(t, 0.8, T_B0, 0.6, 0.5))
    else:
        tag(ctx, "DATA", "SURVEY", "repeated cross-sections, n ≈ 11–15k per decade", alpha=fade(t, T_B0, 70, 0.6, 0.6))
    captions(ctx, sc, t)
    if t > 67.5:
        cv = Canvas(scale); warp(cv, t, 67.5, 70.0, -1, n=1500, seed=44)
        # warp is drawn over a transparent layer: approximate by a light additive pass
