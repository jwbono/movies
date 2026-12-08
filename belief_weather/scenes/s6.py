"""Scene 6, big history (MILLENNIA). Seshat NGA-centuries on a 10,000-year timeline, sized by social
complexity. Then P(moralizing gods | complexity) fitted two ways from the same cached data: unknowns
coded as 'absent' (the 2019 analysis) vs unknowns left unknown. The curve moves; RETRACTED 2021."""
import json, math, os
import numpy as np
from lib.core import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T_TL, T_Q0, T_Q1, T_FIT, T_UNK, T_FLIP, T_STAMP = 3.5, 9.0, 19.5, 20.0, 25.5, 32.5, 37.5


def setup(sc):
    d = json.load(open(os.path.join(ROOT, "data", "seshat.json")))
    rows = d["rows"]
    ngas = d["ngas"]
    rng = np.random.default_rng(6)
    jit = rng.uniform(-0.035, 0.035, len(rows))
    return dict(d=d, rows=rows, row_of={n: i for i, n in enumerate(ngas)}, jit=jit)


def frame(ctx, t, sc, st, scale):
    d, rows = st["d"], st["rows"]
    cv = Canvas(scale)
    # pull back: the present-day cloud collapses to a single pixel
    k = ease(t, 0.0, 3.2)
    if k < 1:
        rng = np.random.default_rng(9); n = 3000
        b = np.c_[rng.normal(0, 0.5, n), rng.normal(0, 0.3, n)]
        z = (1 - k) ** 2.2
        cv.points(W / 2 + b[:, 0] * 800 * z, H / 2 - b[:, 1] * 800 * z, diverge(b[:, 0]), 1.6 * (1 - 0.3 * k), size=2)
    cv.blit(ctx, glow_amt=0.7)
    # timeline -> shrinks into a band at the top when the fit arrives
    tl = smooth(ramp(t, T_TL - 0.5, T_TL + 1.5))
    band = ease(t, T_FIT, T_FIT + 2.0)
    unk_k = ease(t, T_FLIP, T_FLIP + 2.5)
    pulse = fade(t, T_UNK, T_FLIP + 1.0, 0.5, 0.5)
    if tl > 0:
        x0, x1 = 170, 1680
        ytop, ybot = lerp(220, 210, band), lerp(770, 360, band)
        def TX(yr): return x0 + (x1 - x0) * (yr + 10000) / 12000
        n_ng = len(d["ngas"])
        for yr in (-10000, -8000, -6000, -4000, -2000, 0, 2000):
            xx = TX(yr)
            line(ctx, xx, ytop - 10, xx, ybot + 6, DIM, tl * 0.5, 1)
            lab = f"{-yr:,} BCE" if yr < 0 else ("1 CE" if yr == 0 else f"{yr} CE")
            if band < 0.5 or yr in (-10000, -6000, -2000, 2000):
                text(ctx, lab, xx, ybot + 40, 28, MUTED, tl, MONO, anchor="c")
        reveal = smooth(ramp(t, T_TL, T_TL + 5.0))
        tmax = -10000 + 12000 * reveal
        for i, r in enumerate(rows):
            if r["t"] > tmax: continue
            xx = TX(r["t"]); yy = ytop + (ybot - ytop) * (st["row_of"][r["nga"]] + 0.5) / n_ng
            rad = (2.0 + 9.0 * r["sc"]) * lerp(1.0, 0.55, band)
            s = r["s"]
            if s == 1:
                dot(ctx, xx, yy, rad, INK, tl * 0.95)
            elif s == 0:
                dot(ctx, xx, yy, rad, "#5A616D", tl * 0.9)
            else:   # coded absent in the analysis, 'unknown' in the source
                solid = 1 - unk_k
                if solid > 0: dot(ctx, xx, yy, rad, "#5A616D", tl * 0.9 * solid)
                ring(ctx, xx, yy, rad, CORAL if pulse > 0 else "#8A919C", tl * max(unk_k, pulse * (0.6 + 0.4 * math.sin(t * 8))), 1.6)
        la = tl * (1 - band)
        dot(ctx, 180, 120, 9, INK, la); text(ctx, "moralizing gods present", 200, 130, 28, MUTED, la, SANS_L)
        dot(ctx, 540, 120, 9, "#5A616D", la); text(ctx, "coded absent", 560, 130, 28, MUTED, la, SANS_L)
        text(ctx, "size = social complexity · rows = 30 world regions", 780, 130, 28, MUTED, la, SANS_L)
    # the question
    qa = fade(t, T_Q0, T_Q1, 1.0, 1.0)
    if qa > 0:
        ctx.set_source_rgba(*hexc(BG, 0.7 * qa)); ctx.rectangle(0, 400, W, 190); ctx.fill()
        text(ctx, "Did belief in moralizing gods make big societies possible,", W / 2, 478, 46, INK, qa, SANS_L, anchor="c")
        text(ctx, "or did big societies produce the gods?", W / 2, 540, 46, INK, qa, SANS_L, anchor="c")
    # the fit
    fa = smooth(ramp(t, T_FIT + 1.0, T_FIT + 2.5))
    if fa > 0:
        fit(ctx, t, st, fa, unk_k, pulse)
    # retraction stamp
    sa = smooth(ramp(t, T_STAMP, T_STAMP + 0.5))
    if sa > 0:
        ctx.save(); ctx.translate(1450, 730); ctx.rotate(-0.08)
        sc_ = lerp(1.25, 1.0, smooth(ramp(t, T_STAMP, T_STAMP + 0.4)))
        ctx.scale(sc_, sc_)
        font(ctx, 54, MONO); s_ = sc["screen"][2]; tw = ctx.text_extents(s_)[4]
        ctx.set_source_rgba(*hexc(CORAL, 0.9 * sa)); ctx.set_line_width(2); rounded(ctx, -tw / 2 - 26, -58, tw + 52, 82, 6); ctx.stroke()
        text(ctx, s_, 0, 0, 54, CORAL, sa, MONO, anchor="c", track=2)
        ctx.restore()
        text(ctx, "Whitehouse et al. 2019 · three co-authors disagree with the retraction", 1450, 830, 28, MUTED, sa, SANS_L, anchor="c")
    clock(ctx, t, "MILLENNIA", counter=None, prev_unit="GENERATIONS", switch=(0.3, 1.6))
    tag(ctx, "DATA", "RECONSTRUCTION", "Seshat · simplified re-fit", alpha=fade(t, 1.0, 60, 0.8, 0.6))
    if t < T_FIT + 6:
        cite(ctx, sc["screen"][0], fade(t, T_TL + 1, T_FIT + 6, 1.0, 1.0))
    else:
        cite(ctx, sc["screen"][1], fade(t, T_FIT + 6, 60, 1.0, 1.0))
    captions(ctx, sc, t)


def fit(ctx, t, st, fa, unk_k, pulse):
    d, rows = st["d"], st["rows"]
    x0, y0, cw, ch = 220, 480, 820, 330
    def PX(sc_): return x0 + cw * sc_
    def PY(p): return y0 + ch - ch * p
    line(ctx, x0, y0 + ch, x0 + cw, y0 + ch, MUTED, fa, 1.5)
    line(ctx, x0, y0, x0, y0 + ch, MUTED, fa, 1.5)
    text(ctx, "social complexity →", x0 + cw, y0 + ch + 40, 28, MUTED, fa, SANS_L, anchor="r")
    text(ctx, "P(moralizing gods)", x0, y0 - 18, 28, MUTED, fa, SANS_L)
    text(ctx, "1", x0 - 12, y0 + 10, 28, MUTED, fa, MONO, anchor="r"); text(ctx, "0", x0 - 12, y0 + ch + 8, 28, MUTED, fa, MONO, anchor="r")
    for i, r in enumerate(rows):
        y = (1.0 if r["s"] == 1 else 0.0) + st["jit"][i]
        if r["s"] == 1: dot(ctx, PX(r["sc"]), PY(y), 4, INK, fa * 0.8)
        elif r["s"] == 0: dot(ctx, PX(r["sc"]), PY(y), 4, "#7A818C", fa * 0.9)
        else:
            dot(ctx, PX(r["sc"]), PY(y), 4, "#7A818C", fa * 0.9 * (1 - unk_k))
            ring(ctx, PX(r["sc"]), PY(y), 4.5, CORAL if pulse > 0 else "#8A919C", fa * max(unk_k * 0.6, pulse), 1.3)
    xs = np.array(d["xs"]); p = np.array(d["p_orig"]) * (1 - unk_k) + np.array(d["p_rev"]) * unk_k
    draw = smooth(ramp(t, T_FIT + 1.5, T_FIT + 3.5))
    n = max(2, int(len(xs) * draw))
    ctx.set_source_rgba(*hexc(INK, fa)); ctx.set_line_width(4)
    ctx.move_to(PX(xs[0]), PY(p[0]))
    for a, b in zip(xs[1:n], p[1:n]): ctx.line_to(PX(a), PY(b))
    ctx.stroke()
    if unk_k > 0:   # ghost of the original curve
        po = np.array(d["p_orig"])
        ctx.set_source_rgba(*hexc(MUTED, 0.5 * fa * unk_k)); ctx.set_line_width(2); ctx.set_dash([6, 6])
        ctx.move_to(PX(xs[0]), PY(po[0]))
        for a, b in zip(xs[1:], po[1:]): ctx.line_to(PX(a), PY(b))
        ctx.stroke(); ctx.set_dash([])
    # annotations
    i30 = 30
    ha = fa * smooth(ramp(t, T_FIT + 3.5, T_FIT + 4.5))
    text(ctx, "unknowns coded as 'absent':", x0 + cw + 60, y0 + 40, 30, INK, ha * (1 - unk_k), SANS_L)
    text(ctx, "gods only once societies are big", x0 + cw + 60, y0 + 80, 30, INK, ha * (1 - unk_k), SANS_L)
    text(ctx, "unknowns left unknown:", x0 + cw + 60, y0 + 40, 30, CORAL, ha * unk_k, SANS_L)
    text(ctx, "the curve slides left", x0 + cw + 60, y0 + 80, 30, CORAL, ha * unk_k, SANS_L)
    pv = d["p_orig"][i30] * (1 - unk_k) + d["p_rev"][i30] * unk_k
    text(ctx, f"P(gods | complexity 0.3) = {100 * pv:.0f}%", x0 + cw + 60, y0 + 150, 30, INK, ha, MONO)
    ua = fa * pulse
    text(ctx, f"{d['n_unknown_as_zero']} of {d['n_zero']} 'absent' cells are 'unknown' in the source", x0 + cw + 60, y0 + 220, 28, CORAL, ua, SANS_L)
