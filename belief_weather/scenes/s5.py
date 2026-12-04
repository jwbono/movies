"""Scene 5, generations (GENERATIONS).
A (model): the same shift in the mean, two ways: replacement (nobody moves; cohorts exit and enter)
   vs conversion (nobody exits; individuals travel).
B (data): GSS trend lines for 40 attitudes, as change since first asked. Same-sex marriage is the outlier;
   cohort decomposition shows most of its rise within cohorts. Gallup points overlaid; the recent slip."""
import json, math, os
import numpy as np
from lib.core import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T_A0, T_A1, T_B0 = 2.0, 25.5, 27.0
NAMES = {"grass": "marijuana", "homosex": "same-sex relations", "spkcom": "free speech"}


def setup(sc):
    rng = np.random.default_rng(21)
    n = 800
    cohort = rng.integers(0, 6, n)                    # 0 = oldest
    base = rng.normal(-0.25, 0.32, n) + 0.0 * cohort
    y = rng.normal(0, 0.55, n)
    # replacement: cohorts 0-1 exit, 2 new cohorts enter further right
    new_x = rng.normal(0.35, 0.32, n)
    # conversion: a subset of individuals travel right
    mover = rng.random(n) < 0.55
    dx = np.where(mover, rng.normal(0.95, 0.25, n), 0.0)
    tr = json.load(open(os.path.join(ROOT, "data", "gss_trends.json")))
    ga = json.load(open(os.path.join(ROOT, "data", "gallup_ssm.json")))["points"]
    return dict(cohort=cohort, base=base, y=y, new_x=new_x, dx=dx, tr=tr, ga=ga, rng_off=rng.uniform(0, 1, n))


def panel_sim(ctx, cv, st, t, left, a):
    k = ease(t, 8.0, 22.0)
    x0 = 120 if left else 1000; w = 800; cx = x0 + w / 2; cy = 470
    coh = st["cohort"]; b = st["base"]; y = st["y"]
    if left:   # replacement: oldest 2 cohorts fade out (staggered), 2 new cohorts fade in elsewhere
        die = coh <= 1
        stag = st["rng_off"] * 0.5
        out = np.clip((k - stag) / 0.5, 0, 1)
        alive = np.where(die, 1 - out, 1.0)
        xs = b
        X = cx + xs * 300; Y = cy - y * 180
        cv.points(X, Y, diverge(xs / 0.8), 2.2 * a * alive * (0.55 + 0.09 * coh), size=5)
        born = die   # reuse slots for newborns
        Xn = cx + st["new_x"] * 300; Yn = cy - y * 180
        cv.points(Xn[born], Yn[born], diverge(st["new_x"][born] / 0.8), 2.2 * a * (out[born]) * 1.0, size=5)
        mean = (np.sum(xs * alive) + np.sum(st["new_x"][born] * out[born])) / (alive.sum() + out[born].sum())
        share_r = 1.0
    else:
        xs = b + st["dx"] * k * 0.75
        X = cx + xs * 300; Y = cy - y * 180
        cv.points(X, Y, diverge(xs / 0.8), 2.2 * a * (0.55 + 0.09 * coh), size=5)
        mean = xs.mean()
        share_r = 0.0
    return x0, w, cx, cy, mean, share_r


def frame(ctx, t, sc, st, scale):
    cv = Canvas(scale)
    warp(cv, t, 0.0, 1.8, -1, n=1500, seed=5)
    aA = smooth(ramp(t, T_A0, T_A0 + 1.5)) * (1 - ease(t, T_A1 - 1.0, T_A1))
    res = []
    if aA > 0:
        res = [panel_sim(ctx, cv, st, t, True, aA), panel_sim(ctx, cv, st, t, False, aA)]
    cv.blit(ctx, glow_amt=0.6)
    if aA > 0:
        m0 = st["base"].mean()
        for (x0, w, cx, cy, mean, share_r), title, sub in zip(res, ("REPLACEMENT", "CONVERSION"),
                                                             ("nobody moves; cohorts come and go", "nobody leaves; individuals move")):
            text(ctx, title, cx, 170, 36, INK, aA, MONO, anchor="c", track=3)
            text(ctx, sub, cx, 214, 28, MUTED, aA, SANS_L, anchor="c")
            line(ctx, cx + m0 * 300, 260, cx + m0 * 300, 690, MUTED, aA * 0.6, 1.5, dash=[5, 6])
            line(ctx, cx + mean * 300, 250, cx + mean * 300, 700, INK, aA, 2.5)
            text(ctx, "mean", cx + mean * 300, 734, 28, INK, aA, SANS_L, anchor="c")
            # split bar
            bx, by, bw = x0 + 120, 770, w - 240
            ctx.set_source_rgba(*hexc(MUTED, 0.85 * aA)); ctx.rectangle(bx, by, bw * share_r, 20); ctx.fill()
            ctx.set_source_rgba(*hexc(INK, 0.85 * aA)); ctx.rectangle(bx + bw * share_r, by, bw * (1 - share_r), 20); ctx.fill()
            text(ctx, "100% replacement" if share_r else "100% changed minds", bx + bw / 2, by + 60, 28, MUTED, aA, SANS_L, anchor="c")
        text(ctx, "brighter dots = younger cohorts", W / 2, 120, 28, MUTED, aA * 0.9, SANS_L, anchor="c")

    aB = smooth(ramp(t, T_B0, T_B0 + 1.5)) * (1 - ease(t, 58.0, 60.0))
    if aB > 0:
        part_b(ctx, t, sc, st, aB)

    if t < 26.25:
        tag(ctx, "MODEL", "ILLUSTRATION", "two ways to move a mean", alpha=aA)
    else:
        tag(ctx, "DATA", "SURVEY", "GSS cross-sections 1972–2024 + Gallup", alpha=aB)
    clock(ctx, t, "GENERATIONS", counter=None, prev_unit="DECADES", switch=(0.3, 1.6))
    captions(ctx, sc, t)


def part_b(ctx, t, sc, st, a):
    tr = st["tr"]
    x0, y0, cw, ch = 130, 200, 900, 540
    def X(yr): return x0 + cw * (yr - 1972) / (2026 - 1972)
    def Y(v): return y0 + ch - ch * (v + 0.1) / 0.75
    line(ctx, x0, Y(0), x0 + cw, Y(0), MUTED, a, 1.2)
    for yr in (1972, 1990, 2010, 2026):
        text(ctx, str(yr), X(yr), Y(-0.1) + 40, 28, MUTED, a, MONO, anchor="c")
    text(ctx, "change since first asked (share of the answer scale)", x0, y0 - 30, 28, MUTED, a, SANS_L)
    for v in (0.2, 0.4, 0.6):
        line(ctx, x0, Y(v), x0 + cw, Y(v), DIM, a * 0.5, 1, dash=[4, 6])
        text(ctx, f"+{int(v * 100)}", x0 - 12, Y(v) + 9, 28, MUTED, a, MONO, anchor="r")
    draw = smooth(ramp(t, T_B0 + 1.0, T_B0 + 6.0))
    yr_max = 1972 + (2026 - 1972) * draw
    for kk, ser in tr["backdrop"].items():
        pts = sorted((int(y), v) for y, v in ser.items())
        if len(pts) < 5: continue
        v0 = pts[0][1]; sign = 1 if pts[-1][1] >= v0 else -1
        ctx.set_source_rgba(*hexc("#59606C", 0.75 * a)); ctx.set_line_width(1.6)
        started = False
        for yr, v in pts:
            if yr > yr_max: break
            (ctx.line_to if started else ctx.move_to)(X(yr), Y(sign * (v - v0))); started = True
        ctx.stroke()
        if kk in NAMES and draw > 0.95:
            yr, v = pts[-1]
            text(ctx, NAMES[kk], X(yr) + 10, Y(sign * (v - v0)) + 8, 28, MUTED, a * smooth(ramp(t, T_B0 + 6, T_B0 + 7)), SANS_L)
    # the outlier
    ssm = sorted((int(y), v) for y, v in tr["series"]["ssm"].items())
    sd = smooth(ramp(t, T_B0 + 5.0, T_B0 + 9.0)); ymax = 1988 + (2024 - 1988) * sd
    v0 = ssm[0][1]
    ctx.set_source_rgba(*hexc(CORAL, a)); ctx.set_line_width(4.5)
    started = False
    for yr, v in ssm:
        if yr > ymax: break
        (ctx.line_to if started else ctx.move_to)(X(yr), Y(v - v0)); started = True
    ctx.stroke()
    if sd > 0.98:
        text(ctx, "same-sex marriage", X(2024) + 12, Y(ssm[-1][1] - v0) - 22, 32, CORAL, a, SANS)
        text(ctx, f"{100 * v0:.0f}% → {100 * ssm[-1][1]:.0f}%", X(2024) + 12, Y(ssm[-1][1] - v0) + 16, 28, CORAL, a, MONO)
    # Gallup points (levels, not changes): small side panel
    ga = st["ga"]; gaA = a * smooth(ramp(t, 44.5, 46.0))
    gx0, gy0, gw, gh = 1360, 290, 450, 200
    if gaA > 0:
        panel(ctx, gx0 - 20, gy0 - 50, gw + 40, gh + 110, gaA)
        text(ctx, "Gallup: support, % (levels)", gx0, gy0 - 12, 28, MUTED, gaA, SANS_L)
        def GX(yr): return gx0 + gw * (yr - 1994) / (2028 - 1994)
        def GY(p): return gy0 + gh - gh * (p - 20) / 60
        ctx.set_source_rgba(*hexc(INK, 0.5 * gaA)); ctx.set_line_width(1.5)
        for i, p in enumerate(ga):
            (ctx.line_to if i else ctx.move_to)(GX(p["year"]), GY(p["pct"]))
        ctx.stroke()
        for p in ga:
            ring(ctx, GX(p["year"]), GY(p["pct"]), 7, INK, gaA, 2)
        for p in (ga[0], ga[1], ga[-1]):
            text(ctx, f"{p['pct']}", GX(p["year"]), GY(p["pct"]) - 16, 28, INK if p["year"] != 2026 else CORAL, gaA, MONO, anchor="c")
        text(ctx, "1996", GX(1996), gy0 + gh + 40, 28, MUTED, gaA, MONO, anchor="c")
        text(ctx, "2026", GX(2026), gy0 + gh + 40, 28, CORAL, gaA, MONO, anchor="r")
    # cohort decomposition bars
    dec = tr["decomposition"]; da = a * smooth(ramp(t, 37.0, 38.5))
    if da > 0:
        bx, by, bw = 1360, 660, 450
        text(ctx, "where the change came from (GSS)", bx, by - 24, 28, MUTED, da, SANS_L)
        for j, (key, lab, col) in enumerate((("ssm", "same-sex marriage", CORAL), ("premarsx", "premarital sex", "#C9CED8"))):
            d = dec[key]; sh = d["share_within"]
            yy = by + 30 + j * 110
            text(ctx, lab, bx, yy, 28, col, da, SANS_L)
            ctx.set_source_rgba(*hexc(col, 0.9 * da)); ctx.rectangle(bx, yy + 14, bw * sh, 26); ctx.fill()
            ctx.set_source_rgba(*hexc(DIM, da)); ctx.rectangle(bx + bw * sh, yy + 14, bw * (1 - sh), 26); ctx.fill()
            text(ctx, f"{100 * sh:.0f}% changed minds · {100 * (1 - sh):.0f}% replacement", bx, yy + 72, 28, INK, da, SANS_L)
