"""Act IV prototype stills: US belief weather, 1952-2024.

  python -m v2.act4 still <year> [spotlight]     -> v2/out/act4_<year>_<spotlight>.png
  python -m v2.act4 map                          -> v2/out/act4_weather_map.png
"""
import json, math, os, sys
import numpy as np, cairo
from scipy.stats import norm
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.core import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, OUT = os.path.join(ROOT, "v2", "data"), os.path.join(ROOT, "v2", "out")
EVENTS = [(1963.9, "JFK killed"), (1965.5, "Vietnam buildup"), (1968.3, "MLK, RFK killed"), (1973.8, "Oil shock"),
          (1974.6, "Nixon resigns"), (1979.9, "Iran hostages"), (1989.9, "Berlin Wall falls"), (1991.1, "Gulf War"),
          (2001.7, "9/11"), (2003.2, "Iraq War"), (2008.7, "Financial crisis"), (2015.5, "Obergefell"),
          (2020.2, "COVID"), (2022.5, "Dobbs")]
PRES = [(1953, "R", "Eisenhower"), (1961, "D", "Kennedy/Johnson"), (1969, "R", "Nixon/Ford"), (1977, "D", "Carter"),
        (1981, "R", "Reagan/Bush"), (1993, "D", "Clinton"), (2001, "R", "Bush"), (2009, "D", "Obama"), (2017, "R", "Trump"),
        (2021, "D", "Biden"), (2025, "R", "")]
WINDOW = ["trust", "care", "confed", "natarms", "natfare", "homosex", "grass", "abany", "attend", "isol"]
MAP_ROWS = ["dem", "dem_g", "attend", "trust", "care", "confed", "isol", "schools", "natarms", "natfare", "natrace",
            "homosex", "grass", "abany", "cappun"]


def load():
    meta = json.load(open(os.path.join(D, "beliefs.json")))
    s = np.load(os.path.join(D, "synth.npz"))
    return meta, s, np.load(os.path.join(D, "dust.npy"))


def surface(scale=1.0):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W * scale), int(H * scale))
    ctx = cairo.Context(surf); setup_ctx(ctx, scale); paint_bg(ctx)
    return surf, ctx


def ycol(meta, yr):
    for k in ("trust", "care", "confed"):
        sh = meta["beliefs"][k]["share"]
        yrs = [int(y) for y in sh]
        if min(yrs) <= yr <= max(yrs): return k
    return "confed"


def _at(arr, yf, y0=1952):
    j = min(max(yf - y0, 0), arr.shape[0] - 1.0001); j0 = int(j); k = j - j0
    a, b = arr[j0], arr[j0 + 1]
    out = a * (1 - k) + b * k
    return np.where(np.isnan(a), b, np.where(np.isnan(b), a, out))


def _ymargin(s, yf):
    """trust axis: 'care' before 1958, 'trust' 1958-2012, 'confed' after; 1-year crossfades."""
    w_tr = clamp(yf - 1957.5) * (1 - clamp(yf - 2012.0))
    w_ca = 1 - clamp(yf - 1957.5)
    w_cf = clamp(yf - 2012.0)
    parts = [(w_ca, "care"), (w_tr, "trust"), (w_cf, "confed")]
    y = sum(w * np.nan_to_num(_at(s[f"M_{k}"], yf)) for w, k in parts if w > 0)
    lab = max(parts)[1]
    return y, lab


def draw(ctx, meta, s, dust, yf, spot, scale):
    year = int(yf)
    pres = _at(s["present"], yf); alive = pres > 0.02
    F = _at(s["F"], yf)
    dk = "dem" if yf <= 2016 else "dem_g"
    m_dem = _at(s[f"M_{dk}"], yf)
    m_y, yk = _ymargin(s, yf); m_s = _at(s[f"M_{spot}"], yf)
    ok = alive & ~np.isnan(m_dem)
    r = np.argsort(np.argsort(F[ok])); xq = norm.ppf((r + 0.5) / ok.sum())     # left = Democratic-leaning
    cx, cy, sx, sy = 600, 560, 190, 120
    X = cx + xq * sx; Y = cy - np.clip(m_y[ok], -3, 3) * sy
    ms = m_s[ok]
    col = np.where(np.isnan(ms)[:, None], np.array([0.55, 0.57, 0.62]), diverge(np.nan_to_num(np.clip(ms / 1.6, -1, 1))))
    conv = np.where(np.isnan(ms), 0.5, 0.35 + 0.65 * np.minimum(np.abs(np.nan_to_num(ms)) / 1.8, 1))
    cv = Canvas(scale)
    cv.points(X, Y, col, 3.6 * pres[ok] * conv, size=6.0)
    cv.blit(ctx, exposure=1.1, glow_amt=0.55)
    share_dem = (m_dem[ok] > 0).mean(); xd = cx + norm.ppf(share_dem) * sx
    line(ctx, xd, 300, xd, 860, MUTED, 0.6, 1.2, dash=[5, 6])
    text(ctx, "← Democrats", xd - 14, 302, 28, MUTED, 1, SANS_L, anchor="r"); text(ctx, "Republicans →", xd + 14, 302, 28, MUTED, 1, SANS_L)
    line(ctx, 120, cy, 1080, cy, MUTED, 0.6, 1.2, dash=[5, 6])
    text(ctx, f"↑ {meta['beliefs'][yk]['label'].lower()}", 120, cy - 12, 28, MUTED, 1, SANS_L)
    dy = dust[(dust[:, 0] <= yf) & (dust[:, 1] == (0 if yf < 2017 else 1))]   # ANES through 2016, then GSS
    if len(dy):
        yr0 = dy[:, 0].max(); d = dy[dy[:, 0] == yr0]
        qs, cnt = np.unique(np.round(d[:, 2], 4), return_counts=True)
        for q, c in zip(qs, cnt):
            xx = cx + norm.ppf(q) * sx; hh = 60 * c / cnt.max()
            ctx.set_source_rgba(*hexc(INK, 0.35)); ctx.rectangle(xx - 7, 900 - hh, 14, hh); ctx.fill()
        text(ctx, f"real respondents' party ID, {'ANES' if d[0, 1] == 0 else 'GSS'} {int(yr0)} (n = {len(d)} sampled)", cx, 936, 28, MUTED, 1, SANS_L, anchor="c")
    text(ctx, f"{year}", 64, 120, 72, INK, 1, MONO)
    n_alive = int((pres > 0.5).sum())
    text(ctx, f"{n_alive:,} synthetic adults · born {year - 89}–{year - 18}", 64, 166, 28, MUTED, 1, SANS_L)
    ev = [e for e in EVENTS if e[0] <= yf][-2:]
    for i, (ey, el) in enumerate(reversed(ev)):
        a = clamp((yf - ey) / 0.4) if i == 0 else 1.0
        text(ctx, f"{int(ey)}  {el}", 1080, 120 + 40 * i, 30 if i == 0 else 28, INK if i == 0 else MUTED, a, SANS_L, anchor="r")
    sl = meta["beliefs"][spot]["label"]
    asked = not np.all(np.isnan(ms))
    dot(ctx, 74, 206, 8, diverge1(0.9), 1); text(ctx, f"agrees: {sl.lower()}", 92, 216, 28, MUTED, 1, SANS_L)
    dot(ctx, 74, 246, 8, diverge1(-0.9), 1); text(ctx, "disagrees" + ("" if asked else "  (not asked yet: grey)"), 92, 256, 28, MUTED, 1, SANS_L)
    window(ctx, meta, yf)
    tag(ctx, "MODEL", "SYNTHETIC POPULATION", "calibrated to ANES + GSS; window: DATA", 1.0)


def still(year, spot="homosex", scale=1.0):
    meta, s, dust = load()
    surf, ctx = surface(scale)
    draw(ctx, meta, s, dust, float(year), spot, scale)
    surf.flush()
    p = os.path.join(OUT, f"act4_{year}_{spot}.png"); surf.write_to_png(p); return p


def anim(spot="abany", scale=0.5, fps=30, secs=36.0):
    import subprocess
    meta, s, dust = load()
    w, h = int(W * scale), int(H * scale)
    p = os.path.join(OUT, f"act4_preview_{spot}.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    n = int(secs * fps)
    for f in range(n + fps * 2):
        yf = 1952 + 72 * smooth(clamp(f / n)) if f < n else 2024.0
        surf, ctx = surface(scale)
        draw(ctx, meta, s, dust, yf, spot, scale)
        surf.flush(); ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); ff.wait(); return p


def window(ctx, meta, year, x0=1170, y0=150, w=690):
    panel(ctx, x0 - 24, y0 - 50, w + 48, 880, 1.0)
    text(ctx, "THE RECORD · share agreeing", x0, y0 - 12, 28, MUTED, 1, MONO, track=1)
    def X(yr): return x0 + w * (yr - 1952) / (2024 - 1952)
    for i, (py, p, _) in enumerate(PRES[:-1]):
        if i % 2 == 0:
            ctx.set_source_rgba(1, 1, 1, 0.035); ctx.rectangle(X(py), y0, X(PRES[i + 1][0]) - X(py), 780); ctx.fill()
        text(ctx, p, (X(py) + X(min(PRES[i + 1][0], 2024))) / 2, y0 + 812, 28, MUTED, 0.8, MONO, anchor="c")
    for k_i, k in enumerate(WINDOW):
        b = meta["beliefs"][k]; sh = {int(a): v for a, v in b["share"].items()}
        yy = y0 + 18 + k_i * 76
        text(ctx, b["label"], x0, yy + 20, 28, INK, 0.9, SANS_L)
        ys = sorted(sh); vs = [sh[y] for y in ys]
        mid = (max(vs) + min(vs)) / 2; half = max(0.06, (max(vs) - min(vs)) / 2 * 1.15)
        lo, hi = mid - half, mid + half
        def Y(v): return yy + 70 - 42 * (v - lo) / (hi - lo)
        ctx.set_source_rgba(*hexc(INK, 0.85)); ctx.set_line_width(2)
        for i, (a, v) in enumerate(zip(ys, vs)):
            if a > year: break
            (ctx.line_to if i else ctx.move_to)(X(a), Y(v))
        ctx.stroke()
        for a, v in zip(ys, vs):
            if a <= year: dot(ctx, X(a), Y(v), 2.2, INK, 0.9)
        past = [y for y in ys if y <= year]
        if past:
            text(ctx, f"{100 * sh[past[-1]]:.0f}%", x0 + w, yy + 20, 28, INK, 0.9, MONO, anchor="r")
    for ey, el in EVENTS:
        if ey <= year:
            line(ctx, X(ey), y0, X(ey), y0 + 780, CORAL, 0.25, 1)
    line(ctx, X(year), y0 - 4, X(year), y0 + 784, INK, 0.9, 1.5)


MAP_EVENTS = [(1963.9, "JFK killed"), (1968.3, "MLK, RFK killed"), (1974.6, "Watergate"),
              (1979.9, "Iran hostages"), (1989.9, "Berlin Wall"), (2001.7, "9/11"), (2008.7, "Financial crisis"),
              (2015.5, "Obergefell"), (2020.2, "COVID")]
MAP = [("party", ["dem", "dem_g"]), ("attend", ["attend"]), ("trust", ["trust"]), ("care", ["care"]),
       ("confed", ["confed"]), ("isol", ["isol"]), ("natarms", ["natarms"]), ("natfare", ["natfare"]),
       ("natrace", ["natrace"]), ("homosex", ["homosex"]), ("grass", ["grass"]), ("abany", ["abany"]), ("cappun", ["cappun"])]


def _trend(ys, vs, bw=8.0):
    return np.array([np.average(vs, weights=np.exp(-0.5 * ((ys - y) / bw) ** 2)) for y in ys])


def weather_map(scale=1.0):
    meta, _, _ = load()
    surf, ctx = surface(scale)
    x0, x1, y0, rh = 560, 1730, 286, 50
    def X(yr): return x0 + (x1 - x0) * (yr - 1952) / (2024 - 1952)
    text(ctx, "US belief weather, 1952–2024", 64, 76, 40, INK, 1, SANS_L)
    text(ctx, "share agreeing, each row on its own scale · line: 16-yr trend · shading: departures > sampling error", 64, 118, 28, MUTED, 1, SANS_L)
    gh = rh * len(MAP)
    for i, (py, p, nm) in enumerate(PRES[:-1]):
        if i % 2 == 0:
            ctx.set_source_rgba(1, 1, 1, 0.03); ctx.rectangle(X(py), y0 - 6, X(PRES[i + 1][0]) - X(py), gh + 6); ctx.fill()
        text(ctx, p, (X(py) + X(min(PRES[i + 1][0], 2024))) / 2, y0 + gh + 36, 28, MUTED, 0.8, MONO, anchor="c")
    for ey, el in MAP_EVENTS:
        line(ctx, X(ey), y0 - 6, X(ey), y0 + gh, INK, 0.22, 1, dash=[3, 4])
        ctx.save(); ctx.translate(X(ey) + 6, y0 - 14); ctx.rotate(-math.radians(40))
        text(ctx, el, 0, 0, 28, MUTED, 1, SANS_L); ctx.restore()
    for r, (rid, keys) in enumerate(MAP):
        yy = y0 + r * rh
        b0 = meta["beliefs"][keys[0]]
        text(ctx, b0["label"], 64, yy + 36, 28, INK, 0.9, SANS_L)
        text(ctx, " + ".join(meta["beliefs"][k]["source"] for k in keys), x1 + 18, yy + 36, 28, MUTED, 0.8, MONO)
        allv = np.concatenate([[v for v in meta["beliefs"][k]["share"].values()] for k in keys])
        mid = (allv.max() + allv.min()) / 2; half = max(0.08, (allv.max() - allv.min()) / 2 * 1.1)
        def Y(v): return yy + rh / 2 + (rh / 2 - 6) * (mid - v) / half
        for ki, k in enumerate(keys):
            b = meta["beliefs"][k]; sh = {int(a): v for a, v in b["share"].items()}; nn = {int(a): v for a, v in b["n"].items()}
            ys = np.array(sorted(sh)); vs = np.array([sh[y] for y in ys]); tr = _trend(ys, vs)
            se = np.array([math.sqrt(max(v * (1 - v), 0.01) / nn[y]) * 1.5 for y, v in zip(ys, vs)])   # design effect ~1.5
            for a, v, t_, e_ in zip(ys, vs, tr, se):
                if abs(v - t_) > 2 * e_:
                    c = diverge1(0.85 if v > t_ else -0.85)
                    ctx.set_source_rgba(*c, 0.55); ctx.rectangle(X(a) - 6, min(Y(v), Y(t_)), 12, abs(Y(v) - Y(t_))); ctx.fill()
            ctx.set_source_rgba(*hexc(INK, 0.9 if ki == 0 else 0.5)); ctx.set_line_width(3)
            for i, (a, t_) in enumerate(zip(ys, tr)): (ctx.line_to if i else ctx.move_to)(X(a), Y(t_))
            ctx.stroke()
            for a, v in zip(ys, vs): dot(ctx, X(a), Y(v), 2.6, INK, 0.75 if ki == 0 else 0.4)
        line(ctx, x0, yy + rh, x1, yy + rh, DIM, 0.5, 1)
    tag(ctx, "DATA", "SURVEY", "ANES 1952–2016, GSS 1972–2024; weighted", 1.0)
    surf.flush()
    p = os.path.join(OUT, "act4_weather_map.png"); surf.write_to_png(p); return p


FEAT = [("trust", "trust in government"), ("confed", "confidence in the federal executive"),
        ("natarms", "defense: spending too little"), ("cappun", "death penalty: favor"),
        ("homosex", "same-sex relations: not wrong"), ("attend", "religious services: weekly")]


def featured_map(scale=1.0):
    meta, _, _ = load()
    surf, ctx = surface(scale)
    x0, x1, y0, rh = 470, 1800, 272, 108
    def X(yr): return x0 + (x1 - x0) * (yr - 1952) / (2024 - 1952)
    text(ctx, "Weather and climate in six American beliefs, 1952–2024", 64, 76, 40, INK, 1, SANS_L)
    text(ctx, "hollow: GSS 2021, fielded mostly online during COVID (a change of method, not only of minds)", 64, 116, 28, MUTED, 1, SANS_L)
    gh = rh * len(FEAT)
    for i, (py, p, nm) in enumerate(PRES[:-1]):
        if i % 2 == 0:
            ctx.set_source_rgba(1, 1, 1, 0.03); ctx.rectangle(X(py), y0 - 6, X(PRES[i + 1][0]) - X(py), gh + 6); ctx.fill()
        text(ctx, p, (X(py) + X(min(PRES[i + 1][0], 2024))) / 2, y0 + gh + 34, 28, MUTED, 0.8, MONO, anchor="c")
    for ey, el in MAP_EVENTS:
        line(ctx, X(ey), y0 - 6, X(ey), y0 + gh, INK, 0.2, 1, dash=[3, 4])
        ctx.save(); ctx.translate(X(ey) + 6, y0 - 14); ctx.rotate(-math.radians(40))
        text(ctx, el, 0, 0, 28, MUTED, 1, SANS_L); ctx.restore()
    for r, (k, lab) in enumerate(FEAT):
        b = meta["beliefs"][k]; sh = {int(a): v for a, v in b["share"].items()}; nn = {int(a): v for a, v in b["n"].items()}
        ys = np.array(sorted(sh)); vs = np.array([sh[y] for y in ys]); tr = _trend(ys, vs)
        yy = y0 + r * rh
        text(ctx, lab, 64, yy + 44, 30, INK, 0.95, SANS_L)
        text(ctx, f"{b['source']} {ys[0]}–{ys[-1]}", 64, yy + 82, 28, MUTED, 0.9, MONO)
        mid = (vs.max() + vs.min()) / 2; half = max(0.08, (vs.max() - vs.min()) / 2 * 1.08)
        def Y(v): return yy + rh / 2 + (rh / 2 - 10) * (mid - v) / half
        se = np.array([math.sqrt(max(v * (1 - v), 0.01) / nn[y]) * 1.5 for y, v in zip(ys, vs)])
        best = None
        for a, v, t_, e_ in zip(ys, vs, tr, se):
            if abs(v - t_) > 2 * e_:
                ctx.set_source_rgba(*diverge1(0.85 if v > t_ else -0.85), 0.6)
                ctx.rectangle(X(a) - 6, min(Y(v), Y(t_)), 12, abs(Y(v) - Y(t_))); ctx.fill()
                if best is None or abs(v - t_) > abs(best[1] - best[2]): best = (a, v, t_)
        ctx.set_source_rgba(*hexc(INK, 0.9)); ctx.set_line_width(3.5)
        for i, (a, t_) in enumerate(zip(ys, tr)): (ctx.line_to if i else ctx.move_to)(X(a), Y(t_))
        ctx.stroke()
        for a, v in zip(ys, vs):
            if a == 2021 and b["source"] == "GSS": ring(ctx, X(a), Y(v), 5, INK, 0.9, 1.5)
            else: dot(ctx, X(a), Y(v), 3, INK, 0.8)
        text(ctx, f"{100 * vs[0]:.0f}%", X(ys[0]) - 10, Y(tr[0]) + 10, 28, MUTED, 1, MONO, anchor="r")
        text(ctx, f"{100 * vs[-1]:.0f}%", X(ys[-1]) + 12, Y(tr[-1]) + 10, 28, INK, 1, MONO)
        if best:
            a, v, t_ = best; up = v > t_
            text(ctx, f"{a}: {100 * (v - t_):+.0f} pts", X(a) + (14 if a < 2010 else -14), Y(v) + (-10 if up else 30), 28,
                 CORAL if up else BLUE, 1, MONO, anchor="l" if a < 2010 else "r")
        line(ctx, 64, yy + rh, x1, yy + rh, DIM, 0.5, 1)
    tag(ctx, "DATA", "SURVEY", "shading: departure > 2 SE", 1.0)
    surf.flush()
    p = os.path.join(OUT, "act4_featured_map.png"); surf.write_to_png(p); return p


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if sys.argv[1] == "map": print(weather_map()); print(featured_map())
    elif sys.argv[1] == "anim": print(anim(*(sys.argv[2:3] or ["abany"])))
    else: print(still(int(sys.argv[2]), *(sys.argv[3:4] or ["homosex"])))
