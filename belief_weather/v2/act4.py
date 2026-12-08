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
EVENTS = [(1963.9, "JFK killed · Civil Rights Act"), (1965.5, "Vietnam buildup"), (1968.3, "MLK, RFK killed"),
          (1973.8, "Oil shock · Nixon resigns"), (1979.9, "Iran hostages"), (1989.9, "Berlin Wall falls"), (1991.1, "Gulf War"),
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


LENS_PLAN = [(1952.0, "race"), (1972.0, "race"), (1975.0, "relig"), (1998.0, "relig"), (2001.0, "trust"), (2025.0, "trust")]
LENS_LABEL = {"race": "lens: race (self-reported)", "relig": "lens: religiosity (latent; anchored to attendance)",
              "trust": "lens: trust in government"}


def lens_at(yf):
    for (y0, a), (y1, b) in zip(LENS_PLAN, LENS_PLAN[1:]):
        if y0 <= yf <= y1:
            return a, b, smooth(clamp((yf - y0) / max(y1 - y0, 1e-9))) if a != b else 0.0
    return "trust", "trust", 0.0


SHORT = {"dem": "Democratic ID", "trust": "trust in govt", "care": "officials care", "confed": "confidence in fed govt",
         "natarms": "defense spending too low", "natfare": "welfare spending too low", "natrace": "aid to Black Americans too low",
         "schools": "govt should integrate schools", "homosex": "same-sex relations OK", "grass": "legal marijuana",
         "abany": "abortion for any reason", "cappun": "death penalty", "attend": "weekly attendance", "isol": "stay out of world affairs"}
_AFTER = None
MIN_PTS = 0.04
def aftermath(meta):
    """per event: measured departures from an 8-yr trend (> 2 SE and >= 4 pts) in the 2 years after it, plus the
    base rate: how many such departures an average 2-year span holds with no event attached (DATA)."""
    global _AFTER
    if _AFTER is not None: return _AFTER
    pts, meas = [], []
    for k, b in meta["beliefs"].items():
        if k == "dem_g": continue
        sh = {int(a): v for a, v in b["share"].items()}; nn = {int(a): v for a, v in b["n"].items()}
        ys = np.array(sorted(sh)); vs = np.array([sh[y] for y in ys])
        if len(ys) < 5: continue
        tr = np.array([np.average(vs, weights=np.exp(-0.5 * ((ys - y) / 8.0) ** 2)) for y in ys])
        for a, v, t_ in zip(ys[1:-1], vs[1:-1], tr[1:-1]):
            se = math.sqrt(max(v * (1 - v), 0.01) / nn[a]) * 1.5
            meas.append((a, abs(v - t_)))
            if abs(v - t_) > max(2 * se, MIN_PTS):
                pts.append((a, abs(v - t_), f"{SHORT.get(k, b['label'].lower())} {100 * (v - t_):+.0f} ({a})", v > t_))
    allres = np.sort([r for _, r in meas])
    _AFTER = {}
    for ey, el in EVENTS:
        mine = lambda y: max([e for e, _ in EVENTS if e < y <= e + 2.0] or [-1]) == ey
        own = sorted([p_ for p_ in pts if mine(p_[0])], key=lambda q: -q[1])
        n_m = sum(1 for y, _ in meas if mine(y))
        # rank of the event's largest move among all 1,000-odd year-to-trend residuals
        top = 1 - np.searchsorted(allres, own[0][1]) / len(allres) if own else None
        _AFTER[ey] = (top, n_m, [x[2:] for x in own[:2]])
    return _AFTER


def _probit_rank(v):
    r = np.argsort(np.argsort(v)); return norm.ppf((r + 0.5) / len(v))


HEADLINE = {"race": "Race sorts the parties",
            "relig": "Religion slowly becomes partisan",
            "trust": "Trust in government sinks and stays down"}
POSITIVE = {"schools": "for school integration", "abany": "abortion OK for any reason",
            "homosex": "same-sex relations OK"}
WINDOW_PLAN = {"race": ["dem", "schools", "trust"], "relig": ["rho", "attend", "abany"],
               "trust": ["trust", "confed", "homosex"]}
SPOT_PLAN = [(1952.0, "schools"), (1974.0, "schools"), (1977.0, "abany"), (1998.0, "abany"), (2001.0, "homosex"), (2025.0, "homosex")]


def spot_at(yf):
    for (y0, a), (y1, b) in zip(SPOT_PLAN, SPOT_PLAN[1:]):
        if y0 <= yf <= y1:
            return a, b, smooth(clamp((yf - y0) / max(y1 - y0, 1e-9))) if a != b else 0.0
    return SPOT_PLAN[-1][1], SPOT_PLAN[-1][1], 0.0


def draw(ctx, meta, s, dust, yf, spot, scale):
    year = int(yf)
    if spot == "auto":
        sa, sb, sk = spot_at(yf)
        spot = sa if sk < 0.5 else sb
    pres = _at(s["present"], yf); alive = pres > 0.02
    kd = clamp(yf - 2015.5)                         # party: ANES through 2016, GSS after (1-yr crossfade)
    m_dem = (1 - kd) * np.nan_to_num(_at(s["M_dem"], yf)) + kd * np.nan_to_num(_at(s["M_dem_g"], yf))
    m_y, yk = _ymargin(s, yf); m_s = _at(s[f"M_{spot}"], yf)
    ok = alive
    race = s["race"][ok]
    xq = _probit_rank(-m_dem[ok])                   # left = most Democratic
    cx, cy, sx, sy = 600, 580, 190, 120
    # vertical position by lens, morphing between lenses
    la, lb, lk = lens_at(yf)
    jit = np.random.default_rng(3).uniform(-1, 1, len(s["race"]))[ok]
    shares = np.array([(race == g).mean() for g in (1, 2, 3)])
    lanes = {1: (cy - 130, 110), 2: (cy + 70, 62), 3: (cy + 205, 48)}  # centre, half-height
    def ypos(lens):
        if lens == "trust": return cy - 2.6 * np.tanh(np.nan_to_num(m_y[ok]) / 2.6) * sy
        if lens == "relig": return cy - np.clip(_probit_rank(_at(s["G"], yf)[ok]), -2.6, 2.6) * sy
        c = np.array([lanes[g][0] for g in race]); hh = np.array([lanes[g][1] for g in race])
        return c + jit * hh
    Y = ypos(la) * (1 - lk) + ypos(lb) * lk
    X = cx + xq * sx
    ms = m_s[ok]
    col = np.where(np.isnan(ms)[:, None], np.array([0.55, 0.57, 0.62]), diverge(np.nan_to_num(np.clip(ms / 1.6, -1, 1))))
    conv = np.where(np.isnan(ms), 0.5, 0.35 + 0.65 * np.minimum(np.abs(np.nan_to_num(ms)) / 1.8, 1))
    cv = Canvas(scale)
    cv.points(X, Y, col, 3.6 * pres[ok] * conv, size=6.0)
    # event fronts: a luminous band sweeps across the cloud after each event
    for ey, el in EVENTS:
        p = (yf - ey) / 0.55
        if 0 <= p <= 1:
            fx = 110 + p * 980
            n_ = 900; yy = np.linspace(330, 900, n_)
            for k in range(16):
                cv.points(np.full(n_, fx - k * 4), yy, np.tile(np.array([[0.95, 0.95, 1.0]]), (n_, 1)),
                          np.full(n_, 0.22 * (1 - k / 16) ** 2 * math.sin(math.pi * p)), size=2.0)
    cv.blit(ctx, exposure=1.1, glow_amt=0.55)
    share_dem = (m_dem[ok] > 0).mean(); xd = cx + norm.ppf(share_dem) * sx
    line(ctx, xd, 300, xd, 890, MUTED, 0.45, 1.2, dash=[5, 6])
    text(ctx, "← Democrat", xd - 14, 930, 28, MUTED, 1, SANS_L, anchor="r"); text(ctx, "Republican →", xd + 14, 930, 28, MUTED, 1, SANS_L)
    # on-cloud labels for the current lens (no legend)
    for lens, a in ((la, 1 - lk), (lb, lk)):
        if a <= 0.02: continue
        if lens == "race":
            for g, lab in ((1, "white"), (2, "Black")):
                c, hh = lanes[g]
                dg = (m_dem[ok][race == g] > 0).mean()
                text(ctx, f"{lab}: {100 * dg:.0f}% Democrat", 64, c + 10, 30, INK, a, SANS_L)
        elif lens == "relig":
            text(ctx, "↑ more religious", 64, cy - 1.9 * sy, 30, INK, a, SANS_L)
        else:
            text(ctx, f"↑ {SHORT.get(yk, yk)}", 64, cy - 1.9 * sy, 30, INK, a, SANS_L)
    # header: year, one headline, one key line
    text(ctx, f"{year}", 64, 118, 72, INK, 1, MONO)
    era = la if lk < 0.5 else lb
    ha = 1 - 2 * min(lk, 1 - lk) if la != lb else 1.0
    text(ctx, HEADLINE[era], 300, 92, 36, INK, ha, SANS)
    pos = POSITIVE.get(spot, SHORT.get(spot, spot))
    asked = not np.all(np.isnan(ms))
    xk = text(ctx, "dot = a simulated adult · colour:", 300, 136, 28, MUTED, 1, SANS_L)
    xk = 300 + xk + 18
    dot(ctx, xk, 126, 8, diverge1(0.9), 1); xk += 16
    xk += text(ctx, pos, xk, 136, 28, MUTED, 1, SANS_L) + 22
    dot(ctx, xk, 126, 8, diverge1(-0.9), 1); xk += 16
    text(ctx, "not" + ("" if asked else " (grey: not yet asked)"), xk, 136, 28, MUTED, 1, SANS_L)
    # event: one line
    aft = aftermath(meta)
    recent = [e for e in EVENTS if 0 <= yf - e[0] <= 2.8]
    if recent:
        ey, el = recent[-1]
        a = clamp((yf - ey) / 0.3) * clamp((2.8 - (yf - ey)) / 0.4)
        top, n_m, lines_ = aft[ey]
        hot = top is not None and top <= 0.05
        xe = 300 + text(ctx, f"{int(ey)} {el}", 300, 204, 30, GOLD, a, SANS) + 18
        b2 = a * clamp((yf - ey - 0.4) / 0.3)
        if n_m == 0: msg = "too recent to judge"
        elif hot:
            txt = lines_[0][0]
            msg = f"→ {txt.rsplit(' (', 1)[0]} pts, a top-{max(1, round(100 * top))}% move"
            if ey == 2020.2: msg += " (partly GSS going online)"
        else: msg = "→ nothing bigger than an ordinary year"
        text(ctx, msg, xe, 204, 30, INK if hot else MUTED, b2, SANS_L)
    window(ctx, meta, yf, era)
    tag(ctx, "MODEL", "SIMULATED POPULATION", "fitted to ANES + GSS · right panel and events: DATA", 1.0)


def still(year, spot="homosex", scale=1.0):
    meta, s, dust = load()
    surf, ctx = surface(scale)
    draw(ctx, meta, s, dust, float(year), spot, scale)
    surf.flush()
    p = os.path.join(OUT, f"act4_{year}_{spot}.png"); surf.write_to_png(p); return p


def timeline(fps=30, base=2.4):
    """year as a function of frame: constant speed, slowing to ~1/4 around each event front."""
    ys, y = [], 1952.0
    while y < 2024.0:
        ys.append(y)
        slow = max([math.exp(-0.5 * ((y - e - 0.9) / 0.9) ** 2) for e, _ in EVENTS] + [0])
        y += base * (1 - 0.75 * slow) / fps
    return ys + [2024.0] * (2 * fps)


def anim(spot="auto", scale=0.5, fps=30):
    import subprocess
    meta, s, dust = load()
    w, h = int(W * scale), int(H * scale)
    p = os.path.join(OUT, f"act4_preview_{spot}.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    for yf in timeline(fps):
        surf, ctx = surface(scale)
        draw(ctx, meta, s, dust, yf, spot, scale)
        surf.flush(); ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); ff.wait(); return p


def window(ctx, meta, year, era="trust", x0=1200, y0=170, w=650):
    """THE RECORD: three survey series for the current era, large, labelled in place."""
    text(ctx, "SURVEY RECORD", x0, y0 - 40, 28, MUTED, 1, MONO, track=2)
    def X(yr): return x0 + w * (yr - 1952) / (2024 - 1952)
    rows = WINDOW_PLAN[era]
    for k_i, k in enumerate(rows):
        yy = y0 + k_i * 250
        if k == "rho":
            sh = {int(a): v for a, v in meta["rho_fg"].items()}; lab = "Religion–party link (correlation)"
            def Y(v): return yy + 200 - 150 * v / 0.3
            fmt = lambda v: f"r {v:+.2f}"
        else:
            b = meta["beliefs"][k]; sh = {int(a): v for a, v in b["share"].items()}
            lab = "Democrat (share of partisans)" if k.startswith("dem") else b["label"]
            def Y(v): return yy + 200 - 150 * v          # 0-100% on a fixed scale: heights compare across rows
            fmt = lambda v: f"{100 * v:.0f}%"
        text(ctx, lab, x0, yy + 24, 30, INK, 0.95, SANS_L)
        ys = sorted(sh); vs = [sh[y] for y in ys]
        line(ctx, x0, Y(0), x0 + w, Y(0), DIM, 0.8, 1)
        ctx.set_source_rgba(*hexc(INK, 0.16)); ctx.set_line_width(2.0)      # the whole record, faint
        for i, (a, v) in enumerate(zip(ys, vs)): (ctx.line_to if i else ctx.move_to)(X(a), Y(v))
        ctx.stroke()
        ctx.set_source_rgba(*hexc(INK, 0.9)); ctx.set_line_width(2.6)
        first = True
        for a, v in zip(ys, vs):
            if a > year: break
            (ctx.move_to if first else ctx.line_to)(X(a), Y(v)); first = False
        ctx.stroke()
        past = [y for y in ys if y <= year]
        if past:
            v = sh[past[-1]]
            dot(ctx, X(past[-1]), Y(v), 4.5, INK, 1)
            text(ctx, fmt(v), X(past[-1]) + 12, Y(v) + 10, 30, INK, 1, MONO)
    for yr in (1960, 1980, 2000, 2020):
        text(ctx, str(yr), X(yr), y0 + 750, 26, MUTED, 0.8, MONO, anchor="c")
    for ey, el in EVENTS:
        a = max(0, 1 - (year - ey) / 2.8) if ey <= year else 0
        if a > 0: line(ctx, X(ey), y0 + 40, X(ey), y0 + 710, GOLD, 0.6 * a, 1.5)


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
    elif sys.argv[1] == "anim": print(anim(*(sys.argv[2:3] or ["auto"])))
    else: print(still(int(sys.argv[2]), *(sys.argv[3:4] or ["homosex"])))
