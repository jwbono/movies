"""Act V prototype: the pull-back. The instrument changes and the evidence thins.

  surveys (1935-)  ->  roll calls (1789-)  ->  words in print (1800-2019)  ->  Seshat (-10,000)

  python -m v2.act5 still <t>       -> v2/out/act5_<t>.png  (t = seconds into the act)
  python -m v2.act5 anim            -> v2/out/act5_preview.mp4
"""
import json, math, os, subprocess, sys
import numpy as np, cairo
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.core import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D, OUT = os.path.join(ROOT, "v2", "data"), os.path.join(ROOT, "v2", "out")
X0, X1, NOW = 120, 1840, 2025.0
PA_C, PA_S = 420, 165              # congress panel: centre, px per DW-NOMINATE unit
PB_T, PB_B = 650, 900              # lower panel
DUR = 108.0
FEAT = [("duty", BLUE), ("rights", CORAL), ("god", GOLD), ("slavery", INK), ("honour", "#8FB7A0"), ("honor", "#8FB7A0")]


def load():
    c = np.load(os.path.join(D, "congress.npz")); cs = json.load(open(os.path.join(D, "congress.json")))
    ng = json.load(open(os.path.join(D, "ngram.json")))
    se = json.load(open(os.path.join(ROOT, "data", "seshat.json")))
    bl = json.load(open(os.path.join(D, "beliefs.json")))
    rng = np.random.default_rng(5)
    jx = c["year"] + rng.uniform(0, 2, len(c["year"]))
    yrs = np.array(ng["years"])
    sm = {w: np.convolve(np.pad(np.array(v), 2, mode="edge"), np.ones(5) / 5, "valid") for w, v in ng["per_million"].items()}
    n_survey = np.mean([np.mean(list(b["n"].values())) for k, b in bl["beliefs"].items() if k in ("dem", "dem_g")])
    st = {s["year"]: s for s in cs}
    return dict(bl=bl, c=c, cs=cs, st=st, jx=jx, ng=ng, yrs=yrs, sm=sm, se=se, n_survey=n_survey,
                row={n: i for i, n in enumerate(se["ngas"])})


def span(t):
    """years visible across the axis: 90 -> 240 -> 12,500, log-interpolated."""
    if t < 3: return 90.0
    if t < 8: return math.exp(lerp(math.log(90), math.log(240), smooth((t - 3) / 5)))
    if t < 62: return 240.0
    return math.exp(lerp(math.log(240), math.log(12500), smooth(clamp((t - 62) / 8))))


def X(year, S):
    return X1 - (NOW - np.asarray(year, float)) / S * (X1 - X0)


def ticks(S):
    for step in (10, 25, 50, 100, 250, 500, 1000, 2000):
        if S / step <= 9: break
    y = math.ceil((NOW - S) / step) * step
    while y <= NOW:
        yield y
        y += step


CARDS = [
    (0.5, 5.0, ["Act IV: 75 years of surveys", "the public, asked directly (Gallup from 1935, ANES from 1948)"]),
    (5.6, 13.0, ["Before polls, other witnesses.", "Roll calls: every member of Congress since 1789",
                 "height = voting record, left to right (DW-NOMINATE)"]),
    (13.4, 20.0, ["{ov1840}–{ov1850} members sit between the parties", "in the 1840s–50s; the Whigs are gone by 1855"]),
    (20.4, 27.0, ["1890s–1910s: almost no overlap", "party gap {g1895:.2f}, close to today's {g2025:.2f}"]),
    (27.4, 34.0, ["1930s–70s: {ovmid0}–{ovmid1} members between the parties", "2005 on: none"]),
    (34.4, 40.0, ["Witnesses: ~540 elites. Votes, not beliefs,", "and 'left–right' meant different issues in 1850 and 2020"]),
    (40.4, 47.0, ["Words in print, 1800–2019 (Google Books)", "{v1850:,} volumes in 1850 → {v2000:,} in 2000"]),
    (47.4, 53.0, ["'duty' falls, 'rights' rises", "they cross in {xdr}"]),
    (53.4, 58.0, ["'honour' → 'honor' ({xhh}): not a change of heart,", "mostly a change in whose books are in the library"]),
    (58.4, 62.5, ["'God' falls 7× to {gmin}, then triples", "a word count can't tell belief from what got scanned"]),
    (63.0, 70.0, ["Pull back further: no votes, no print", "only what historians can code"]),
    (70.4, 79.0, ["Moralizing gods, 30 world regions", "one expert reading per region per century"]),
    (79.4, 88.0, ["{nu} of {nz} 'absent' readings were 'unknown' in the source", "the 2019 headline result was retracted in 2021"]),
]


def facts(d):
    st, yrs, sm = d["st"], d["yrs"], d["sm"]
    ov = lambda a, b: [st[y]["overlap"] for y in st if a <= y <= b]
    first = lambda m: int(yrs[np.where(m & (yrs > 1802))[0][0]])
    return dict(ov1840=min(ov(1839, 1853)), ov1850=max(ov(1839, 1853)), g1895=st[1895]["gap"], g2025=st[2025]["gap"],
                ovmid0=min(ov(1937, 1979)), ovmid1=max(ov(1937, 1979)),
                v1850=d["ng"]["volumes"][50], v2000=d["ng"]["volumes"][200],
                xdr=first(sm["rights"] > sm["duty"]), xhh=first(sm["honor"] > sm["honour"]),
                gmin=int(yrs[np.argmin(sm["god"][:212])]),
                nu=d["se"]["n_unknown_as_zero"], nz=d["se"]["n_zero"])


def card(ctx, t, F):
    for t0, t1, lines in CARDS:
        a = fade(t, t0, t1, 0.5, 0.5)
        if a <= 0: continue
        for i, s in enumerate(lines):
            text(ctx, s.format(**F), 1856, 92 + 44 * i, 34 if i == 0 else 28, INK if i == 0 else MUTED, a,
                 SANS if i == 0 else SANS_L, anchor="r")


def instrument(t):
    if t < 5.5: return "SURVEYS", "the public"
    if t < 40.2: return "ROLL CALLS", "elected elites"
    if t < 62.8: return "WORDS IN PRINT", "published authors"
    return "CODED HISTORY", "expert reconstructions"


def draw(ctx, t, d, F, scale):
    S = span(t)
    pull = smooth(clamp((t - 62) / 8))              # 0 -> 1 as we leave the written record
    bk = smooth(clamp((t - 40.6) / 1.5)) * (1 - pull)            # books take the stage
    cv = Canvas(scale)
    # --- congress cloud
    c = d["c"]
    ca = smooth(clamp((t - 4.0) / 2.0)) * (1 - 0.85 * pull) * (1 - 0.92 * bk)
    xs = X(d["jx"], S)
    ok = xs >= X0
    side = c["side"][ok]
    col = np.where((side == -1)[:, None], np.array(rgb(BLUE)), np.where((side == 1)[:, None], np.array(rgb(CORAL)),
                                                                            np.array([0.6, 0.62, 0.66])))
    sq = lerp(1.0, 0.55, pull)
    cv.points(xs[ok], PA_C - c["d1"][ok] * PA_S * sq, col, 0.55 * ca, size=3.0)
    # --- seshat
    se = d["se"]; sa = smooth(clamp((t - 66) / 3))
    if sa > 0:
        n_r = len(se["ngas"])
        for r in se["rows"]:
            x = float(X(r["t"], S)); y = 236 + (PB_B - 236) * (d["row"][r["nga"]] + 0.5) / n_r
            rad = 2.0 + 7.0 * r["sc"]
            if r["s"] == 1: cv.points([x], [y], np.array(rgb(INK)), [1.4 * sa * rad / 4], size=rad)
            elif r["s"] == 0 or t < 80: cv.points([x], [y], np.array([0.45, 0.48, 0.53]), [1.0 * sa * rad / 4], size=rad)
    cv.blit(ctx, exposure=1.0, glow_amt=0.5)
    # survey era band
    xa = max(X0, float(X(1935, S)))
    ctx.set_source_rgba(*hexc(INK, 0.03)); ctx.rectangle(xa, 220, X1 - xa, 700); ctx.fill()
    text(ctx, "surveys", (xa + X1) / 2, 246, 28, MUTED, 0.9 * (1 - pull), SANS_L, anchor="c")
    # Civil War
    if S < 1000:
        a, b = X(1861, S), X(1865, S)
        ctx.set_source_rgba(*hexc(CORAL, 0.045)); ctx.rectangle(a, 220, b - a, 700); ctx.fill()
        text(ctx, "Civil War", (a + b) / 2, 246, 28, MUTED, 0.8 * clamp((t - 6) / 2) * (1 - pull), SANS_L, anchor="c")
    # survey record (Act IV's window), squeezed right as we pull back
    sva = lerp(1.0, 0.0, smooth(clamp((t - 3) / 3)))
    if sva > 0.01:
        for k, colr, lab, at in (("trust", INK, "trust the federal government", 0), ("homosex", CORAL, "same-sex relations not wrong", -1)):
            bb = d["bl"]["beliefs"][k]; ys = sorted(int(y) for y in bb["share"])
            ctx.set_source_rgba(*hexc(colr, 0.85 * sva)); ctx.set_line_width(2.6)
            for i, y in enumerate(ys):
                xx = float(X(y, S)); yy = 840 - 560 * bb["share"][str(y)]
                (ctx.move_to if i == 0 else ctx.line_to)(xx, yy)
            ctx.stroke()
            y = ys[at]
            text(ctx, f"{lab}: {100 * bb['share'][str(y)]:.0f}% ({y})", float(X(y, S)), 840 - 560 * bb["share"][str(y)] - 22, 28, colr,
                 sva, SANS_L, anchor="l" if at == 0 else "r")
        text(ctx, "share of the public agreeing", X0 + 4, 300, 28, MUTED, sva, SANS_L)
    if sa > 0:
        pulse = clamp((t - 80) / 1.0)
        n_r = len(se["ngas"])
        for r in se["rows"]:
            if r["s"] != -1: continue
            x = float(X(r["t"], S)); y = 236 + (PB_B - 236) * (d["row"][r["nga"]] + 0.5) / n_r
            ring(ctx, x, y, 2.0 + 7.0 * r["sc"], CORAL if pulse > 0 else "#8A919C", sa * max(0.0, pulse) * 0.9, 1.5)
        lab = sa * fade(t, 70, 92, 1, 1)
        dot(ctx, 130, 206, 7, INK, lab); text(ctx, "gods present", 146, 216, 28, MUTED, lab, SANS_L)
        dot(ctx, 360, 206, 7, "#737A86", lab); text(ctx, "coded absent", 376, 216, 28, MUTED, lab, SANS_L)
        if t > 80:
            ctx.new_path(); ring(ctx, 600, 206, 7, CORAL, lab); text(ctx, "'unknown' in the source", 616, 216, 28, CORAL, lab, SANS_L)
    # party labels + mean lines
    la = ca * (1 - pull) * (1 - bk)
    if la > 0.02:
        for side_, key, colr in ((-1, "mL", BLUE), (1, "mR", CORAL)):
            ctx.set_source_rgba(*hexc(colr, 0.9 * la)); ctx.set_line_width(2.2)
            first = True
            for s in d["cs"]:
                xx = float(X(s["year"] + 1, S))
                if xx < X0: continue
                yy = PA_C - s[key] * PA_S
                (ctx.move_to if first else ctx.line_to)(xx, yy); first = False
            ctx.stroke()
        for yr, nm, k in ((1797, "Federalist", "mR"), (1797, "Dem.-Republican", "mL"), (1843, "Whig", "mR"), (1843, "Democrat", "mL"),
                          (1881, "Republican", "mR"), (1881, "Democrat", "mL")):
            if S > 200:
                s = d["st"][yr]
                text(ctx, nm, float(X(yr, S)), PA_C - s[k] * PA_S + (-18 if k == "mR" else 34), 28,
                     CORAL if k == "mR" else BLUE, la * clamp((t - 8) / 2), SANS_L, anchor="c")
        text(ctx, "right ↑", X0 + 4, PA_C - 1.0 * PA_S, 28, MUTED, la, SANS_L)
        text(ctx, "left ↓", X0 + 4, PA_C + 1.0 * PA_S + 10, 28, MUTED, la, SANS_L)
    # lower panel: overlap (roll-call phase) -> words (print phase)
    oa = fade(t, 9, 40.6, 1.0, 1.0) * (1 - pull)
    if oa > 0:
        mx = 400.0
        for s in d["cs"]:
            xx = float(X(s["year"] + 1, S))
            if xx < X0: continue
            h = (PB_B - PB_T) * min(s["overlap"], mx) / mx
            ctx.set_source_rgba(*hexc(INK, 0.55 * oa)); ctx.rectangle(xx - 2, PB_B - h, 4, h); ctx.fill()
        text(ctx, "members between the parties", X0 + 4, PB_T - 10, 28, MUTED, oa, SANS_L)
    wa = smooth(clamp((t - 40.6) / 1.5)) * (1 - 0.65 * pull)
    if wa > 0:
        yrs = d["yrs"]
        pbt = lerp(PB_T, 300, bk)
        def PY(v): return PB_B - (PB_B - pbt) * (math.log10(max(v, 1)) / 3.0)
        for gv in (1, 10, 100, 1000):
            yy = PY(gv); line(ctx, X0, yy, X1, yy, DIM, 0.6 * wa * (1 - pull), 1)
            text(ctx, f"{gv:,}", X0 - 10, yy + 8, 28, MUTED, wa * (1 - pull), MONO, anchor="r")
        text(ctx, "per million words (log scale)", X0 + 4, pbt - 14, 28, MUTED, wa * (1 - pull), SANS_L)
        hi = {"duty": (47, 53), "rights": (47, 53), "honour": (53, 58), "honor": (53, 58), "god": (58, 62.5), "slavery": (41, 47)}
        labs = []
        for w, colr in FEAT:
            h0, h1 = hi[w]
            emph = fade(t, h0, h1 + 0.5, 0.6, 0.6)
            al = wa * (0.35 + 0.65 * emph) if t < 62.5 else wa * 0.6
            v = d["sm"][w]; xs_ = X(yrs, S)
            ctx.set_source_rgba(*hexc(colr, al)); ctx.set_line_width(1.6 + 2.0 * emph)
            if w == "honour": ctx.set_dash([7, 5])
            first = True
            for xx, vv in zip(xs_, v):
                if xx < X0: continue
                (ctx.move_to if first else ctx.line_to)(xx, PY(vv)); first = False
            ctx.stroke(); ctx.set_dash([])
            labs.append([PY(v[-1]), w, colr, al, float(xs_[-1]) + 8])
        labs.sort()
        for i in range(1, len(labs)):
            labs[i][0] = max(labs[i][0], labs[i - 1][0] + 30)
        if pull < 0.1:
            for yy, w, colr, al, lx in labs:
                text(ctx, w if w != "god" else "God", lx, yy + 8, 28, colr, al, SANS_L)
    # axis
    for yv in ticks(S):
        xx = float(X(yv, S))
        line(ctx, xx, 915, xx, 925, MUTED, 0.8, 1.2)
        lab = f"{-yv:,} BCE" if yv < 0 else (f"{yv}" if yv > 0 else "1 CE")
        text(ctx, lab, xx, 958, 28, MUTED, 0.9, MONO, anchor="c")
    line(ctx, X0, 920, X1, 920, MUTED, 0.6, 1.2)
    # instrument + caption
    nm, who = instrument(t)
    text(ctx, nm, 64, 110, 56, INK, 1, MONO)
    text(ctx, f"witnesses: {who}", 64, 156, 28, MUTED, 1, SANS_L)
    card(ctx, t, F)
    ladder(ctx, t, d)
    src = "Voteview DW-NOMINATE · Google Books Ngram 2020 · Seshat (Whitehouse et al. 2019; Beheim et al. 2021)"
    tag(ctx, "DATA", nm, "no model in this act", 1.0)
    cite(ctx, src, 0.9, y=H - 24)


def ladder(ctx, t, d):
    a = smooth(clamp((t - 88.5) / 1.5))
    if a <= 0: return
    ctx.set_source_rgba(*hexc(BG, 0.95 * a)); ctx.rectangle(0, 180, W, 760); ctx.fill()
    text(ctx, "The further back, the fewer and stranger the witnesses", W / 2, 262, 40, INK, a, SANS, anchor="c")
    v = d["ng"]["volumes"]
    rows = [("Surveys", "1935 →", f"~{round(d['n_survey'], -2):,.0f} people per survey", "the public, sampled", "what people say they believe", d["n_survey"]),
            ("Roll calls", "1789 →", "~540 legislators", "elected elites", "how they vote", 540),
            ("Words in print", "1800 →", f"{v[0]:,} → {v[219]:,} volumes a year", "published authors", "words, not beliefs", None),
            ("Coded history", "10,000 BCE →", "30 regions, one reading a century", "expert coders", "reconstructions, many unknowns", 0.3)]
    hdr = ["", "since", "readings", "whose", "what it measures"]
    xs = [120, 420, 700, 1170, 1440]
    for i, h in enumerate(hdr):
        text(ctx, h, xs[i], 350, 28, MUTED, a, SANS_L)
    for j, r in enumerate(rows):
        k = smooth(clamp((t - 90 - 1.6 * j) / 1.0)) * a
        y = 430 + 110 * j
        text(ctx, r[0], xs[0], y, 34, INK, k, SANS)
        for i in range(1, 5): text(ctx, r[i], xs[i], y, 28, INK if i == 2 else MUTED, k, SANS_L if i != 1 else MONO)
        line(ctx, 140, y + 36, 1780, y + 36, DIM, k * 0.7, 1)
    text(ctx, "every step back trades people for proxies", W / 2, 890, 30, CORAL, smooth(clamp((t - 98) / 1.0)) * a, SANS_L, anchor="c")


def surface(scale):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W * scale), int(H * scale))
    ctx = cairo.Context(surf); setup_ctx(ctx, scale); paint_bg(ctx)
    return surf, ctx


def still(t, scale=1.0):
    d = load(); F = facts(d)
    surf, ctx = surface(scale); draw(ctx, float(t), d, F, scale)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"act5_{float(t):05.1f}.png"); surf.write_to_png(p); return p


def anim(scale=0.5, fps=30):
    d = load(); F = facts(d)
    w, h = int(W * scale), int(H * scale)
    p = os.path.join(OUT, "act5_preview.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    for i in range(int(DUR * fps)):
        surf, ctx = surface(scale); draw(ctx, i / fps, d, F, scale)
        surf.flush(); ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); ff.wait(); return p


if __name__ == "__main__":
    if sys.argv[1] == "facts": print(facts(load()))
    elif sys.argv[1] == "still":
        for t in sys.argv[2:]: print(still(t))
    else: print(anim())
