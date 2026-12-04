"""Scene 6 — The story everyone tells. A: the seductive cascade over a Yellowstone topo.
B: rewind; confounders arrive; the tallest-tree sampling problem; a toy model run twice."""
from lib.core import *

LAMAR = (-110.24, 44.92)     # Crystal Creek acclimation pen area, Lamar Valley (approximate)
NODES = [("WOLVES", "▲"), ("ELK", "▼"), ("ASPEN & WILLOW", "▲"), ("BEAVERS", "▲"), ("RIVERS", "~")]
CONF = ["Human hunting, north of the park", "Cougars", "Grizzly bears", "Drought"]


def toy_model():
    yrs = np.linspace(1995, 2020, 251); dt_ = yrs[1] - yrs[0]
    W = 1 / (1 + np.exp(-(yrs - 2000) / 1.6))                  # wolves (index)
    drought = 0.5 + 0.5 * np.sin((yrs - 1999) / 3.0) ** 2        # toy
    hunt = np.clip(1 - (yrs - 1995) / 18, 0.15, 1)               # harvest declines over time (toy)
    big = 0.35 + 0.65 / (1 + np.exp(-(yrs - 2001) / 2.5))        # bears & cougars (toy)
    # Story B: the total extra mortality split among causes
    mB = 0.10 * W + 0.085 * hunt + 0.045 * big + 0.03 * drought * big
    # Story A: identical total, all of it credited to wolves
    mA = mB.copy()
    def run(m):
        E = np.zeros_like(yrs); E[0] = 1.0
        for i in range(1, len(yrs)):
            e = E[i - 1]
            E[i] = e + dt_ * (0.16 * e * (1 - e / 1.05) - m[i - 1] * e)
        return E
    EA, EB = run(mA), run(mB)
    asp = 1 / (1 + np.exp((EA - 0.55) / 0.08))
    shares = np.array([np.mean(0.10 * W), np.mean(0.085 * hunt), np.mean(0.045 * big * 0.55), np.mean(0.045 * big * 0.45), np.mean(0.03 * drought * big)])
    shares = shares / shares.sum()
    return yrs, EA, EB, asp, shares


def setup(sc):
    rng = np.random.default_rng(66)
    # aspen glyphs in the northern range (bloom), elk herd
    aspen = np.stack([rng.uniform(-110.95, -109.95, 260), rng.uniform(44.82, 45.08, 260)], -1)
    aspen_t = np.sort(rng.uniform(0, 1, 260))
    elk = np.stack([rng.normal(-110.35, 0.22, 90), rng.normal(44.95, 0.06, 90)], -1)
    wolves = np.stack([rng.normal(-110.3, 0.25, 14), rng.normal(44.93, 0.07, 14)], -1)
    # aspen stands for the sampling grid: 8 stands x 26 saplings, heights in metres (illustrative)
    stands = [np.sort(rng.lognormal(mean=0.05, sigma=0.55, size=26))[rng.permutation(26)] for _ in range(8)]
    pick_rand = [rng.choice(26, 5, replace=False) for _ in range(8)]
    yrs, EA, EB, asp, shares = toy_model()
    return {"cam": Cam(-110.05, 44.66, 0.102, lat_ref=44.6), "aspen": aspen, "aspen_t": aspen_t, "elk": elk,
            "wolves": wolves, "stands": stands, "rand": pick_rand, "toy": (yrs, EA, EB, asp, shares)}


def anim_time(t, b):
    """Part A plays forward; the rewind runs it backwards; afterwards it stays at the start."""
    if t < b["rewind0"]: return t, 0.0
    if t < b["rewind1"]:
        x = ease(t, b["rewind0"], b["rewind1"])
        return lerp(b["rewind0"], 0.0, x), x
    return 0.0, 1.0


def node(ctx, x, y, name, arrow, a, color=INK, acolor=EMBER, size=34, w=None):
    if a <= 0.01: return
    font(ctx, size, SANS)
    tw = ctx.text_extents(name)[4]
    ww = w or (tw + 90)
    ctx.set_source_rgba(*hexc("#0A0D11", 0.78 * a)); rounded(ctx, x - ww / 2, y - 34, ww, 62, 10); ctx.fill()
    ctx.set_source_rgba(*hexc(acolor, 0.55 * a)); ctx.set_line_width(1.3); rounded(ctx, x - ww / 2, y - 34, ww, 62, 10); ctx.stroke()
    text(ctx, name, x - 18, y + 10, size, color, a, SANS, anchor="c")
    text(ctx, arrow, x + tw / 2 + 8, y + 10, size, acolor, a, SANS)


def arrow(ctx, x0, y0, x1, y1, prog, a, color=EMBER, width=2.2):
    if prog <= 0 or a <= 0: return
    x1p, y1p = lerp(x0, x1, prog), lerp(y0, y1, prog)
    ctx.set_source_rgba(*hexc(color, a)); ctx.set_line_width(width)
    ctx.move_to(x0, y0); ctx.line_to(x1p, y1p); ctx.stroke()
    ang = math.atan2(y1 - y0, x1 - x0)
    if prog > 0.95:
        for s in (1, -1):
            ctx.move_to(x1p, y1p); ctx.line_to(x1p - 14 * math.cos(ang + s * 0.42), y1p - 14 * math.sin(ang + s * 0.42))
        ctx.stroke()


def draw_map(ctx, t, ta, rw, sc, st, q, dim):
    b = sc["beats"]; cam = st["cam"]
    draw_terrain(ctx, cam, ("yell",), 1.0, q)
    from lib.core import vec, poly
    for r in vec()["parks"].get("Yellowstone", []):
        poly(ctx, cam, r, close=True)
    ctx.set_source_rgba(*hexc(BONE, 0.35)); ctx.set_line_width(1.4); ctx.set_dash([6, 6]); ctx.stroke(); ctx.set_dash([])
    draw_water(ctx, cam, 0.9)
    px, py = cam.xy(-110.55, 44.33)
    text(ctx, "Y E L L O W S T O N E", px, py, 30, BONE, 0.55, SANS_L, anchor="c")
    nx, ny = cam.xy(-110.45, 45.13)
    text(ctx, "northern range", nx, ny, 28, MUTED, 0.8, SANS_L, anchor="c")
    bloom = smooth(ramp(ta, b["chain0"] + 3, b["chain1"] + 4))
    # warm, lush glow (part A only)
    if bloom > 0.01:
        gx, gy = cam.xy(-110.4, 44.95)
        g = cairo.RadialGradient(gx, gy, 0, gx, gy, 900)
        c = hexc(ASPEN)
        g.add_color_stop_rgba(0, c[0], c[1], c[2], 0.16 * bloom); g.add_color_stop_rgba(1, c[0], c[1], c[2], 0)
        ctx.set_source(g); ctx.paint()
    # elk: many and dense, then fewer and scattered
    elk_left = 1 - 0.6 * smooth(ramp(ta, b["chain0"] + 1.5, b["chain0"] + 5))
    n = len(st["elk"])
    for i, (lo, la) in enumerate(st["elk"]):
        if i / n > elk_left: continue
        jx = 0.05 * math.sin(i * 1.3 + ta * 0.3) * (1 + 2 * (1 - elk_left))
        x, y = cam.xy(lo + jx, la + 0.02 * math.cos(i + ta * 0.25))
        ctx.set_source_rgba(*hexc(BONE, 0.75)); ctx.arc(x, y, 2.6, 0, 6.283); ctx.fill()
    # aspen bloom: gold glyphs sprout
    for i, ((lo, la), k) in enumerate(zip(st["aspen"], st["aspen_t"])):
        a = smooth(ramp(bloom, k * 0.9, k * 0.9 + 0.1))
        if a < 0.01: continue
        x, y = cam.xy(lo, la)
        hgt = 5 + 9 * a
        ctx.set_source_rgba(*hexc(ASPEN, 0.85 * a)); ctx.set_line_width(1.4)
        ctx.move_to(x, y); ctx.line_to(x, y - hgt); ctx.stroke()
        ctx.arc(x, y - hgt - 2.5, 2.8 * a, 0, 6.283); ctx.fill()
    # a stylized river (Lamar) bending into meanders
    mx = smooth(ramp(ta, b["chain1"] - 1.5, b["chain1"] + 5))
    if bloom > 0.01:
        xs = np.linspace(-110.55, -110.0, 120)
        ys = 44.88 + (xs + 110.55) * 0.12 + 0.012 * mx * np.sin((xs + 110.55) * 48) + 0.004 * np.sin((xs + 110.55) * 13)
        pts = cam.xya(np.stack([xs, ys], -1))
        for wd, al in ((8, 0.10), (3.5, 0.3), (1.8, 0.95)):
            ctx.set_source_rgba(*hexc(ASPEN, al * bloom)); ctx.set_line_width(wd)
            ctx.move_to(*pts[0])
            for p in pts[1:]: ctx.line_to(*p)
            ctx.stroke()
    # wolves
    wa = smooth(ramp(ta, 1.5, b["chain0"] + 1))
    for i, (lo, la) in enumerate(st["wolves"]):
        spread = smooth(ramp(ta, 2.0, b["chain1"]))
        x, y = cam.xy(lerp(LAMAR[0], lo, spread) + 0.03 * math.sin(ta * 0.5 + i), lerp(LAMAR[1], la, spread))
        glow_dot(ctx, x, y, 4.5, alpha=wa, halo=3.5)
    mx_, my_ = cam.xy(*LAMAR)
    ma = smooth(ramp(t, 0.8, 2.0)) * (1 - smooth(ramp(t, b["conf0"] - 1, b["conf0"] + 1)))
    ring_pulse(ctx, mx_, my_, 14, ma)
    text(ctx, "1995 · 14 wolves", mx_ + 22, my_ - 46, 32, EMBER, ma, MONO, glow=EMBER)
    text(ctx, "1996 · 17 more", mx_ + 22, my_ - 10, 28, MUTED, ma, MONO)
    if dim > 0: fade_black(ctx, dim)


def frame(ctx, t, sc, st, q):
    b = sc["beats"]
    ta, rw = anim_time(t, b)
    dim = 0.55 * smooth(ramp(t, b["conf0"] - 1, b["conf0"] + 1)) + 0.4 * smooth(ramp(t, b["aspen0"] - 1, b["aspen0"]))
    if t < b["sim0"] + 1:
        draw_map(ctx, t, ta, rw, sc, st, q, min(dim, 0.95))
    else:
        ctx.set_source_rgba(*hexc(SLATE)); ctx.paint()
    # --- the chain (part A), and its rewind
    xA, ys = 1540, [190, 330, 470, 610, 750]
    chain_out = 1 - smooth(ramp(t, b["conf0"] - 0.5, b["conf0"] + 0.8))
    for i, (nm, ar) in enumerate(NODES):
        ti = b["chain0"] + i * 1.7
        a = smooth(ramp(ta, ti, ti + 0.6)) * chain_out
        node(ctx, xA, ys[i], nm, ar, a, w=420, acolor=ASPEN if i >= 2 else EMBER)
        if i:
            arrow(ctx, xA, ys[i - 1] + 30, xA, ys[i] - 36, smooth(ramp(ta, ti - 0.5, ti)), 0.8 * chain_out, color=ASPEN)
    if rw > 0 and rw < 1:   # rewind texture: scanlines + jitter
        for k in range(14):
            y = (k * 97 + t * 900) % H
            ctx.set_source_rgba(*hexc(INK, 0.05)); ctx.rectangle(0, y, W, 3); ctx.fill()
        text(ctx, "◀◀", W - 120, 160, 44, INK, 0.8, SANS)

    # --- part B: confounders into ELK, hydrology into willow
    bA = smooth(ramp(t, b["conf0"] - 0.3, b["conf0"] + 0.8)) * (1 - smooth(ramp(t, b["aspen0"] - 0.8, b["aspen0"])))
    if bA > 0.01:
        ex, ey = 1260, 330
        node(ctx, ex, 180, "WOLVES", "▲", bA, w=300)
        node(ctx, ex, ey, "ELK", "▼", bA, w=300)
        node(ctx, ex, 560, "ASPEN & WILLOW", "?", bA, acolor=ASPEN, w=380)
        arrow(ctx, ex, 210, ex, ey - 38, 1.0, 0.8 * bA)
        arrow(ctx, ex, ey + 30, ex, 520, 1.0, 0.8 * bA, color=ASPEN)
        for i, c in enumerate(CONF):
            ti = b["conf0"] + 4.5 + i * 1.6
            a = smooth(ramp(t, ti, ti + 0.6)) * bA
            cy = 210 + i * 70
            text(ctx, c, 820, cy + 10, 30, BONE, a, SANS_L, anchor="r")
            arrow(ctx, 840, cy, ex - 155, ey + (cy - ey) * 0.25, smooth(ramp(t, ti + 0.2, ti + 0.9)), 0.75 * a, color=BONE, width=1.8)
        # hydrology
        ha = smooth(ramp(t, b["hydro"], b["hydro"] + 0.8)) * bA
        text(ctx, "Stream incision:", 820, 640, 30, BONE, ha, SANS_L, anchor="r")
        text(ctx, "water table out of reach", 820, 678, 30, BONE, ha, SANS_L, anchor="r")
        arrow(ctx, 840, 650, ex - 195, 575, smooth(ramp(t, b["hydro"] + 0.3, b["hydro"] + 1.0)), 0.75 * ha, color=BONE, width=1.8)
        # cross-section inset
        ia = smooth(ramp(t, b["hydro"] + 1.0, b["hydro"] + 2.0)) * bA
        if ia > 0.01:
            x0, y0 = 1500, 470
            ctx.set_source_rgba(*hexc("#0A0D11", 0.75 * ia)); rounded(ctx, x0, y0, 360, 250, 8); ctx.fill()
            ctx.set_source_rgba(*hexc(BONE, 0.8 * ia)); ctx.set_line_width(2)
            ctx.move_to(x0 + 20, y0 + 110); ctx.line_to(x0 + 140, y0 + 110); ctx.line_to(x0 + 160, y0 + 190)
            ctx.line_to(x0 + 200, y0 + 190); ctx.line_to(x0 + 220, y0 + 110); ctx.line_to(x0 + 340, y0 + 110); ctx.stroke()
            ctx.set_source_rgba(*hexc(RIVER, 0.9 * ia)); ctx.rectangle(x0 + 162, y0 + 172, 36, 18); ctx.fill()
            ctx.set_source_rgba(*hexc("#5C8FB0", 0.8 * ia)); ctx.set_dash([5, 5]); ctx.set_line_width(1.4)
            ctx.move_to(x0 + 20, y0 + 175); ctx.line_to(x0 + 340, y0 + 175); ctx.stroke(); ctx.set_dash([])
            for wx in (x0 + 70, x0 + 280):   # short willows, roots stranded above the water table
                ctx.set_source_rgba(*hexc(ASPEN, 0.9 * ia)); ctx.set_line_width(2)
                ctx.move_to(wx, y0 + 110); ctx.line_to(wx, y0 + 82); ctx.stroke()
                ctx.arc(wx, y0 + 78, 7, 0, 6.283); ctx.fill()
                ctx.set_source_rgba(*hexc(ASPEN, 0.5 * ia)); ctx.set_line_width(1)
                for dx in (-8, 0, 8):
                    ctx.move_to(wx, y0 + 112); ctx.line_to(wx + dx, y0 + 136); ctx.stroke()
            text(ctx, "water table", x0 + 22, y0 + 205, 28, "#7FA7C2", ia, SANS_L)
            text(ctx, "after Marshall, Hobbs & Cooper 2013", x0 + 180, y0 + 240, 28, MUTED, ia * 0.9, SANS_L, anchor="c")

    # --- aspen sampling grid
    gA = smooth(ramp(t, b["aspen0"], b["aspen0"] + 1.0)) * (1 - smooth(ramp(t, b["sim0"] - 0.6, b["sim0"] + 0.2)))
    if gA > 0.01:
        rnd = smooth(ramp(t, b["aspen_rand"], b["aspen_rand"] + 1.0))
        tall_m, rand_m = [], []
        for si, hts in enumerate(st["stands"]):
            cx = 250 + (si % 4) * 420; cy = 420 + (si // 4) * 300
            ctx.set_source_rgba(*hexc(CONTOUR, gA)); ctx.set_line_width(1.2)
            ctx.move_to(cx - 170, cy); ctx.line_to(cx + 170, cy); ctx.stroke()
            top5 = set(np.argsort(hts)[-5:]); r5 = set(st["rand"][si])
            tall_m.append(np.mean(np.sort(hts)[-5:])); rand_m.append(np.mean(hts[list(r5)]))
            for k, h in enumerate(hts):
                x = cx - 160 + k * 12.8
                hp = 70 * h
                is_t, is_r = k in top5, k in r5
                hi = lerp(1.0 if is_t else 0.0, 1.0 if is_r else 0.0, rnd)
                base = 0.28
                col = lerp_col(ASPEN, BONE, rnd) if hi > 0.5 else ASPEN
                a = gA * (base + (1 - base) * hi)
                ctx.set_source_rgba(*hexc(col if hi > 0.5 else ASPEN, a)); ctx.set_line_width(2.2 if hi > 0.5 else 1.4)
                ctx.move_to(x, cy); ctx.line_to(x, cy - hp); ctx.stroke()
                ctx.arc(x, cy - hp - 3, 3.2 if hi > 0.5 else 2.2, 0, 6.283); ctx.fill()
            text(ctx, f"stand {si + 1}", cx, cy + 38, 28, MUTED, gA * 0.85, SANS_L, anchor="c")
        tm, rm = np.mean(tall_m), np.mean(rand_m)
        text(ctx, "tallest five young aspen per stand", 160, 150, 32, ASPEN, gA * (1 - 0.6 * rnd), SANS)
        text(ctx, f"mean {tm:.1f} m", 760, 150, 32, ASPEN, gA * (1 - 0.6 * rnd), MONO)
        text(ctx, "five chosen at random", 160, 200, 32, BONE, gA * rnd, SANS)
        text(ctx, f"mean {rm:.1f} m", 760, 200, 32, BONE, gA * rnd, MONO)
        text(ctx, "illustrative · after Brice, Larsen & MacNulty 2022", W - 64, 150, 28, MUTED, gA * 0.9, SANS_L, anchor="r")

    # --- toy model, run twice
    sA = smooth(ramp(t, b["sim0"], b["sim0"] + 1.0))
    if sA > 0.01:
        yrs, EA, EB, asp, shares = st["toy"]
        prog = ease(t, b["sim0"] + 0.8, b["sim0"] + 8)
        for pi, (title, E, credit) in enumerate((("Run A · wolves alone", EA, [1, 0, 0, 0, 0]),
                                                  ("Run B · wolves + hunting + cougars + bears + drought", EB, list(shares)))):
            x0, y0, pw, ph = 110 + pi * 900, 320, 790, 270
            text(ctx, title, x0, y0 - 60, 30, INK, sA, SANS)
            ctx.set_source_rgba(*hexc(CONTOUR, sA)); ctx.set_line_width(1.2)
            ctx.move_to(x0, y0); ctx.line_to(x0, y0 + ph); ctx.line_to(x0 + pw, y0 + ph); ctx.stroke()
            for yy, lab in ((1995, "1995"), (2020, "2020")):
                text(ctx, lab, x0 + (yy - 1995) / 25 * pw, y0 + ph + 36, 28, MUTED, sA, MONO, anchor="c")
            k = max(2, int(prog * len(yrs)))
            for series, col, nm in ((E, BONE, "elk"), (asp, ASPEN, "young aspen")):
                pts = [(x0 + (yrs[i] - 1995) / 25 * pw, y0 + ph - series[i] / 1.1 * ph) for i in range(k)]
                ctx.set_source_rgba(*hexc(col, sA)); ctx.set_line_width(3)
                ctx.move_to(*pts[0])
                for p in pts[1:]: ctx.line_to(*p)
                ctx.stroke()
                if prog > 0.98:
                    text(ctx, nm, pts[-1][0] - 10, pts[-1][1] - 14, 28, col, sA, SANS_L, anchor="r")
            # credit bar
            ca = smooth(ramp(t, b["sim0"] + 8.5, b["sim0"] + 9.5)) * sA
            if ca > 0.01:
                text(ctx, "credit for the elk decline", x0, y0 + ph + 92, 28, MUTED, ca, SANS_L)
                cols = [EMBER, CONFLICT, "#8C7A9B", "#7C8B6A", "#5C8FB0"]
                names = ["wolves", "hunting", "cougars", "bears", "drought"]
                xx = x0
                for c, s, nm in zip(cols, credit, names):
                    wdt = pw * s
                    if wdt <= 0: continue
                    ctx.set_source_rgba(*hexc(c, 0.85 * ca)); ctx.rectangle(xx, y0 + ph + 110, wdt - 2, 26); ctx.fill()
                    if wdt > 90:
                        text(ctx, nm, xx + 6, y0 + ph + 170, 28, c, ca, SANS_L)
                    xx += wdt
        text(ctx, "toy model · same curves, different causes", W / 2, 150, 30, MUTED, sA, SANS_L, anchor="c")
        ja = fade(t, b["journal"], b["journal"] + 9, 0.8, 1.0)
        text(ctx, "Hobbs et al. 2024 · 20-year experiment: weak cascade", W / 2, 196, 28, INK, ja, MONO, anchor="c")
        text(ctx, "2025 comment (Utah State, Colorado State): the '1,500%' willow claim is an artifact of method",
             W / 2, 236, 28, INK, ja * smooth(ramp(t, b["journal"] + 1.5, b["journal"] + 2.3)), MONO, anchor="c")
    vignette(ctx)
    draw_captions(ctx, sc["captions"], t)


def lerp_col(c1, c2, x):
    a, b_ = hexc(c1), hexc(c2)
    return "#%02X%02X%02X" % tuple(int(255 * lerp(a[i], b_[i], x)) for i in range(3))
