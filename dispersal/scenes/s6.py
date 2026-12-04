"""Scene 6 — The story everyone tells. A: the seductive cascade over a Yellowstone topo.
B: rewind; the real elk and wolf counts; confounders; stream hydrology; the tallest-tree sampling
problem; the journals."""
from lib.core import *

LAMAR = (-110.24, 44.92)     # Crystal Creek acclimation pen area, Lamar Valley (approximate)
NODES = [("WOLVES", "▲"), ("ELK", "▼"), ("ASPEN & WILLOW", "▲"), ("BEAVERS", "▲"), ("RIVERS", "~")]
CONF = ["Human hunting, north of the park", "Cougars", "Grizzly bears", "Drought"]


# Northern Yellowstone elk counts [F29]; open markers = approximate figures from secondary sources
ELK = [(1994, 19045, 1), (1995, 17000, 0), (1998, 12000, 0), (2003, 10000, 0), (2013, 3915, 1),
       (2015, 4800, 0), (2017, 5349, 1), (2018, 7579, 1), (2019, 5800, 0)]
# Wolves inside the park [F29]
WOLF = [(2003, 174), (2020, 123), (2024, 108)]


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
    return {"cam": Cam(-110.05, 44.66, 0.102, lat_ref=44.6), "aspen": aspen, "aspen_t": aspen_t, "elk": elk,
            "wolves": wolves, "stands": stands, "rand": pick_rand}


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


def chart(ctx, t, b, alpha):
    x0, x1, y0, y1 = 170, 1150, 690, 260
    X = lambda yr: x0 + (yr - 1993) / (2025 - 1993) * (x1 - x0)
    YE = lambda n: y0 - n / 20000 * (y0 - y1)
    YW = lambda n: y0 - n / 200 * (y0 - y1)
    ctx.set_source_rgba(*hexc("#0A0D11", 0.55 * alpha)); rounded(ctx, x0 - 120, y1 - 110, x1 - x0 + 250, y0 - y1 + 200, 10); ctx.fill()
    text(ctx, "NORTHERN YELLOWSTONE", x0 - 90, y1 - 60, 28, MUTED, alpha, MONO, track=2)
    ctx.set_source_rgba(*hexc(CONTOUR, alpha)); ctx.set_line_width(1.2)
    ctx.move_to(x0, y1); ctx.line_to(x0, y0); ctx.line_to(x1, y0); ctx.stroke()
    for n in (0, 10000, 20000):
        text(ctx, f"{n // 1000}k" if n else "0", x0 - 14, YE(n) + 10, 28, BONE, alpha * 0.8, MONO, anchor="r")
    for yr in (1995, 2005, 2015, 2025):
        text(ctx, str(yr), X(yr), y0 + 38, 28, MUTED, alpha, MONO, anchor="c")
    # 1995-97 releases
    ra = alpha * smooth(ramp(t, b["data0"] + 0.5, b["data0"] + 1.5))
    ctx.set_source_rgba(*hexc(EMBER, 0.12 * ra)); ctx.rectangle(X(1995), y1, X(1997) - X(1995), y0 - y1); ctx.fill()
    text(ctx, "41 wolves released, 1995–97", X(1995) + 8, y1 - 16, 28, EMBER, ra, SANS_L)
    pr = ease(t, b["data0"] + 1.0, b["data0"] + 6.0)
    xe = lerp(X(1994), X(2019), pr)
    pts = [(X(y), YE(n), exact) for y, n, exact in ELK]
    ctx.set_source_rgba(*hexc(BONE, 0.9 * alpha)); ctx.set_line_width(2.6)
    ctx.move_to(pts[0][0], pts[0][1])
    for (xa, ya, _), (xb, yb, _) in zip(pts, pts[1:]):
        if xe <= xa: break
        u = clamp((xe - xa) / (xb - xa)); ctx.line_to(lerp(xa, xb, u), lerp(ya, yb, u))
    ctx.stroke()
    for (y, n, exact), (x, yy, _) in zip(ELK, pts):
        if x > xe + 1: continue
        ctx.set_source_rgba(*hexc(BONE, alpha)); ctx.new_sub_path(); ctx.arc(x, yy, 6, 0, 6.283)
        if exact: ctx.fill()
        else: ctx.set_line_width(2); ctx.stroke()
        if y in (1995, 2013):
            text(ctx, f"{n:,}" if exact else f"~{n:,}", x + (14 if y == 1995 else 0), yy - (20 if y == 1995 else -44), 30, BONE, alpha, MONO, anchor="l" if y == 1995 else "c")
    text(ctx, "elk counted", X(2019) + 16, YE(5800) + 8, 28, BONE, alpha * smooth(ramp(pr, 0.95, 1)), SANS_L)
    # wolves in the park (right axis)
    wa = alpha * smooth(ramp(t, b["data0"] + 6.0, b["data0"] + 7.0))
    if wa > 0.01:
        for n in (0, 100, 200):
            text(ctx, str(n), x1 + 14, YW(n) + 10, 28, EMBER, wa * 0.8, MONO)
        wp = [(X(y), YW(n)) for y, n in WOLF]
        ctx.set_source_rgba(*hexc(EMBER, 0.75 * wa)); ctx.set_line_width(2); ctx.set_dash([4, 6])
        ctx.move_to(*wp[0])
        for p in wp[1:]: ctx.line_to(*p)
        ctx.stroke(); ctx.set_dash([])
        for (y, n), (x, yy) in zip(WOLF, wp):
            glow_dot(ctx, x, yy, 5, alpha=wa, halo=3)
            text(ctx, str(n), x, yy - 18, 28, EMBER, wa, MONO, anchor="c")
        text(ctx, "wolves in the park", X(2006.5), YW(174) - 4, 28, EMBER, wa, SANS_L)
    # the harvest annotation, once the confounders arrive
    ha = alpha * smooth(ramp(t, b["conf0"] + 0.3, b["conf0"] + 1.2))
    if ha > 0.01:
        x = X(1997.5)
        ctx.set_source_rgba(*hexc(CONFLICT, 0.8 * ha)); ctx.set_line_width(1.5); ctx.set_dash([3, 5])
        ctx.move_to(x, YE(13500)); ctx.line_to(x, y0); ctx.stroke(); ctx.set_dash([])
        text(ctx, "~3,300 elk shot by", x + 12, YE(4300), 28, CONFLICT, ha, SANS_L)
        text(ctx, "hunters in one winter", x + 12, YE(2500), 28, CONFLICT, ha, SANS_L)
    text(ctx, "filled: count  ·  open: approximate", x0, y0 + 80, 28, MUTED, alpha * 0.8, SANS_L)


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
    dim = 0.72 * smooth(ramp(t, b["data0"] - 0.5, b["data0"] + 1)) + 0.23 * smooth(ramp(t, b["aspen0"] - 1, b["aspen0"]))
    draw_map(ctx, t, ta, rw, sc, st, q, min(dim, 0.95))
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

    # --- part B: the real counts, then the confounders
    bA = smooth(ramp(t, b["data0"], b["data0"] + 1.0)) * (1 - smooth(ramp(t, b["aspen0"] - 0.8, b["aspen0"])))
    if bA > 0.01:
        chart(ctx, t, b, bA)
        for i, c in enumerate(CONF):
            ti = b["conf0"] + 0.5 + i * 1.4
            a = smooth(ramp(t, ti, ti + 0.6)) * bA
            cy = 300 + i * 66
            ctx.set_source_rgba(*hexc("#0A0D11", 0.7 * a)); rounded(ctx, 1290, cy - 34, 520, 54, 8); ctx.fill()
            ctx.set_source_rgba(*hexc(BONE, 0.6 * a)); ctx.arc(1314, cy - 7, 5, 0, 6.283); ctx.fill()
            text(ctx, c, 1336, cy + 3, 30, BONE, a, SANS_L)
        ex = 1290
        # hydrology
        ha = smooth(ramp(t, b["hydro"], b["hydro"] + 0.8)) * bA
        text(ctx, "+ streams cut down below the willows' roots", 1290, 580, 30, BONE, ha, SANS_L)
        # cross-section inset
        ia = smooth(ramp(t, b["hydro"] + 1.0, b["hydro"] + 2.0)) * bA
        if ia > 0.01:
            x0, y0 = 1370, 600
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
    gA = smooth(ramp(t, b["aspen0"], b["aspen0"] + 1.0)) * (1 - smooth(ramp(t, b["journal"] - 0.6, b["journal"] + 0.2)))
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

    # --- the journals
    jA = fade(t, b["journal"], sc["duration"], 0.8, 1.0)
    if jA > 0.01:
        chips = [("Hobbs et al. 2024", "20-year experiment: cascade weak"),
                 ("Ripple et al. 2025", "willow crown volume up ~1,500%"),
                 ("MacNulty et al. 2025, comment", "that number is an artifact of method")]
        for i, (h1, h2) in enumerate(chips):
            ti = b["journal"] + 0.3 + i * 1.6
            a = smooth(ramp(t, ti, ti + 0.6)) * jA
            x0, y0 = 120 + i * 580, 380
            ctx.set_source_rgba(*hexc("#0A0D11", 0.82 * a)); rounded(ctx, x0, y0, 540, 170, 10); ctx.fill()
            ctx.set_source_rgba(*hexc(ASPEN if i == 1 else BONE, 0.5 * a)); ctx.set_line_width(1.3); rounded(ctx, x0, y0, 540, 170, 10); ctx.stroke()
            text(ctx, h1, x0 + 26, y0 + 58, 28, MUTED, a, MONO)
            for k, ln in enumerate(wrap(ctx, h2, 30, 470, SANS)):
                text(ctx, ln, x0 + 26, y0 + 108 + k * 38, 30, INK, a, SANS)
            if i: arrow(ctx, x0 - 34, y0 + 85, x0 - 6, y0 + 85, 1.0, 0.6 * a, color=MUTED, width=1.6)
    vignette(ctx)
    draw_captions(ctx, sc["captions"], t)


def lerp_col(c1, c2, x):
    a, b_ = hexc(c1), hexc(c2)
    return "#%02X%02X%02X" % tuple(int(255 * lerp(a[i], b_[i], x)) for i in range(3))
