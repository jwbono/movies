"""Scene 4 — The lineage. Rogue pack; ember filaments to the packs his offspring founded; the other
packs; record pups; the long jump to Yowlumni; mange; BEY03F walks into Los Angeles County."""
import datetime as dt
from lib.core import *
from lib import wolfdata as WD

YEAR_KEYS = [(0, 2014), (12.5, 2015), (17.5, 2016), (19.0, 2017), (25.5, 2021), (31.5, 2023), (39.0, 2026)]
LINEAGE = {"Lassen": "son", "Whaleback": "daughter", "Yowlumni": "descendant"}


def year_at(t):
    for (ta, ya), (tb, yb) in zip(YEAR_KEYS, YEAR_KEYS[1:]):
        if t <= tb:
            return lerp(ya, yb, ramp(t, ta, tb))
    return YEAR_KEYS[-1][1]


def setup(sc):
    b = sc["beats"]
    bey = meander(catmull(WD.BEY03F, 26), 0.05, 21)
    back = meander(catmull(WD.BEY03F_BACK, 26), 0.02, 4)
    return {
        "bey": bey, "back": back,
        "cams": [
            (0.0, Cam(-122.0, 41.75, 0.50)), (b["shasta"] - 1, Cam(-121.9, 41.6, 0.52)),
            (b["lassen"] + 1, Cam(-121.45, 41.05, 0.55)), (b["others"], Cam(-121.2, 40.95, 0.58)),
            (b["yow"], Cam(-121.1, 40.75, 0.62)), (b["yow"] + 6.5, Cam(-120.2, 38.35, 1.02)),
            (b["bey"], Cam(-120.0, 38.2, 1.0)), (b["la"] - 1.5, Cam(-118.75, 35.15, 0.5)),
            (b["la"] + 1, Cam(-118.65, 34.95, 0.42)), (sc["duration"], Cam(-118.6, 35.25, 0.5))],
    }


def pack_alpha(p, t, b, yr):
    n = p["name"]
    if n == "Yowlumni":
        return smooth(ramp(t, b["yow"] + 3.5, b["yow"] + 5.5)) * (1 - smooth(ramp(t, b["yow_off"], b["yow_off"] + 3.5)))
    if n == "Shasta":
        return smooth(ramp(t, b["shasta"], b["shasta"] + 1.2)) * (1 - smooth(ramp(t, b["shasta_off"] - 1.5, b["shasta_off"])))
    if n == "Lassen": t0 = b["lassen"] + 1.6
    elif n == "Whaleback": t0 = b["whaleback"] + 1.6
    else:
        if yr < p["y0"]: return 0.0
        t0 = None
    a = 1.0 if t0 is None else smooth(ramp(t, t0, t0 + 1.0))
    if t0 is None:  # fade in over the year it appears
        a = smooth(clamp((yr - p["y0"] + 0.35) / 0.35))
    if p["y1"] is not None and yr > p["y1"] + 1:
        a *= 0.25   # no longer active: leave a ghost
    return a


def filament(ctx, x0, y0, x1, y1, prog, alpha, dashed=False):
    if prog <= 0 or alpha <= 0: return
    mx, my = (x0 + x1) / 2, (y0 + y1) / 2
    dx, dy = x1 - x0, y1 - y0
    cx, cy = mx - dy * 0.18, my + dx * 0.18
    pts = []
    for s in np.linspace(0, prog, 60):
        pts.append(((1 - s) ** 2 * x0 + 2 * (1 - s) * s * cx + s * s * x1, (1 - s) ** 2 * y0 + 2 * (1 - s) * s * cy + s * s * y1))
    c = hexc(EMBER)
    for wdt, a in ((7, 0.07), (3.5, 0.16), (1.6, 0.85)):
        ctx.set_source_rgba(c[0], c[1], c[2], a * alpha); ctx.set_line_width(wdt)
        if dashed: ctx.set_dash([10, 8])
        ctx.move_to(*pts[0])
        for p in pts[1:]: ctx.line_to(*p)
        ctx.stroke(); ctx.set_dash([])
    if prog < 1:
        glow_dot(ctx, *pts[-1], 3.5, alpha=alpha, halo=3)


def frame(ctx, t, sc, st, q):
    b = sc["beats"]
    cam = cam_path(t, st["cams"])
    yr = year_at(t)
    draw_terrain(ctx, cam, ("west", "ncal", "sierra"), 1.0, q)
    draw_water(ctx, cam, 0.5, min_rank=7)
    draw_counties(ctx, cam, 0.35, states=("06",))
    draw_states(ctx, cam, 0.75)

    rx, ry = cam.xy(*WD.ROGUE)
    ra = smooth(ramp(t, 0, 1.5))
    territory(ctx, rx, ry, 30 / cam.kmpp, ra, seed=31, t=t)
    glow_dot(ctx, rx, ry, 7, alpha=ra)
    for k, (dx, dy) in enumerate(((14, 8), (-12, 12), (6, -14))):
        glow_dot(ctx, rx + dx, ry + dy, 3.5, alpha=smooth(ramp(t, 1.5 + k * 0.6, 2.5 + k * 0.6)), halo=3)
    la = fade(t, 0.5, b["shasta"] + 2, 1.0, 1.5)
    label(ctx, "Rogue pack", rx + 30, ry - 30, la, 32, EMBER)
    label(ctx, "OR-7 and mate · first pups 2014", rx + 30, ry + 4, la, 28, MUTED, face=SANS_L)
    text(ctx, "OR-7", rx - 22, ry + 6, 28, EMBER, ra * (1 - la * 0), MONO, anchor="r")

    # packs
    shown = []
    for p in WD.PACKS:
        a = pack_alpha(p, t, b, yr)
        if a <= 0.01: continue
        x, y = cam.xy(*p["ll"])
        line = LINEAGE.get(p["name"])
        if line:
            tf = {"Lassen": b["lassen"], "Whaleback": b["whaleback"], "Yowlumni": b["yow"]}[p["name"]]
            prog = smooth(ramp(t, tf, tf + (4.0 if line == "descendant" else 1.8)))
            fa = 1 - 0.4 * smooth(ramp(t, tf + 6, tf + 9))
            if p["name"] == "Yowlumni":
                fa *= 1 - smooth(ramp(t, b["yow_off"], b["yow_off"] + 3))
            filament(ctx, rx, ry, x, y, prog, fa, dashed=(line == "descendant"))
        dim = a if a > 0.3 else a
        territory(ctx, x, y, 16 / cam.kmpp * (0.6 + 0.4 * a), a, seed=hash(p["name"]) % 1000, t=t)
        glow_dot(ctx, x, y, 5, alpha=a, halo=3.5)
        shown.append((p, x, y, a))
    # labels in two tidy columns with leader lines
    if t < b["yow"] + 3:
        colA = 1 - smooth(ramp(t, b["yow"] - 0.5, b["yow"] + 2.5))
        left = sorted([s for s in shown if s[0]["ll"][0] < -121.05 and s[0]["name"] != "Yowlumni"], key=lambda s: s[2])
        right = sorted([s for s in shown if s[0]["ll"][0] >= -121.05 and s[0]["name"] != "Yowlumni"], key=lambda s: s[2])
        for group, side in ((left, -1), (right, 1)):
            if not group: continue
            xs = [s[1] for s in group]
            colx = (min(xs) - 90) if side < 0 else (max(xs) + 90)
            yy = -1e9
            for p, x, y, a in group:
                tall = 66 if p["name"] in LINEAGE else 40
                ly = max(y, yy + 42)
                yy = ly + (tall - 40)
                aa = a * colA
                leader(ctx, x + side * 10, y, colx - side * 8, ly - 9, aa)
                anchor = "r" if side < 0 else "l"
                yl = str(p.get("label") or p["y0"])
                nm = p["name"]
                if side < 0:
                    text(ctx, nm, colx, ly, 30, EMBER, aa, SANS, anchor="r")
                    font(ctx, 30, SANS); wn = ctx.text_extents(nm)[4]
                    text(ctx, yl, colx - wn - 14, ly, 28, MUTED, aa, MONO, anchor="r")
                else:
                    wn = text(ctx, nm, colx, ly, 30, EMBER, aa, SANS)
                    text(ctx, yl, colx + wn + 14, ly, 28, MUTED, aa, MONO)
                if p["name"] in LINEAGE:
                    who = {"Lassen": "first breeding male CA08M, his son", "Whaleback": "breeding female CA039, his daughter"}[p["name"]]
                    text(ctx, who, colx, ly + 32, 28, INK, aa * 0.85, SANS_L, anchor=anchor)

    # pup counter
    pa = fade(t, b["pups"], b["yow"] + 1.5, 0.8, 1.2)
    if pa > 0:
        n = int(round(42 * ease(t, b["pups"], b["pups"] + 3.0)))
        x0, y0 = 1490, 470
        ctx.set_source_rgba(*hexc("#0A0D11", 0.72 * pa)); rounded(ctx, x0, y0, 370, 200, 8); ctx.fill()
        text(ctx, "PUPS · 2026", x0 + 26, y0 + 46, 28, MUTED, pa, MONO, track=2)
        text(ctx, f"≥ {n}", x0 + 26, y0 + 128, 72, EMBER, pa, MONO, glow=EMBER)
        text(ctx, "a record since 2011", x0 + 26, y0 + 174, 28, INK, pa * smooth(ramp(t, b["pups"] + 3, b["pups"] + 4)), SANS_L)

    # Yowlumni: the long jump south
    yp = next(p for p in WD.PACKS if p["name"] == "Yowlumni")
    ya = pack_alpha(yp, t, b, yr)
    yx, yy_ = cam.xy(*yp["ll"])
    if t > b["yow"] + 3:
        la = smooth(ramp(t, b["yow"] + 4, b["yow"] + 5.5)) * (1 - smooth(ramp(t, b["bey"] - 1, b["bey"] + 1)))
        label(ctx, "Yowlumni", yx + 34, yy_ - 10, la * max(ya, 0.35), 32, EMBER)
        text(ctx, "2023 · breeding female an OR-7 descendant", yx + 34, yy_ + 26, 28, INK, la * 0.85, SANS_L)
        # distance bracket to the nearest pack (Beyem Seyo)
        bx, by = cam.xy(*next(p for p in WD.PACKS if p["name"] == "Beyem Seyo")["ll"])
        da = smooth(ramp(t, b["yow"] + 5, b["yow"] + 6.5)) * (1 - smooth(ramp(t, b["yow_off"] - 1, b["yow_off"] + 1)))
        if da > 0:
            ctx.set_source_rgba(*hexc(INK, 0.55 * da)); ctx.set_line_width(1.2); ctx.set_dash([3, 6])
            ctx.move_to(bx, by); ctx.line_to(yx, yy_); ctx.stroke(); ctx.set_dash([])
            text(ctx, "200+ mi", (bx + yx) / 2 + 20, (by + yy_) / 2, 30, INK, da, MONO)
        ma = smooth(ramp(t, b["yow_off"], b["yow_off"] + 1.0)) * (1 - smooth(ramp(t, b["bey"] - 1, b["bey"] + 1)))
        text(ctx, "mange · 2025 · off the active list, Oct 2026", yx + 34, yy_ + 60, 28, CONFLICT, ma, SANS_L)

    # BEY03F walks south into LA County, then turns around
    if t > b["bey"] - 0.5:
        p1 = ease(t, b["bey"], b["la"])
        p2 = smooth(ramp(t, b["la"] + 1.5, sc["duration"] - 1))
        laA = smooth(ramp(t, b["la"] - 2, b["la"]))
        draw_county(ctx, cam, "06", "Los Angeles", fill_rgba=hexc(EMBER, 0.04 * laA), stroke_rgba=hexc(EMBER, 0.35 * laA))
        lx, ly = cam.xy(-118.05, 34.22)
        text(ctx, "LOS ANGELES COUNTY", lx, ly, 28, INK, laA * 0.8, SANS, anchor="c", track=3)
        head = trail(ctx, cam.xya(st["bey"]), p1, base_alpha=0.4)
        if p2 > 0:
            head = trail(ctx, cam.xya(st["back"]), p2, base_alpha=0.4)
        glow_dot(ctx, *head, 7, alpha=smooth(ramp(t, b["bey"] - 0.5, b["bey"] + 0.5)))
        text(ctx, "BEY03F", head[0] + 18, head[1] - 14, 28, EMBER, 1, MONO)
        ea = smooth(ramp(t, b["la"], b["la"] + 0.8))
        ex, ey = cam.xy(*WD.LA_ENTRY)
        for k in range(2):
            f = ramp(t, b["la"] + k * 0.9, b["la"] + 3 + k * 0.9)
            if 0 < f < 1: ring_pulse(ctx, ex, ey, 10 + 220 * f, 0.7 * (1 - f))
        text(ctx, "2026-02-07", ex + 34, ey + 40, 32, EMBER, ea, MONO, glow=EMBER)

    # HUD
    if t < b["bey"] - 0.5:
        active = sum(1 for p in WD.PACKS if p["y0"] <= int(yr) and (p["y1"] is None or int(yr) <= p["y1"]))
        if t > b["yow_off"] + 1: active = 10
        hud(ctx, [("YEAR", str(int(yr))), ("PACKS", str(active)), ("LINE", "OR-7")], smooth(ramp(t, 0.5, 2)), title="CALIFORNIA")
    else:
        if t < b["la"]: date = "2025 →"
        elif t < b["la"] + 2: date = "2026-02-07"
        else: date = "2026-02 →"
        hud(ctx, [("ID", "BEY03F"), ("ALSO", "CA091"), ("DATE", date)], smooth(ramp(t, b["bey"] - 0.5, b["bey"] + 0.8)))
    approx_tag(ctx, 1.0, note="pack locations and tracks approximate (county level)")
    vignette(ctx)
    draw_captions(ctx, sc["captions"], t)
