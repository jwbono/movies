"""Scene 7 — The experiment nobody designed. Real arrival years as staggered ticks; an illustrative
simulation shows why with-vs-without comparisons mislead and staggered before/after comparisons
mostly don't; without baseline measurements neither works; a last flyover of the southern Sierra."""
from lib.core import *
from lib import wolfdata as WD
from lib import terrain3d as T3
from lib.scene3d import *

Y0, Y1 = 2014, 2027
TAU = 1.0     # true effect in the simulation


def simulate():
    """Illustrative: 30 drainages; wolves settle preferentially where conditions were already good."""
    rng = np.random.default_rng(7)
    n, yrs = 30, np.arange(2010, 2027)
    q = rng.normal(0, 1, n)
    order = np.argsort(-(q + rng.normal(0, 0.6, n)))
    arrivals = sorted(p["y0"] for p in WD.PACKS)[:14]
    g = np.full(n, 9999)
    for k, i in enumerate(order[:len(arrivals)]): g[i] = arrivals[k]
    D = (yrs[None, :] >= g[:, None]).astype(float)
    y = 2 + 0.8 * q[:, None] + 0.05 * (yrs - 2010)[None, :] + TAU * D + rng.normal(0, 0.25, (n, len(yrs)))
    treated = g < 9999
    naive = y[treated, -1].mean() - y[~treated, -1].mean()
    ests, wts = [], []
    for c in sorted(set(g[treated])):
        pre = (yrs >= c - 2) & (yrs < c); post = (yrs >= c) & (yrs <= c + 1)
        if pre.sum() == 0 or post.sum() == 0: continue
        tr = g == c; ctrl = g > c + 1
        if ctrl.sum() == 0: continue
        d = (y[tr][:, post].mean() - y[tr][:, pre].mean()) - (y[ctrl][:, post].mean() - y[ctrl][:, pre].mean())
        ests.append(d); wts.append(tr.sum())
    stag = float(np.average(ests, weights=wts))
    # per-unit before/after means (2-yr windows around arrival; controls use 2014-15 vs 2016-17)
    pre_m = np.array([y[i, (yrs >= g[i] - 2) & (yrs < g[i])].mean() if treated[i] else y[i, (yrs >= 2014) & (yrs < 2016)].mean() for i in range(n)])
    post_m = np.array([y[i, (yrs >= g[i]) & (yrs <= g[i] + 1)].mean() if treated[i] else y[i, (yrs >= 2016) & (yrs < 2018)].mean() for i in range(n)])
    return dict(y_end=y[:, -1], treated=treated, naive=naive, stag=stag, pre=pre_m, post=post_m)


def setup(sc):
    rows = sorted(WD.PACKS, key=lambda p: (p["y0"], -p["ll"][1]))
    f = T3.field("sierra")
    back = meander(catmull(WD.BEY03F_BACK, 40), 0.01, 4)
    return {"rows": rows, "sim": simulate(), "f": f, "back": back, "camA": Cam(-120.2, 38.75, 1.02)}


def rows_panel(ctx, t, b, rows, ra):
    px0, py0, pw, rh = 980, 222, 700, 40
    ctx.set_source_rgba(*hexc("#0A0D11", 0.78 * ra)); rounded(ctx, px0 - 300, py0 - 70, pw + 360, rh * len(rows) + 150, 10); ctx.fill()
    for yy in range(2015, 2027, 2):
        x = px0 + (yy - Y0) / (Y1 - Y0) * pw
        ctx.set_source_rgba(*hexc(CONTOUR, ra)); ctx.set_line_width(1)
        ctx.move_to(x, py0 - 20); ctx.line_to(x, py0 + rh * len(rows)); ctx.stroke()
        text(ctx, str(yy), x, py0 - 30, 28, MUTED, ra, MONO, anchor="c")
    for i, p in enumerate(rows):
        y = py0 + 30 + i * rh
        text(ctx, WD.BASINS[p["name"]], px0 - 24, y + 9, 28, INK, ra * 0.85, SANS_L, anchor="r")
        ctx.set_source_rgba(*hexc(CONTOUR, ra)); ctx.set_line_width(1.4)
        ctx.move_to(px0, y); ctx.line_to(px0 + pw, y); ctx.stroke()
        tt = b["ticks0"] + (b["ticks1"] - b["ticks0"]) * (p["y0"] - 2015) / (2026 - 2015)
        ta = smooth(ramp(t, tt, tt + 0.5)) * ra
        x = px0 + (p["y0"] + 0.5 - Y0) / (Y1 - Y0) * pw
        if ta > 0.01:
            ctx.set_source_rgba(*hexc(EMBER, ta)); ctx.set_line_width(4)
            ctx.move_to(x, y - 15); ctx.line_to(x, y + 15); ctx.stroke()
            glow_dot(ctx, x, y, 3, alpha=ta * 0.7, halo=4)
            end = p["y1"]
            xe = px0 + ((end + 1 if end else 2026.8) - Y0) / (Y1 - Y0) * pw
            ctx.set_source_rgba(*hexc(EMBER, 0.35 * ta)); ctx.set_line_width(3)
            ctx.move_to(x, y); ctx.line_to(xe, y); ctx.stroke()
    la = smooth(ramp(t, b["ticks1"], b["ticks1"] + 1.2)) * ra
    text(ctx, "pack first documented", px0 + pw - 10, py0 + rh * len(rows) + 50, 30, EMBER, la, SANS, anchor="r")
    text(ctx, "drainage (approximate)", px0 - 24, py0 - 30, 28, MUTED, ra, SANS_L, anchor="r")


def sim_panel(ctx, t, b, sim, alpha):
    naive_a = smooth(ramp(t, b["naive"], b["naive"] + 1.0)) * alpha
    stag_a = smooth(ramp(t, b["stag"], b["stag"] + 1.0)) * alpha
    meas = smooth(ramp(t, b["measure"] + 1.0, b["measure"] + 3.0))
    text(ctx, "SIMULATED · 30 DRAINAGES · TRUE EFFECT KNOWN", 120, 150, 28, MUTED, alpha, MONO, track=1)
    y0, y1 = 700, 270
    lo, hi = min(sim["pre"].min(), sim["y_end"].min()) - 0.3, max(sim["post"].max(), sim["y_end"].max()) + 0.3
    Y = lambda v: y0 - (v - lo) / (hi - lo) * (y0 - y1)
    # panel A: with vs without
    ax = 160
    text(ctx, "with vs. without", ax + 160, y1 - 22, 30, INK, naive_a * (1 - 0.6 * stag_a), SANS, anchor="c")
    rng = np.random.default_rng(3)
    jit = rng.uniform(-40, 40, len(sim["y_end"]))
    for i, v in enumerate(sim["y_end"]):
        tr = sim["treated"][i]
        x = ax + (240 if tr else 80) + jit[i]
        ctx.set_source_rgba(*hexc(EMBER if tr else BONE, 0.85 * naive_a * (1 - 0.6 * stag_a)))
        ctx.new_sub_path(); ctx.arc(x, Y(v), 5, 0, 6.283); ctx.fill()
    for tr, x in ((True, ax + 240), (False, ax + 80)):
        m = sim["y_end"][sim["treated"] == tr].mean()
        ctx.set_source_rgba(*hexc(EMBER if tr else BONE, naive_a * (1 - 0.6 * stag_a))); ctx.set_line_width(3)
        ctx.move_to(x - 55, Y(m)); ctx.line_to(x + 55, Y(m)); ctx.stroke()
    text(ctx, "no wolves", ax + 80, y0 + 40, 28, BONE, naive_a * (1 - 0.6 * stag_a), SANS_L, anchor="c")
    text(ctx, "wolves", ax + 240, y0 + 40, 28, EMBER, naive_a * (1 - 0.6 * stag_a), SANS_L, anchor="c")
    # panel B: before / after, against not-yet
    bx = 620
    sb = stag_a * (1 - 0.0 * meas)
    if sb > 0.01:
        text(ctx, "before → after", bx + 160, y1 - 22, 30, INK, sb, SANS, anchor="c")
        for i in range(len(sim["pre"])):
            tr = sim["treated"][i]
            c = EMBER if tr else BONE
            xa, xb = bx + 60, bx + 260
            ya, yb = Y(sim["pre"][i]), Y(sim["post"][i])
            ctx.set_source_rgba(*hexc(c, 0.35 * sb * (1 - 0.8 * meas))); ctx.set_line_width(1.4)
            ctx.move_to(xa, ya); ctx.line_to(xb, yb); ctx.stroke()
            ctx.set_source_rgba(*hexc(c, 0.85 * sb * (1 - meas))); ctx.new_sub_path(); ctx.arc(xa, ya, 4.5, 0, 6.283); ctx.fill()
            ctx.set_source_rgba(*hexc(c, 0.85 * sb)); ctx.new_sub_path(); ctx.arc(xb, yb, 4.5, 0, 6.283); ctx.fill()
        text(ctx, "before", bx + 60, y0 + 40, 28, MUTED, sb, SANS_L, anchor="c")
        text(ctx, "after", bx + 260, y0 + 40, 28, MUTED, sb, SANS_L, anchor="c")
        if meas > 0.01:
            text(ctx, "?", bx + 60, Y((lo + hi) / 2) + 30, 96, INK, meas * sb, SANS_L, anchor="c")
            text(ctx, "never measured", bx + 60, y1 + 10, 28, CONFLICT, meas * sb, SANS_L, anchor="c")
    # estimate bars
    gx, gy0 = 1180, 300
    ba = naive_a
    if ba > 0.01:
        ctx.set_source_rgba(*hexc("#0A0D11", 0.7 * ba)); rounded(ctx, gx - 30, gy0 - 90, 700, 520, 10); ctx.fill()
        text(ctx, "estimated effect of wolves", gx, gy0 - 40, 30, INK, ba, SANS)
        scale = 520 / max(sim["naive"], 2.0)
        bars = [("truth", TAU, MUTED, ba), ("with vs. without", sim["naive"], CONFLICT, naive_a),
                ("staggered before/after", sim["stag"], EMBER, stag_a)]
        for k, (nm, v, c, a) in enumerate(bars):
            y = gy0 + 40 + k * 130
            g = ease(t, b["naive"] + 0.3, b["naive"] + 1.8) if k == 1 else (ease(t, b["stag"] + 0.3, b["stag"] + 1.8) if k == 2 else 1)
            text(ctx, nm, gx, y - 12, 28, c if k else INK, a, SANS_L)
            ctx.set_source_rgba(*hexc(c, 0.85 * a * (1 - 0.7 * meas * (k == 2)))); ctx.rectangle(gx, y, scale * v * g, 34); ctx.fill()
            text(ctx, f"{v * g:.2f}", gx + scale * v * g + 14, y + 28, 28, c if k else INK, a, MONO)
            if k == 2 and meas > 0.01:
                ctx.set_source_rgba(*hexc(CONFLICT, meas * a)); ctx.set_line_width(2)
                xm = gx + scale * v; w_ = 230 * meas
                ctx.move_to(xm - w_, y + 17); ctx.line_to(xm + w_, y + 17); ctx.stroke()
                for xx in (xm - w_, xm + w_):
                    ctx.move_to(xx, y + 5); ctx.line_to(xx, y + 29); ctx.stroke()
        # truth reference line
        ctx.set_source_rgba(*hexc(INK, 0.45 * ba)); ctx.set_dash([4, 6]); ctx.set_line_width(1.2)
        ctx.move_to(gx + scale * TAU, gy0 + 20); ctx.line_to(gx + scale * TAU, gy0 + 320); ctx.stroke(); ctx.set_dash([])
    text(ctx, "illustrative simulation, not field data", 120, 192, 28, MUTED, alpha * 0.85, SANS_L)


def frame(ctx, t, sc, st, q):
    b = sc["beats"]; D = sc["duration"]
    south = smooth(ramp(t, b["south"] - 1.0, b["south"] + 0.5))
    if t < b["south"] - 0.5:
        cam = st["camA"]
        camA_shift = Cam(cam.lon + 3.4 * cam.kmpp / 1.02, cam.lat, cam.kmpp)
        draw_terrain(ctx, camA_shift, ("west", "ncal", "sierra"), 1.0, q)
        draw_water(ctx, camA_shift, 0.5, min_rank=7)
        draw_states(ctx, camA_shift, 0.7)
        rows = st["rows"]
        sim_a = smooth(ramp(t, b["sim0"], b["sim0"] + 1.0))
        ra = smooth(ramp(t, b["rows"] - 1.5, b["rows"])) * (1 - sim_a)
        for i, p in enumerate(rows):
            tt = b["ticks0"] + (b["ticks1"] - b["ticks0"]) * (p["y0"] - 2015) / (2026 - 2015)
            a = smooth(ramp(t, tt, tt + 0.6)) * (1 - 0.7 * sim_a)
            x, y = camA_shift.xy(*p["ll"])
            territory(ctx, x, y, 14 / camA_shift.kmpp, a * 0.9, seed=i, t=t)
            glow_dot(ctx, x, y, 3.8, alpha=a, halo=3)
        if ra > 0.01: rows_panel(ctx, t, b, rows, ra)
        if sim_a > 0.01:
            fade_black(ctx, 0.78 * sim_a)
            sim_panel(ctx, t, b, st["sim"], sim_a)
        approx_tag(ctx, ra, note="pack locations and drainages approximate")
    if south > 0.01:
        # the last flyover: north up the southern Sierra, where most drainages are still waiting
        u = ramp(t, b["south"] - 1.0, D)
        cam = cam3_lerp(st["f"], dict(lon=-118.62, lat=34.62, alt=5.5, yaw=-4, pitch=-0.02, fov=58),
                        dict(lon=-118.52, lat=34.92, alt=7.0, yaw=4, pitch=0.0, fov=60), smooth(u))
        ctx.push_group()
        depth = draw_3d(ctx, cam, q)
        for (lo, la), nm in (((-118.292, 36.578), "Mt. Whitney"), ((-118.75, 36.45), "Sequoia"), ((-118.45, 35.75), "Kern River")):
            _, _, _, z = proj3(cam, depth, q, lo, la)
            label3d(ctx, cam, depth, q, lo, la, nm, 0.7 * smooth(ramp(z[0], 6, 14)), 28, MUTED, dy=-26, lift=0.15)
        head = trail3d(ctx, cam, depth, q, st["back"], 1.0, alpha=0.8, base_alpha=0.35)
        if head and head[2]:
            pa = 0.6 + 0.4 * math.sin(t * 2.2)
            glow_dot(ctx, head[0], head[1], 6, alpha=pa)
            text(ctx, "CA091", head[0] + 16, head[1] - 14, 28, EMBER, 0.9, MONO)
        hud(ctx, [("ID", "CA091"), ("AREA", "S. Sierra"), ("STATUS", "dispersing")], smooth(ramp(t, b["south"] + 1, b["south"] + 2.5)))
        approx_tag(ctx, smooth(ramp(t, b["south"] + 1, b["south"] + 2.5)), note="track approximate")
        vignette(ctx, 0.6)
        ctx.pop_group_to_source(); ctx.paint_with_alpha(south)
    else:
        vignette(ctx)
    draw_captions(ctx, sc["captions"], t)
    fade_black(ctx, smooth(ramp(t, D - 1.5, D)))
