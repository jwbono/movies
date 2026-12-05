"""Scene 2 — The walk. OR-7 leaves the Imnaha pack, crosses into California, wanders, goes home."""
import datetime as dt
from lib.core import *
from lib import wolfdata as WD


def _date_lerp(d0, d1, x):
    return d0 + dt.timedelta(days=(d1 - d0).days * clamp(x))


def setup(sc):
    o = meander(catmull(WD.OR7_OREGON, 30), 0.05, 7)
    c = meander(catmull(WD.OR7_CALIFORNIA, 30), 0.045, 11)
    h = meander(catmull(WD.OR7_HOME, 30), 0.03, 3)
    st = {"o": o, "c": c, "h": h, "lo": path_length_km(o), "lc": path_length_km(c), "lh": path_length_km(h)}
    b = sc["beats"]
    st["cams"] = [
        (0.0, Cam(-118.2, 44.75, 0.62)),
        (b["leave"], Cam(-118.4, 44.6, 0.70)),
        (b["leave"] + 9, Cam(-119.8, 43.9, 0.78)),
        (b["cross"] - 2, Cam(-121.2, 42.8, 0.70)),
        (b["cross"] + 3, Cam(-120.9, 41.9, 0.95)),
        (b["pulse_end"] + 2, Cam(-121.25, 41.05, 0.62)),
        (b["ca_end"], Cam(-121.3, 41.0, 0.64)),
        (b["home"], Cam(-121.4, 42.0, 0.78)),
        (sc["duration"], Cam(-120.6, 42.9, 1.15)),
    ]
    # visit time of each CA county (first time the track gets close to its centroid)
    st["visits"] = {}
    for name in WD.OR7_CA_COUNTIES:
        cc = np.array(county_center("06", name))
        d = np.hypot(c[:, 0] - cc[0], c[:, 1] - cc[1])
        st["visits"][name] = int(np.argmin(np.where(d < 0.55, np.arange(len(c)), 10 ** 9)) if (d < 0.55).any() else np.argmin(d))
    return st


def state(t, sc, st):
    """Returns (segment progress tuple, date, distance string)."""
    b = sc["beats"]
    po = ease(t, b["leave"], b["cross"]) if t < b["cross"] else 1.0
    pc = smooth(ramp(t, b["pulse_end"], b["ca_end"]))
    ph = smooth(ramp(t, b["ca_end"], b["home"]))
    if t < b["leave"]:
        date = dt.date(2011, 9, 1)
    elif po < 1:
        date = _date_lerp(WD.D_LEAVE, WD.D_CROSS, po)
    elif pc <= 0:
        date = WD.D_CROSS
    elif ph <= 0:
        date = _date_lerp(WD.D_CROSS, dt.date(2013, 2, 15), pc)
    else:
        date = _date_lerp(dt.date(2013, 2, 15), WD.D_HOME, ph)
    # distance: >1,000 mi to the state line, ~2,000+ by March 2012 (officials' figures) [F6]
    if po < 1:
        miles = int(1000 * po)
        dist = f"{miles:,} mi"
    elif date < WD.D_MAR12:
        f = (date - WD.D_CROSS).days / (WD.D_MAR12 - WD.D_CROSS).days
        miles = 1000 + int(1000 * f)
        dist = f"{miles:,} mi" if pc > 0 else "1,000+ mi"
    else:
        dist = "2,000+ mi"
    return po, pc, ph, date, dist


def frame(ctx, t, sc, st, q):
    b = sc["beats"]
    cam = cam_path(t, st["cams"])
    draw_terrain(ctx, cam, ("west", "ncal"), 1.0, q)
    draw_water(ctx, cam, 0.6, min_rank=7)
    draw_counties(ctx, cam, 0.55, states=("06", "41"))
    draw_states(ctx, cam, 0.8, color="#5A6575")
    po, pc, ph, date, dist = state(t, sc, st)

    # Imnaha pack, natal territory
    ix, iy = cam.xy(*WD.IMNAHA)
    ta = 1 - 0.55 * smooth(ramp(t, b["leave"], b["leave"] + 6))
    territory(ctx, ix, iy, 30 / cam.kmpp, ta, seed=2, t=t)
    for k in range(4):
        ang = t * 0.4 + k * 1.7
        glow_dot(ctx, ix + 16 * math.cos(ang + k), iy + 12 * math.sin(ang * 1.3 + k), 3.5, alpha=0.7 * ta, halo=3)
    la = fade(t, 0.8, b["leave"] + 4, 1.0, 1.5)
    label(ctx, "Imnaha pack", ix + 48, iy - 40, la, 32, EMBER)
    label(ctx, "Wallowa Mountains, Oregon", ix + 48, iy - 4, la, 28, MUTED, face=SANS_L)
    label(ctx, "OR-7 born here, 2009", ix + 48, iy + 30, la, 28, MUTED, face=SANS_L)

    # Oregon county names along the way (faint)
    for name in WD.OR7_OR_COUNTIES[1:]:
        cc = county_center("41", name)
        d = np.hypot(st["o"][:, 0] - cc[0], st["o"][:, 1] - cc[1])
        k = int(np.argmin(d)) / (len(st["o"]) - 1)
        a = 0.6 * smooth(ramp(po, k - 0.05, k)) * (1 - smooth(ramp(t, b["cross"] + 4, b["cross"] + 8)))
        x, y = cam.xy(*cc)
        text(ctx, name.upper(), x, y, 28, MUTED, a, SANS_L, anchor="c", track=3)

    # California counties he visited light up as he reaches them
    nC = len(st["c"]) - 1
    for name in WD.OR7_CA_COUNTIES:
        k = st["visits"][name] / nC
        a = smooth(ramp(pc, k - 0.02, k + 0.04)) * (1 - 0.6 * smooth(ramp(t, b["ca_end"] + 2, b["home"] + 3)))
        if a > 0.01:
            draw_county(ctx, cam, "06", name, fill_rgba=hexc(EMBER, 0.05 * a), stroke_rgba=hexc(EMBER, 0.45 * a), width=1.4)
            x, y = cam.xy(*county_center("06", name))
            text(ctx, name.upper(), x, y + 10, 28, INK, 0.8 * a, SANS, anchor="c", track=3)

    # how far a typical disperser goes: ~98 km straight-line for males [F26]
    cA = fade(t, b["compare"], b["cross"] + 1.0, 1.0, 1.5)
    if cA > 0.01:
        R = 98 / cam.kmpp * smooth(ramp(t, b["compare"], b["compare"] + 1.2))
        ctx.set_source_rgba(*hexc(BONE, 0.10 * cA)); ctx.new_sub_path(); ctx.arc(ix, iy, R, 0, 6.283); ctx.fill()
        ctx.set_source_rgba(*hexc(BONE, 0.7 * cA)); ctx.set_line_width(1.6); ctx.set_dash([6, 6])
        ctx.new_sub_path(); ctx.arc(ix, iy, R, 0, 6.283); ctx.stroke(); ctx.set_dash([])
        text(ctx, "a typical disperser", ix + R + 20, iy - 12, 28, BONE, cA, SANS_L)
        text(ctx, "settles ~60 mi away", ix + R + 20, iy + 24, 28, BONE, cA, SANS_L)
        k = int(po * (len(st["o"]) - 1)); hl = st["o"][k]
        km = math.hypot((hl[0] - WD.IMNAHA[0]) * 111.32 * math.cos(math.radians(44)), (hl[1] - WD.IMNAHA[1]) * 110.57)
        hx, hy = cam.xy(*hl)
        sa = cA * smooth(ramp(t, b["compare"] + 1.5, b["compare"] + 2.5))
        ctx.set_source_rgba(*hexc(EMBER, 0.7 * sa)); ctx.set_line_width(1.4); ctx.set_dash([3, 6])
        ctx.move_to(ix, iy); ctx.line_to(hx, hy); ctx.stroke(); ctx.set_dash([])
        text(ctx, f"{km / 1.609:,.0f} mi", (ix + hx) / 2 + 14, (iy + hy) / 2 - 18, 30, EMBER, sa, MONO, glow=EMBER)
        text(ctx, "straight line from home", (ix + hx) / 2 + 14, (iy + hy) / 2 + 16, 28, MUTED, sa, SANS_L)

    # the track
    head = None
    if t >= b["leave"] - 0.5:
        head = trail(ctx, cam.xya(st["o"]), po, base_alpha=0.45)
    if pc > 0:
        head = trail(ctx, cam.xya(st["c"]), pc, base_alpha=0.4)
    if ph > 0:
        head = trail(ctx, cam.xya(st["h"]), ph, base_alpha=0.45)
    if head and t >= b["leave"] - 0.5:
        glow_dot(ctx, head[0], head[1], 7.5, alpha=smooth(ramp(t, b["leave"] - 0.5, b["leave"] + 0.5)))
        text(ctx, "OR-7", head[0] + 16, head[1] - 16, 28, EMBER, 0.95, MONO)

    # state line: freeze, pulse across all of California
    sx, sy = cam.xy(*WD.OR7_CROSS)
    for k in range(3):
        t0 = b["cross"] + 0.3 + k * 1.4
        f = ramp(t, t0, t0 + 4.5)
        if 0 < f < 1:
            ring_pulse(ctx, sx, sy, 20 + 1500 * (1 - (1 - f) ** 2.2), 0.75 * (1 - f) ** 1.3, width=2.4 - k * 0.5)
    ca = smooth(ramp(t, b["cross"], b["cross"] + 0.6)) * (1 - smooth(ramp(t, b["cross"] + 2, b["pulse_end"] + 1)))
    draw_states(ctx, cam, ca, names=["California"], color=EMBER, width=2.4)
    if ca > 0.01:
        text(ctx, "2011-12-28", sx + 24, sy + 44, 34, EMBER, ca, MONO, glow=EMBER)
        text(ctx, "California", sx + 24, sy + 82, 28, INK, ca * 0.9, SANS_L)

    # final Oregon label
    ra = smooth(ramp(t, b["home"] - 1, b["home"] + 1))
    rx, ry = cam.xy(*WD.ROGUE)
    if ra > 0:
        text(ctx, "back in Oregon, spring 2013", rx + 22, ry - 18, 28, MUTED, ra, SANS_L)

    ha = smooth(ramp(t, 1.0, 2.5))
    blink = 1.0 if not (b["cross"] <= t < b["pulse_end"]) else (0.55 + 0.45 * (math.sin(t * 7) > 0))
    hud(ctx, [("ID", "OR-7"), ("DATE", date.isoformat() if t >= b["leave"] else "2011-09"), ("DIST", dist)], ha * blink if False else ha)
    approx_tag(ctx, smooth(ramp(t, b["leave"], b["leave"] + 1.5)), note="route reconstructed from county-level reports")
    vignette(ctx)
    draw_captions(ctx, sc["captions"], t)
