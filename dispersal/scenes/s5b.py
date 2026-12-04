"""Scene 5b — Her walk. Oblique night flyover trailing BEY03F down the Sierra Nevada to the
Los Angeles County line, then the turn north."""
from lib.core import *
from lib import wolfdata as WD
from lib import terrain3d as T3
from lib.scene3d import *

PLACES = [((-120.04, 39.09), "Lake Tahoe"), ((-119.55, 37.80), "Yosemite"), ((-118.292, 36.578), "Mt. Whitney"),
          ((-118.75, 36.05), "Tulare County"), ((-118.45, 35.12), "Tehachapi")]


def setup(sc):
    f = T3.field("sierra")
    pts = [(-120.0, 39.12)] + WD.BEY03F[2:]
    smooth_path = catmull(pts, 60)
    path = meander(smooth_path, 0.02, 9)
    back = meander(catmull(WD.BEY03F_BACK, 40), 0.01, 4)
    ring = np.asarray(county_line("Los Angeles"))
    i0 = int(np.argmin(np.hypot(ring[:, 0] + 118.80, ring[:, 1] - 34.62)))
    seg = np.roll(ring, -i0, 0)[:4]     # western edge up to the straight northern line she crosses
    la = np.concatenate([np.linspace(seg[k], seg[k + 1], 60) for k in range(len(seg) - 1)])
    return {"f": f, "path": path, "spath": smooth_path, "back": back, "la": la}


def _at(path, frac):
    k = frac * (len(path) - 1); i = int(min(k, len(path) - 2)); u = k - i
    return path[i] * (1 - u) + path[i + 1] * u


def _follow(f, ll, back, alt, pitch):
    lon, lat = ll; clat, clon = min(lat + back[0], 39.15), lon + back[1]
    yaw = math.degrees(math.atan2((lon - clon) * f.kx, (lat - clat) * f.ky))
    return dict(lon=clon, lat=clat, alt=alt, yaw=yaw, pitch=pitch, fov=58)


def frame(ctx, t, sc, st, q):
    b = sc["beats"]; D = sc["duration"]
    f = st["f"]
    p = 0.06 + 0.94 * ease(t, 0.0, b["la"]) if t < b["la"] else 1.0
    pb = ease(t, b["turn"], D - 1.5)
    # camera: trail a smoothed point a little behind her, then rise and hold at the county line
    tgt = _at(st["spath"], p)
    hold = smooth(ramp(t, b["la"] - 3, b["la"] + 3))
    a = _follow(f, tgt, (0.40, -0.06), 7.0, -0.04)
    bb = _follow(f, (-118.52, 34.68), (0.32, -0.10), 4.0, -0.05)
    cam = cam3_lerp(f, a, bb, hold)
    depth = draw_3d(ctx, cam, q)

    la_a = smooth(ramp(t, b["la"] - 6, b["la"] - 3))
    flash = smooth(ramp(t, b["la"] - 0.1, b["la"] + 0.3)) * (1 - 0.5 * smooth(ramp(t, b["la"] + 1, b["la"] + 4)))
    line3d(ctx, cam, depth, q, st["la"], color=EMBER if flash > 0.05 else "#7A8595", alpha=la_a * (0.6 + 0.4 * flash),
           width=1.6 + flash, glow=flash > 0.05, dash=None if flash > 0.05 else [8, 8])
    label3d(ctx, cam, depth, q, -118.40, 34.70, "LOS ANGELES COUNTY", la_a * 0.85, 28, INK if flash > 0.2 else MUTED,
            dy=22, tick=False, face=SANS)
    for (lo, la), name in PLACES:
        _, _, _, z = proj3(cam, depth, q, lo, la)
        da = smooth(ramp(z[0], 6, 14)) * (1 - smooth(ramp(z[0], 70, 110)))
        label3d(ctx, cam, depth, q, lo, la, name, 0.75 * da, 28, MUTED, dy=-26, lift=0.15)

    # her track
    head = trail3d(ctx, cam, depth, q, st["path"], max(p, 0.01), alpha=smooth(ramp(t, 0.5, 1.5)))
    if t > b["turn"]:
        hb = trail3d(ctx, cam, depth, q, st["back"], max(pb, 0.02), alpha=1.0, base_alpha=0.6)
        head = hb or head
    if head and head[2]:
        hx, hy = head[0], head[1]
        glow_dot(ctx, hx, hy, 6.5, alpha=smooth(ramp(t, 0.5, 1.5)))
        text(ctx, "BEY03F", hx + 16, hy - 14, 28, EMBER, smooth(ramp(t, 0.5, 1.5)), MONO)
        for k in range(3):
            t0 = b["la"] + k * 0.7
            fr = ramp(t, t0, t0 + 2.8)
            if 0 < fr < 1: ring_pulse(ctx, hx, hy, 8 + 260 * fr, 0.75 * (1 - fr), width=2)

    if t < b["la"]: date = "2025 →"
    elif t < b["turn"]: date = "2026-02-07"
    else: date = "2026-02 →"
    county = "LOS ANGELES" if b["la"] <= t < b["turn"] + 3 else ("KERN" if t >= b["turn"] + 3 else "—")
    hud(ctx, [("ID", "BEY03F / CA091"), ("DATE", date), ("HEADING", "N" if t > b["turn"] else "S"), ("COUNTY", county if t > b["la"] - 0.5 else "—")],
        smooth(ramp(t, 0.5, 2.0)))
    approx_tag(ctx, smooth(ramp(t, 1.0, 2.5)), note="track approximate")
    vignette(ctx, 0.6)
    draw_captions(ctx, sc["captions"], t)
    fade_black(ctx, 1 - smooth(ramp(t, 0, 1.2)))
