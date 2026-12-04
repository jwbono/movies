"""Scene 0 — Cold open. Night, oblique terrain over the Oregon–California line, Mt. Shasta on the
horizon. One ember dot crosses the state line; the collar pings; the title."""
from lib.core import *
from lib import wolfdata as WD
from lib import terrain3d as T3
from lib.scene3d import *

SHASTA = (-122.195, 41.409)


def setup(sc):
    f = T3.field("ncal")
    path = meander(catmull([(-122.08, 42.42), (-121.98, 42.22), (-121.88, 42.07), (-121.85, 41.995),
                            (-121.78, 41.88), (-121.70, 41.78)], 30), 0.012, 5)
    stateline = np.stack([np.linspace(-123.3, -120.2, 220), np.full(220, 42.0)], -1)
    keys = [(0.0, dict(lon=-121.98, lat=42.78, alt=6.5, yaw=192, pitch=0.07, fov=54)),
            (sc["duration"], dict(lon=-121.93, lat=42.50, alt=3.6, yaw=196, pitch=0.06, fov=56))]
    return {"f": f, "path": path, "line": stateline, "keys": keys}


def frame(ctx, t, sc, st, q):
    b = sc["beats"]
    cam = cam3_path(st["f"], t, st["keys"])
    depth = draw_3d(ctx, cam, q)
    # the state line
    flash = smooth(ramp(t, b["cross"] - 0.1, b["cross"] + 0.3)) * (1 - 0.6 * smooth(ramp(t, b["cross"] + 1, b["cross"] + 4)))
    line3d(ctx, cam, depth, q, st["line"], color=EMBER if flash > 0.05 else "#5A6575",
           alpha=0.55 + 0.45 * flash, width=1.6 + 1.2 * flash, glow=flash > 0.05, dash=None if flash > 0.05 else [8, 8])
    la = smooth(ramp(t, 1.0, 3.0))
    label3d(ctx, cam, depth, q, -121.25, 42.12, "OREGON", 0.7 * la, 28, MUTED, dy=-10, tick=False, face=SANS)
    label3d(ctx, cam, depth, q, -121.2, 41.9, "CALIFORNIA", 0.7 * la + 0.3 * flash, 28, INK if flash > 0.2 else MUTED, dy=-10, tick=False, face=SANS)
    label3d(ctx, cam, depth, q, *SHASTA, "Mt. Shasta", 0.8 * la, 28, MUTED, dy=-30, lift=0.2)
    # OR-7
    p = ease(t, 1.5, 13.5) * 0.92
    head = trail3d(ctx, cam, depth, q, st["path"], max(p, 0.02), alpha=smooth(ramp(t, 1.0, 2.0)))
    if head and head[2]:
        hx, hy = head[0], head[1]
        glow_dot(ctx, hx, hy, 6.5, alpha=smooth(ramp(t, 1.0, 2.0)))
        text(ctx, "OR-7", hx + 16, hy - 14, 28, EMBER, smooth(ramp(t, 1.0, 2.0)), MONO)
        for k in range(3):
            t0 = b["cross"] + k * 0.7
            fr = ramp(t, t0, t0 + 2.8)
            if 0 < fr < 1: ring_pulse(ctx, hx, hy, 8 + 260 * fr, 0.75 * (1 - fr), width=2)
    crossed = t >= b["cross"]
    hud(ctx, [("ID", "OR-7"), ("DATE", "2011-12-28" if t > 2.5 else "2011-12-2_"), ("STATE", "CA" if crossed else "OR")],
        smooth(ramp(t, 0.5, 2.0)))
    approx_tag(ctx, smooth(ramp(t, 1.0, 2.5)), note="track approximate")
    # title over the sky
    ta = smooth(ramp(t, b["title"], b["title"] + 1.8))
    text(ctx, "DISPERSAL", W / 2, 300, 110, INK, ta, SANS_L, anchor="c", track=22)
    ctx.set_source_rgba(*hexc(EMBER, ta)); ctx.set_line_width(2)
    ctx.move_to(W / 2 - 44, 340); ctx.line_to(W / 2 + 44, 340); ctx.stroke()
    vignette(ctx, 0.6)
    draw_captions(ctx, sc["captions"], t)
    fade_black(ctx, 1 - smooth(ramp(t, 0, 2.0)))
    fade_black(ctx, smooth(ramp(t, sc["duration"] - 1.0, sc["duration"])))
