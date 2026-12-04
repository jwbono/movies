"""Scene 5 — The bill. Sierra Valley; cattle losses blink out; four wolves go out; empty valley."""
from lib.core import *

VALLEY = (-120.33, 39.71)
TRUCKEE = (-120.183, 39.328)
N_LOSS = 70
CULL_N = 4


def setup(sc):
    rng = np.random.default_rng(12)
    # 70 markers on a loose grid over the valley floor (arrangement illustrative)
    gx, gy = np.meshgrid(np.linspace(-0.13, 0.13, 10), np.linspace(-0.065, 0.065, 7))
    ll = np.stack([gx.ravel() + VALLEY[0], gy.ravel() + VALLEY[1]], -1) + rng.normal(0, 0.006, (70, 2))
    order = rng.permutation(N_LOSS)
    wolves = rng.normal(0, 1, (7, 2))
    ph = rng.uniform(0, 6.28, (7, 2))
    return {"cam0": Cam(-120.3, 39.50, 0.097), "cam1": Cam(-120.3, 39.51, 0.089), "ll": ll, "order": order,
            "wolves": wolves, "ph": ph}


def frame(ctx, t, sc, st, q):
    b = sc["beats"]
    cam = cam_lerp(st["cam0"], st["cam1"], smooth(t / sc["duration"]))
    draw_terrain(ctx, cam, ("west", "ncal", "sierra", "svalley"), 1.0, q)
    draw_water(ctx, cam, 0.8)
    vx, vy = cam.xy(*VALLEY)
    s = 1 / cam.kmpp
    # labels for place
    tx, ty = cam.xy(*TRUCKEE)
    glow_dot(ctx, tx, ty, 3, color=INK, alpha=0.7, halo=2)
    text(ctx, "Truckee", tx + 14, ty + 8, 28, INK, 0.8, SANS_L)
    lx, ly = cam.xy(-120.12, 39.27)
    text(ctx, "Lake Tahoe", lx, ly - 18, 28, MUTED, 0.85, SANS_L)
    text(ctx, "S I E R R A   V A L L E Y", vx, vy - 13 * s - 40, 30, INK, 0.75 * smooth(ramp(t, 0.5, 2.5)), SANS_L, anchor="c")

    # pack territory over the valley; dims after the removal
    pa = smooth(ramp(t, 0.5, 2.5)) * (1 - 0.85 * smooth(ramp(t, b["cull"] + 3, b["empty"])))
    territory(ctx, vx, vy, 15 * s, pa, seed=44, t=t)

    # livestock losses
    nlost = int(N_LOSS * ramp(t, b["cattle0"], b["cattle1"]))
    ma = smooth(ramp(t, 2.5, 4.5))
    for i, (lo, la) in enumerate(st["ll"]):
        x, y = cam.xy(lo, la)
        rank = int(np.where(st["order"] == i)[0][0])
        if rank < nlost:
            tl = b["cattle0"] + (b["cattle1"] - b["cattle0"]) * rank / N_LOSS
            f = ramp(t, tl, tl + 0.5)
            a = 1 - smooth(f)
            if f < 1:
                ctx.set_source_rgba(*hexc(CONFLICT, 0.35 * (1 - f))); ctx.arc(x, y, 6 + 14 * f, 0, 6.283); ctx.fill()
            ctx.set_source_rgba(*hexc(CONFLICT, 0.22 * ma)); ctx.set_line_width(1)
            ctx.rectangle(x - 4, y - 4, 8, 8); ctx.stroke()
        else:
            a = 1
        if a > 0.01:
            ctx.set_source_rgba(*hexc(CONFLICT, 0.9 * a * ma)); ctx.rectangle(x - 4.5, y - 4.5, 9, 9); ctx.fill()

    # the wolves
    alive = 7
    for k in range(7):
        ox = 9 * math.sin(t * 0.35 + st["ph"][k, 0]) + st["wolves"][k, 0] * 4
        oy = 6 * math.sin(t * 0.29 + st["ph"][k, 1]) + st["wolves"][k, 1] * 3
        x, y = vx + ox * s * 0.9, vy + oy * s * 0.9
        a = pa / max(pa, 1e-3) * smooth(ramp(t, 0.5, 2.5))
        if k < CULL_N:
            tc = b["cull"] + k * 1.2
            a *= 1 - smooth(ramp(t, tc, tc + 0.5))
            if t >= tc + 0.25: alive -= 1
            f = ramp(t, tc, tc + 1.6)
            if 0 < f < 1: ring_pulse(ctx, x, y, 6 + 40 * f, 0.8 * (1 - f), color=CONFLICT)
        else:
            # remaining juveniles drift out of the valley
            d = smooth(ramp(t, b["cull"] + 5, b["empty"] + 1))
            ang = k * 2.1
            x += math.cos(ang) * d * 30 * s; y += math.sin(ang) * d * 22 * s
            a *= 1 - smooth(ramp(t, b["cull"] + 6.5, b["empty"] + 0.5))
            if t > b["empty"]: alive -= 1
        glow_dot(ctx, x, y, 5.5, alpha=a, halo=3.5)

    ca = fade(t, b["cull"], b["empty"] + 1, 0.6, 1.5)
    text(ctx, "Oct 2025 · 4 wolves lethally removed", vx, vy + 15 * s + 50, 30, CONFLICT, ca, SANS, anchor="c")
    text(ctx, "CDFW sought to capture and relocate the remaining juveniles", vx, vy + 15 * s + 88, 28, MUTED,
         fade(t, b["cull"] + 5, b["empty"] + 1, 0.8, 1.5), SANS_L, anchor="c")
    na = fade(t, b["cattle0"] - 0.5, b["cull"] + 1, 0.8, 1.2)
    text(ctx, "each square: one livestock loss attributed to the pack, Mar 28 – Sep 10, 2025", W / 2, 186, 28, MUTED, na, SANS_L, anchor="c")
    text(ctx, "(arrangement illustrative)", W / 2, 224, 28, MUTED, na * 0.8, SANS_L, anchor="c")
    hud(ctx, [("PACK", "Beyem Seyo"), ("LOSSES", f"{nlost}"), ("WOLVES", f"{max(alive, 0) if t > 1 else 7}")],
        smooth(ramp(t, 0.5, 2)) * (1 - smooth(ramp(t, b["empty"] + 2, b["empty"] + 4))))
    approx_tag(ctx, smooth(ramp(t, 0.5, 2)) * (1 - smooth(ramp(t, b["empty"] + 2, b["empty"] + 4))), note="territory approximate")
    vignette(ctx)
    draw_captions(ctx, sc["captions"], t)
