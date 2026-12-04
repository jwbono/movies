"""Scene 0, cold open: 50,000 points fade in as a gas; currents form, spin up, merge and split.
Ends pushing into a single point (the camera never cuts: Scene 1 continues the push)."""
import math, os
import numpy as np
from lib import core
from lib.core import *
from lib.sims import S0_HZ, CACHE

U = 480.0  # latent unit -> logical px


def setup(sc):
    P = np.load(os.path.join(CACHE, "s0_pos.npy"), mmap_mode="r")
    C = np.load(os.path.join(CACHE, "s0_centers.npy"))
    rng = np.random.default_rng(3)
    appear = rng.uniform(0.3, 6.5, P.shape[1]) ** 1.0
    jitter = rng.uniform(0.6, 1.2, P.shape[1])
    # the point we push into at the end: a bright member near the merged current
    last = np.asarray(P[-1], np.float32)
    d = np.hypot(last[:, 0] + 0.5, last[:, 1] - 0.16)
    hero = int(np.argsort(d)[40])
    return dict(P=P, C=C, appear=appear, jitter=jitter, hero=hero)


def positions(st, t):
    f = min(t * S0_HZ, st["P"].shape[0] - 1.001)
    i = int(f); a = f - i
    p0 = np.asarray(st["P"][i], np.float32); p1 = np.asarray(st["P"][i + 1], np.float32)
    return p0 * (1 - a) + p1 * a, st["C"][i]


def conviction(p, C):
    # brightness = conviction: highest inside a current, lowest in the diffuse gas
    best = np.zeros(len(p), np.float32)
    for cx, cy, s, _ in C:
        if s < 0.02: continue
        d2 = (p[:, 0] - cx) ** 2 + (p[:, 1] - cy) ** 2
        best = np.maximum(best, s * np.exp(-d2 / 0.12))
    return 0.45 + 0.55 * best


def camera(t, st, p):
    """zoom 1 until 36 s, then push toward the hero point."""
    z = math.exp(ease(t, 35.5, 40.0) * math.log(9.0))
    hx, hy = p[st["hero"]]
    k = ease(t, 35.0, 39.0)
    return hx * k, hy * k, z


def frame(ctx, t, sc, st, scale):
    p, C = positions(st, t)
    cu, cv, z = camera(t, st, p)
    x = W / 2 + (p[:, 0] - cu) * U * z
    y = H / 2 - (p[:, 1] - cv) * U * z
    a = np.clip((t - st["appear"]) / 1.5, 0, 1) ** 2
    conv = conviction(p, C)
    col = diverge(p[:, 0] / 1.25)
    cv_ = Canvas(scale)
    tw = ease(t, 30.5, 33.0) * (1 - ease(t, 35.0, 36.5))   # dim under the title
    wgt = 1.1 * a * conv * st["jitter"] * (1 - 0.45 * tw)
    cv_.points(x, y, col, wgt, size=1.0 + 0.5 * (z - 1))
    # hero point brightens as we approach
    hk = ease(t, 36.0, 39.5)
    if hk > 0:
        h = st["hero"]
        cv_.points(np.array([x[h]]), np.array([y[h]]), np.array([[1.0, 0.93, 0.88]]), 1.5 + 30 * hk, size=4 + 26 * hk)
    cv_.blit(ctx, exposure=1.2, glow_amt=0.55, glow_sigma=8)
    vignette(ctx, 0.35)
    # title
    ta = fade(t, 30.5, 35.6, 1.4, 1.0)
    if ta > 0:
        text(ctx, "Belief Weather", W / 2, H / 2 + 20, 104, INK, ta, SANS_L, anchor="c", track=2)
        text(ctx, "a film about how opinions move", W / 2, H / 2 + 86, 32, MUTED, ta * 0.9, SANS_L, anchor="c", track=1)
    clock(ctx, t, "—", alpha=fade(t, 1.0, 39.0, 1.5, 1.0) * 0.9)
    tag(ctx, "MODEL", "AGENT SIMULATION", "50,000 agents", alpha=fade(t, 2.0, 39.2, 1.0, 0.8))
    captions(ctx, sc, t)
    fade_black(ctx, 1 - smooth(ramp(t, 0, 1.2)))
