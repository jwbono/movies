"""Scene 3, the election cycle (YEARS): the cloud oscillates against a moving POLICY marker (thermostat,
drawn as a control loop), then the real series: House seat change for the president's party, 1938-2026."""
import json, math, os
import numpy as np
from lib.core import *

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T_BARS0, BAR_DT = 19.5, 0.5          # music.py reads these for the ticks
T_CLOUD_OFF = 18.5


def setup(sc):
    m = json.load(open(os.path.join(ROOT, "data", "midterms.json")))["rows"]
    rng = np.random.default_rng(8)
    n = 7000
    base = np.c_[rng.normal(0, 0.42, n), rng.normal(0, 0.28, n)]
    ph = rng.uniform(0, 6.28, n)
    return dict(m=m, base=base, ph=ph)


def policy(t):
    # policy swings after each 'election' (every ~4.5 s), damped
    k = math.floor((t - 1.0) / 4.5)
    side = 1 if k % 2 == 0 else -1
    amp = 0.55 * math.exp(-max(k, 0) * 0.08)
    x = ramp(t - 1.0 - k * 4.5, 0, 1.4)
    prev = -side * 0.55 * math.exp(-max(k - 1, 0) * 0.08)
    return lerp(prev, side * amp, smooth(x)) if t > 1.0 else 0.0


def mood(t):
    # the public leans against policy, with a lag
    return -0.55 * policy(t - 1.1)


def cloud(cv, t, st, alpha):
    P = policy(t); M = mood(t)
    b = st["base"]
    x = W / 2 - 160 + (b[:, 0] + M) * 520
    y = H / 2 + 40 - b[:, 1] * 520 + np.sin(t * 0.9 + st["ph"]) * 4
    cv.points(x, y, diverge((b[:, 0] + M) / 0.9), 1.2 * alpha, size=2.2)
    return P, M


def loop_diagram(ctx, x, y, a, t):
    if a <= 0: return
    panel(ctx, x, y, 560, 330, a)
    text(ctx, "NEGATIVE FEEDBACK", x + 24, y + 46, 28, MUTED, a, MONO, track=1)
    bx = [(x + 30, y + 90, "public preference", "setpoint"), (x + 300, y + 90, "public mood", "response"),
          (x + 300, y + 230, "elections", ""), (x + 30, y + 230, "policy", "")]
    for (bx_, by, lab, sub) in bx:
        ctx.set_source_rgba(*hexc(DIM, a)); rounded(ctx, bx_, by, 230, 64, 6); ctx.fill()
        text(ctx, lab, bx_ + 115, by + 42, 28, INK, a, SANS_L, anchor="c")
    arrows = [((x + 260, y + 122), (x + 300, y + 122)), ((x + 415, y + 154), (x + 415, y + 230)),
              ((x + 300, y + 262), (x + 260, y + 262)), ((x + 145, y + 230), (x + 145, y + 154))]
    pulse = (t * 0.6) % 1.0
    for i, ((x0, y0), (x1, y1)) in enumerate(arrows):
        line(ctx, x0, y0, x1, y1, INK, a * (0.5 + 0.5 * (abs(pulse - i / 4) < 0.12)), 2)
    text(ctx, "−", x + 165, y + 200, 40, CORAL, a, MONO)
    text(ctx, "error = policy − preference", x + 280, y + 318, 28, MUTED, a, SANS_L, anchor="c")


def bars(ctx, t, st, a):
    m = st["m"]
    x0, y0, cw, ch = 220, 250, 1480, 480
    zero = y0 + 110
    sc_ = (ch - 110) / 75.0
    line(ctx, x0, zero, x0 + cw, zero, MUTED, a, 1.5)
    for v in (-25, -50, -75):
        yy = zero - v * sc_
        line(ctx, x0, yy, x0 + cw, yy, DIM, a * 0.6, 1, dash=[4, 6])
        text(ctx, f"{v}", x0 - 14, yy + 9, 28, MUTED, a, MONO, anchor="r")
    text(ctx, "+10", x0 - 14, zero - 10 * sc_ + 9, 28, MUTED, a, MONO, anchor="r")
    text(ctx, "House seats gained / lost by the president's party at each midterm", x0, y0 - 40, 32, INK, a, SANS_L)
    bw = cw / len(m)
    for i, r in enumerate(m):
        ta = T_BARS0 + i * BAR_DT
        k = ease(t, ta, ta + 0.35)
        if k <= 0: continue
        v = r["change"]
        x = x0 + i * bw + bw * 0.18
        h = v * sc_ * k
        last = r["year"] == 2026
        col = hexc(INK if v > 0 else ("#C9CED8" if not last else CORAL))
        ctx.set_source_rgba(col[0], col[1], col[2], a * (0.95 if last or v > 0 else 0.7))
        if v < 0: ctx.rectangle(x, zero, bw * 0.64, -h)
        else: ctx.rectangle(x, zero - h, bw * 0.64, h)
        ctx.fill()
        if last:
            ctx.set_source_rgba(*hexc(CORAL, a)); ctx.set_line_width(2); ctx.set_dash([5, 4])
            ctx.rectangle(x, zero, bw * 0.64, -h); ctx.stroke(); ctx.set_dash([])
        if i % 2 == 0 or last or v > 0:
            text(ctx, f"’{str(r['year'])[2:]}", x + bw * 0.32, zero - 22 if v < 0 else zero + 40, 28, MUTED if not last else CORAL, a * k, MONO, anchor="c")
        if v > 0 and k > 0.5:
            text(ctx, f"+{v}", x + bw * 0.32, zero - h - 14, 28, INK, a * smooth(ramp(t, ta + 0.3, ta + 0.8)), MONO, anchor="c")
    ea = a * smooth(ramp(t, T_BARS0 + 17 * BAR_DT, T_BARS0 + 17 * BAR_DT + 1))
    text(ctx, "Gains since 1938: 1998 (+5), 2002 (+8). All others: losses.", x0, y0 + ch + 56, 30, INK, ea, SANS_L)
    la = a * smooth(ramp(t, T_BARS0 + 22 * BAR_DT + 0.4, T_BARS0 + 22 * BAR_DT + 1.2))
    i = len(m) - 1
    text(ctx, "2026: ≈ −45", x0 + i * bw + bw * 0.5, zero - m[-1]["change"] * sc_ + 46, 30, CORAL, la, MONO, anchor="r")
    text(ctx, "provisional (AP count, Nov 30 2026); both chambers flipped", x0 + cw, y0 + ch + 56, 28, CORAL, la * 0.9, SANS_L, anchor="r")


def frame(ctx, t, sc, st, scale):
    cv = Canvas(scale)
    warp(cv, t, 0.0, 1.8, -1, n=1500, seed=3)
    ca = smooth(ramp(t, 0.8, 2.5)) * (1 - ease(t, T_CLOUD_OFF - 1.5, T_CLOUD_OFF))
    P = M = 0
    if ca > 0:
        P, M = cloud(cv, t, st, ca)
    # transition out: a wider cloud forms for the decades scale
    oa = ease(t, 56.0, 60.0)
    if oa > 0:
        b = st["base"]
        cv.points(W / 2 + b[:, 0] * 900 * (1.4 - 0.4 * oa), H / 2 - b[:, 1] * 900 * (1.4 - 0.4 * oa), diverge(b[:, 0] / 0.7), 2.2 * oa, size=2.4)
    cv.blit(ctx, exposure=1.0, glow_amt=0.6)
    if ca > 0:
        px = W / 2 - 160 + P * 520; mx = W / 2 - 160 + M * 520
        line(ctx, px, 200, px, 880, GOLD if False else INK, ca * 0.9, 2.5)
        text(ctx, "POLICY", px, 186, 30, INK, ca, MONO, anchor="c", track=2)
        line(ctx, mx, 240, mx, 860, MUTED, ca * 0.8, 1.5, dash=[6, 6])
        text(ctx, "public mood", mx, 222, 28, MUTED, ca, SANS_L, anchor="c")
        loop_diagram(ctx, W - 64 - 560, 220, ca * smooth(ramp(t, 4.0, 5.5)), t)
        cite(ctx, sc["screen"][0], ca * smooth(ramp(t, 8, 9)))
    ba = smooth(ramp(t, T_BARS0 - 1.0, T_BARS0)) * (1 - ease(t, 55.0, 57.0))
    if ba > 0:
        bars(ctx, t, st, ba)
    clock(ctx, t, "YEARS", counter=f"{1938 + int(clamp((t - T_BARS0) / BAR_DT, 0, 22)) * 4}" if t > T_BARS0 else f"T + {t * 0.4:04.1f} yr",
          prev_unit="WEEKS", switch=(0.3, 1.5))
    if t < T_CLOUD_OFF:
        tag(ctx, "MODEL", "THERMOSTAT", "after Wlezien 1995", alpha=fade(t, 0.8, T_CLOUD_OFF, 0.6, 0.6))
    else:
        tag(ctx, "DATA", "TIME SERIES", "Brookings Vital Statistics on Congress + AP 2026", alpha=fade(t, T_CLOUD_OFF, 60, 0.6, 0.6))
    captions(ctx, sc, t)
