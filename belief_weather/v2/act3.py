"""Act III prototype: populations. Shocks fade or stick; many possible histories; timing matters.

  python -m v2.act3 facts
  python -m v2.act3 still <t> ...     -> v2/out/act3_<t>.png
  python -m v2.act3 anim              -> v2/out/act3_preview.mp4

Model (one belief, -1..+1, 2,000 people in 40 communities of 50, plus cross-community ties):
  b <- b + MU * [ (1-S) * tanh(BETA * mean(friends' b) + shock + common news) + S * (own anchor + drift) - b ] + noise
BETA is how much people take their cue from their friends. Above about 1/(1-S) the population has two
stable states, so a shock can tip it and it stays tipped (hysteresis). Below, every shock fades.
"""
import math, os, subprocess, sys
import numpy as np, cairo, scipy.sparse as sp
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.core import *
from v2.lib.spine import ladder, tile_rect

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "v2", "out")
DUR = 118.0
N, C, CS = 2000, 40, 50
S, MU, NOISE = 0.4, 0.2, 0.03
LOOSE, TIGHT = 0.8, 2.5          # BETA for the two populations
STEPS, PER_YEAR = 300, 5         # 60 simulated years
RUNS = 200
SAMPLE = 360                     # people drawn in the strips

CARDS = [
    (0.4, 9.6, "SCALING UP", ["2,000 people in 40 communities, standing in for millions", "each dot a person · the band holds the middle 80%"]),
    (10.0, 31.6, "A SHOCK", ["The same push hits two populations", "loose ties: it fades · tight ties: it sticks"]),
    (32.0, 59.6, "MANY POSSIBLE HISTORIES", ["Same shocks, {runs} runs, different everyday news", "a big push moves all {fan_up}; a smaller one splits them"]),
    (60.0, 86.6, "TIMING", ["The same push, {gap} years apart", "early, it fades · later, the population tips {early} years ahead of schedule"]),
    (87.0, 105.6, "IS THIS REAL?", ["Tipping is easy to model and hard to prove", "{centola}"]),
    (106.0, 118.0, "NEXT", ["75 years of real American beliefs", "which shocks faded, and which stuck?"]),
]
CENTOLA = "lab groups: a committed ~25% overturned a convention (Centola et al. 2018) · a naming game, not politics"


def header(ctx, t, F):
    for t0, t1, eyebrow, lines in CARDS:
        a = fade(t, t0, t1, 0.5, 0.5)
        if a <= 0: continue
        text(ctx, eyebrow, 64, 72, 28, MUTED, a, MONO, track=2)
        for i, s in enumerate(lines):
            text(ctx, s.format(**F), 64, 128 + 46 * i, 40 if i == 0 else 30, INK if i == 0 else MUTED, a, SANS if i == 0 else SANS_L)


# ------------------------------------------------------------------ model
def network(rng):
    rows, cols = [], []
    for c in range(C):
        idx = np.arange(c * CS, c * CS + CS)
        for i in idx:
            for j in rng.choice(idx, 3, replace=False):
                if i != j: rows += [i, j]; cols += [j, i]
    for _ in range(1500):
        i, j = rng.choice(N, 2, replace=False); rows += [i, j]; cols += [j, i]
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), (N, N)); A.data[:] = 1
    return sp.diags(1 / np.asarray(A.sum(1)).ravel()) @ A


def pulses(*ps):
    """ps: (start_year, amplitude, years)."""
    h = np.zeros(STEPS)
    for y0, amp, d in ps: h[int(y0 * PER_YEAR):int((y0 + d) * PER_YEAR)] += amp
    return h


def run(A, a, beta, h, drift=None, runs=1, news=0.0, seed=0, b0=-0.6, keep=None):
    """returns mean (T+1, runs), p10, p90 and (if keep) the sampled people's beliefs (T+1, len(keep))."""
    r = np.random.default_rng(seed)
    drift = np.zeros(STEPS) if drift is None else drift
    b = np.full((N, runs), b0) + r.normal(0, 0.2, (N, runs))
    cn = np.zeros(runs)
    M, LO, HI, K = [b.mean(0)], [np.percentile(b, 10, 0)], [np.percentile(b, 90, 0)], []
    if keep is not None: K.append(b[keep, 0].copy())
    for t in range(STEPS):
        cn = 0.9 * cn + r.normal(0, news, runs)              # everyday news: slow, shared within a run
        tgt = (1 - S) * np.tanh(beta * (A @ b) + h[t] + cn) + S * (a[:, None] + drift[t])
        b = b + MU * (tgt - b) + r.normal(0, NOISE, b.shape)
        M.append(b.mean(0))
        if runs == 1: LO.append(np.percentile(b, 10, 0)); HI.append(np.percentile(b, 90, 0))
        if keep is not None: K.append(b[keep, 0].copy())
    out = dict(m=np.array(M))
    if runs == 1: out.update(lo=np.array(LO), hi=np.array(HI))
    if keep is not None: out["k"] = np.array(K)
    return out


SHOCK = (12, 1.5, 3)                     # beat 2: one push, year 12, 3 years long
FAN = [(10, 2.2, 3), (36, -0.5, 3)]      # beat 3: a big push up, then a medium push down
DRIFT = (-0.35, 0.3)                    # beat 4: slow drift in people's own leanings (e.g. generations turning over)
PUSH, EARLY, LATE = (0.5, 3), 10, 30


def simulate():
    rng = np.random.default_rng(2)
    A = network(rng); a = rng.normal(0, 0.8, N)
    keep = rng.choice(N, SAMPLE, replace=False)
    out = dict(keep=keep)
    out["loose"] = run(A, a - 0.2, LOOSE, pulses(SHOCK), keep=keep, b0=-0.2, seed=1)
    out["tight"] = run(A, a - 0.05, TIGHT, pulses(SHOCK), keep=np.arange(N), b0=-0.5, seed=1)
    full = out["tight"]["k"]; out["tight"]["k"] = full[:, keep]
    out["grid0"], out["final"] = full[5].copy(), full[-1].copy()      # everyone: at year 1 (opening grid), at the end
    out["fan"] = run(A, a, TIGHT, pulses(*FAN), runs=RUNS, news=0.05, seed=3)
    dr = np.linspace(*DRIFT, STEPS)
    out["none"] = run(A, a, TIGHT, np.zeros(STEPS), drift=dr, seed=4, keep=keep)
    out["early"] = run(A, a, TIGHT, pulses((EARLY, *PUSH)), drift=dr, seed=4)
    out["late"] = run(A, a, TIGHT, pulses((LATE, *PUSH)), drift=dr, seed=4)
    return out


def flip_year(m):
    i = np.where(m[:, 0] > 0)[0]
    return i[0] / PER_YEAR if len(i) else None


def facts(R):
    end = R["fan"]["m"][-1]; pre2 = R["fan"]["m"][int(FAN[1][0] * PER_YEAR)]
    fn, fe, fl = flip_year(R["none"]["m"]), flip_year(R["early"]["m"]), flip_year(R["late"]["m"])
    lm, tm = R["loose"]["m"][:, 0], R["tight"]["m"][:, 0]
    i0 = int(SHOCK[0] * PER_YEAR)
    return dict(runs=RUNS, gap=LATE - EARLY, centola=CENTOLA,
                fan_up=int((R['fan']['m'][int(15 * PER_YEAR)] > 0).sum()), fan_back=int((end < 0).sum()), fan_stay=int((end > 0).sum()),
                flip_none=fn, flip_early=fe, flip_late=fl,
                early=(round(fn - fl) if fn and fl else None),
                loose_pre=lm[i0], loose_peak=lm[i0:i0 + 40].max(), loose_end=lm[-1],
                tight_pre=tm[i0], tight_peak=tm[i0:i0 + 40].max(), tight_end=tm[-1])


# ------------------------------------------------------------------ drawing
TX0, TX1 = 150, 1440               # time axis
SX0, SX1 = 1540, 1840              # the strip of people


def tx(step): return TX0 + (TX1 - TX0) * step / STEPS


def axis(ctx, cy, hh, a, label=True):
    line(ctx, TX0, cy, TX1, cy, DIM, 0.8 * a, 1.0, dash=[4, 6])
    for y in (0, 20, 40, 60):
        x = tx(y * PER_YEAR)
        line(ctx, x, cy + hh + 8, x, cy + hh + 16, MUTED, 0.6 * a, 1.0)
        if label: text(ctx, f"yr {y}", x, cy + hh + 44, 24, MUTED, 0.8 * a, MONO, anchor="c")


def trace(ctx, m, cy, hh, upto, col, a, width=3.0, lo=None, hi=None):
    n = int(clamp(upto / STEPS) * STEPS) + 1
    if n < 2: return
    xs = [tx(i) for i in range(n)]
    if lo is not None:
        ctx.set_source_rgba(*hexc(MUTED, 0.18 * a))
        ctx.move_to(xs[0], cy - hi[0] * hh)
        for i in range(1, n): ctx.line_to(xs[i], cy - hi[i] * hh)
        for i in range(n - 1, -1, -1): ctx.line_to(xs[i], cy - lo[i] * hh)
        ctx.close_path(); ctx.fill()
    c = col if isinstance(col, tuple) else hexc(col)
    ctx.set_source_rgba(c[0], c[1], c[2], a); ctx.set_line_width(width)
    ctx.move_to(xs[0], cy - m[0] * hh)
    for i in range(1, n): ctx.line_to(xs[i], cy - m[i] * hh)
    ctx.stroke()


def strip(ctx, vals, cy, hh, a, r=3.2, seed=0):
    jit = np.random.default_rng(seed).uniform(0, 1, len(vals))
    col = diverge(np.clip(vals / 0.7, -1, 1))
    for v, j, c in zip(vals, jit, col):
        dot(ctx, SX0 + j * (SX1 - SX0), cy - clamp(v / 1.15, -1, 1) * hh, r, tuple(float(x) for x in c), 0.9 * a)


def ends(ctx, cy, hh, a):
    text(ctx, "for", TX0 - 24, cy - hh + 10, 26, CORAL, a, SANS_L, anchor="r")
    text(ctx, "against", TX0 - 24, cy + hh, 26, BLUE, a, SANS_L, anchor="r")


def mark(ctx, year, amp, cy, hh, a):
    x = tx(year * PER_YEAR); y = cy - hh - 18 if amp > 0 else cy + hh + 18
    dy = 14 if amp > 0 else -14
    ctx.set_source_rgba(*hexc(GOLD, a)); ctx.move_to(x - 9, y - dy); ctx.line_to(x + 9, y - dy); ctx.line_to(x, y); ctx.close_path(); ctx.fill()


def _strip_xy(vals, seed=0):
    jit = np.random.default_rng(seed).uniform(0, 1, len(vals))
    return SX0 + jit * (SX1 - SX0), 600 - np.clip(vals / 1.15, -1, 1) * 260


def opening(ctx, t, R):
    """0-5.5 s: Act II ended on 40 communities; here are this act's 40 x 50 people on the same grid.
    The 360 we follow fly into the strip; the rest fade."""
    b = R["grid0"]; rng = np.random.default_rng(21)
    u = rng.uniform(0.06, 0.94, (N, 2))
    gx = np.empty(N); gy = np.empty(N)
    for c in range(C):
        x, y, w, h = tile_rect(c); sl = slice(c * CS, (c + 1) * CS)
        gx[sl] = x + u[sl, 0] * w; gy[sl] = y + u[sl, 1] * h
    col = diverge(np.clip(b / 0.7, -1, 1))
    K = R["keep"]; mask = np.zeros(N, bool); mask[K] = True
    fo = 1 - smooth(ramp(t, 2.6, 4.2))
    for i in np.where(~mask)[0]:
        if fo > 0: dot(ctx, gx[i], gy[i], 2.4, tuple(float(x) for x in col[i]), 0.9 * fo)
    sx, sy = _strip_xy(R["tight"]["k"][5])
    f = smooth(ramp(t, 2.6, 5.4))
    for j, i in enumerate(K):
        dot(ctx, lerp(gx[i], sx[j], f), lerp(gy[i], sy[j], f), lerp(2.4, 3.2, f), tuple(float(x) for x in col[i]), 0.9)


_CLOUD = None
def act4_cloud():
    """Act IV's first frame: where its simulated adults sit in 1952, and their colours."""
    global _CLOUD
    if _CLOUD is None:
        from v2 import act4
        meta, s4, _ = act4.load()
        out = act4.cloud(s4, 1952.0, "schools")
        X, Y, col = out[6], out[7], out[8]
        idx = np.random.default_rng(23).permutation(len(X))[:N]
        _CLOUD = (X[idx], Y[idx], col[idx])
    return _CLOUD


def closing(ctx, t, R):
    """106-118 s: the whole population gathers into the exact cloud Act IV opens on (1952, real-data fit)."""
    b = R["final"]
    a = smooth(ramp(t, 106.0, 107.0))
    sx, sy = _strip_xy(b, seed=3)
    tx, ty, tcol = act4_cloud(); n = len(tx)
    f = smooth(ramp(t, 107.5, 111.5)); fc = smooth(ramp(t, 110.0, 112.5))
    col = diverge(np.clip(b / 0.7, -1, 1))
    for i in range(n):
        c = tuple(float(x) for x in col[i] * (1 - fc) + tcol[i] * fc)
        dot(ctx, lerp(sx[i], tx[i], f), lerp(sy[i], ty[i], f), lerp(2.2, 2.6, f), c, 0.8 * a)


def draw(ctx, t, R, F):
    header(ctx, t, F)
    K = R["keep"]
    # beat 1: one population, its band and its people
    a1 = fade(t, -1.0, 10.2, 0.8, 0.6)
    if t < 5.6: opening(ctx, t, R)
    if a1 > 0 and t >= 4.4:
        cy, hh = 600, 260; d = R["tight"]
        up = max(ramp(t, 5.6, 9.6) * 50, 5)        # first 10 years, quiet
        ac = a1 * smooth(ramp(t, 4.4, 5.6))
        ends(ctx, cy, hh, ac); axis(ctx, cy, hh, ac)
        trace(ctx, d["m"][:, 0], cy, hh, up, INK, ac, 3, d["lo"][:, 0], d["hi"][:, 0])
        if t >= 5.5: strip(ctx, d["k"][int(up)], cy, hh, a1)
        text(ctx, "the people, now", SX0, cy + hh + 44, 24, MUTED, ac, MONO)
    # beat 2: same push, loose vs tight
    a2 = fade(t, 10.0, 32.2, 0.6, 0.6)
    if a2 > 0:
        up = 50 + smooth(ramp(t, 11.5, 30.0)) * (STEPS - 50)
        for k, (nm, cy, lab) in enumerate([("loose", 420, "loose ties"), ("tight", 770, "tight ties")]):
            d = R[nm]; hh = 130
            ends(ctx, cy, hh, a2); axis(ctx, cy, hh, a2, label=(k == 1))
            trace(ctx, d["m"][:, 0], cy, hh, up, INK, a2, 3, d["lo"][:, 0], d["hi"][:, 0])
            strip(ctx, d["k"][int(up)], cy, hh, a2, 2.6)
            text(ctx, lab, TX0, cy - hh - 22, 30, INK, a2, SANS)
            if up >= SHOCK[0] * PER_YEAR: mark(ctx, SHOCK[0], 1, cy, hh, a2)
            if up >= STEPS - 1:
                verdict = "back where it started" if nm == "loose" else "stayed tipped"
                text(ctx, verdict, TX1 - 10, cy - d["m"][-1, 0] * hh - 24, 28, INK, a2 * fade(t, 30.0, 32.2, 0.4, 0.4), SANS, anchor="r")
    # beat 3: the fan
    a3 = fade(t, 32.0, 60.2, 0.6, 0.6)
    if a3 > 0:
        cy, hh = 600, 260; m = R["fan"]["m"]
        up = smooth(ramp(t, 34.0, 55.0)) * STEPS
        ends(ctx, cy, hh, a3); axis(ctx, cy, hh, a3)
        for j in range(RUNS):
            c = (0.85, 0.87, 0.9) if t < 55.5 else tuple(float(x) for x in diverge(np.clip(np.array([m[-1, j] / 0.5]), -1, 1))[0])
            trace(ctx, m[:, j], cy, hh, up, c, 0.10 * a3 + (0.12 * a3 if t >= 55.5 else 0), 1.2)
        for y0, amp, _ in FAN:
            if up >= y0 * PER_YEAR: mark(ctx, y0, amp, cy, hh, a3)
        strip(ctx, m[int(up)], cy, hh, a3, 4.0, seed=5)
        text(ctx, "each dot a history", SX0, cy + hh + 44, 24, MUTED, a3, MONO)
        if t >= 55.5:
            aa = a3 * smooth(ramp(t, 55.5, 56.5))
            text(ctx, f"{F['fan_stay']} stay up", TX1 + 20, cy - 0.45 * hh - 60, 28, CORAL, aa, MONO, anchor="r")
            text(ctx, f"{F['fan_back']} fall back", TX1 + 20, cy + 0.45 * hh + 70, 28, BLUE, aa, MONO, anchor="r")
    # beat 4: timing
    a4 = fade(t, 60.0, 87.2, 0.6, 0.6)
    if a4 > 0:
        cy, hh = 600, 260
        up = smooth(ramp(t, 62.0, 82.0)) * STEPS
        ends(ctx, cy, hh, a4); axis(ctx, cy, hh, a4)
        for nm, col, w, lab in [("early", MUTED, 2.6, ""), ("none", DIM, 2.0, ""), ("late", INK, 3.2, "")]:
            m = R[nm]["m"][:, 0]
            trace(ctx, m, cy, hh, up, col, a4, w)
        for y0, nm in [(EARLY, "early"), (LATE, "late")]:
            if up >= y0 * PER_YEAR: mark(ctx, y0, 1, cy, hh, a4)
        if up >= STEPS - 1:
            ab = a4 * fade(t, 82.5, 87.2, 0.5, 0.5)
            x0, y0 = 960, cy + 0.62 * hh
            text(ctx, f"push in yr {LATE}: tips in yr {F['flip_late']:.0f}", x0, y0, 28, INK, ab, MONO)
            text(ctx, f"push in yr {EARLY}: fades, tips in yr {F['flip_early']:.0f}", x0, y0 + 42, 28, MUTED, ab, MONO)
            text(ctx, f"no push: tips in yr {F['flip_none']:.0f}", x0, y0 + 84, 28, MUTED, ab, MONO)
    # beat 5-6: the honesty card over the faded fan, then hand-off
    a5 = fade(t, 87.0, 106.6, 0.8, 1.0)
    if a5 > 0:
        cy, hh = 600, 260; m = R["fan"]["m"]
        for j in range(0, RUNS, 2):
            c = tuple(float(x) for x in diverge(np.clip(np.array([m[-1, j] / 0.5]), -1, 1))[0])
            trace(ctx, m[:, j], cy, hh, STEPS, c, 0.08 * a5, 1.2)
    if t >= 106.0: closing(ctx, t, R)
    ladder(ctx, 2 + smooth(ramp(t, 112.0, 116.5)))
    tag(ctx, "MODEL", "POPULATION", "simulated people, not fitted to data", 1.0)


def surface(scale):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W * scale), int(H * scale))
    ctx = cairo.Context(surf); setup_ctx(ctx, scale); paint_bg(ctx)
    return surf, ctx


def still(t, scale=1.0, R=None, F=None):
    R = R or simulate(); F = F or facts(R)
    surf, ctx = surface(scale); draw(ctx, float(t), R, F)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"act3_{float(t):05.1f}.png"); surf.write_to_png(p); return p


def anim(scale=0.5, fps=30):
    R = simulate(); F = facts(R)
    w, h = int(W * scale), int(H * scale)
    p = os.path.join(OUT, "act3_preview.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    for i in range(int(DUR * fps)):
        surf, ctx = surface(scale); draw(ctx, i / fps, R, F)
        surf.flush(); ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); ff.wait(); return p


if __name__ == "__main__":
    if sys.argv[1] == "facts":
        R = simulate(); F = facts(R); F.pop("centola")
        for k, v in F.items(): print(k, np.round(v, 2) if isinstance(v, (float, np.ndarray)) else v)
    elif sys.argv[1] == "still":
        R = simulate(); F = facts(R)
        for t in sys.argv[2:]: print(still(t, R=R, F=F))
    else: print(anim())
