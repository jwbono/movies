"""Scene 3 — Why they walk. Seeded live simulation: juveniles jitter inside the natal territory,
several disperse as correlated random walks, most are lost, one founds a new territory."""
from lib.core import *

SEED = 7
N_JUV, N_DISP = 10, 7
NATAL = (560.0, 470.0)
TARGET = (1460.0, 390.0)       # an empty patch of terrain
FPS = 30


def setup(sc):
    b = sc["beats"]
    rng = np.random.default_rng(SEED)
    T = sc["duration"]; n = int(T * FPS) + 2
    t_break = b["breakout"]; t_found = b["founder"]
    pos = np.zeros((N_JUV, n, 2)); alive = np.ones((N_JUV, n)); settled = np.zeros(n)
    # jitter inside the natal blob (bounded Brownian motion)
    p = np.array(NATAL) + rng.normal(0, 30, (N_JUV, 2))
    hd = rng.uniform(0, 2 * np.pi, N_JUV)
    leave_t = np.full(N_JUV, 1e9)
    leave_t[:N_DISP] = t_break + rng.uniform(0, 3.0, N_DISP)
    leave_t[0] = t_break + 0.4                       # index 0 is the one that makes it
    death_t = np.full(N_JUV, 1e9)
    death_t[1:N_DISP] = np.sort(rng.uniform(t_break + 3.5, t_found + 2.5, N_DISP - 1))
    speed = rng.uniform(3.0, 4.6, N_JUV)
    for f in range(n):
        t = f / FPS
        for i in range(N_JUV):
            if t < leave_t[i]:
                d = np.array(NATAL) - p[i]
                p[i] += rng.normal(0, 1.6, 2) + d * 0.012
            elif t < death_t[i]:
                if i == 0:
                    to = np.array(TARGET) - p[i]
                    dist = np.linalg.norm(to)
                    want = math.atan2(to[1], to[0])
                    bias = 0.06 if t < t_found - 6 else 0.18
                    hd[i] += rng.normal(0, 0.22) + bias * math.sin(want - hd[i])
                    sp = speed[i] * min(1.0, dist / 60.0)
                else:
                    hd[i] += rng.normal(0, 0.26)
                    sp = speed[i]
                p[i] += sp * np.array([math.cos(hd[i]), math.sin(hd[i])])
                # stay on screen (reflect)
                for k, (lo, hi) in enumerate(((140, 1780), (180, 800))):
                    if p[i][k] < lo or p[i][k] > hi:
                        hd[i] = math.pi - hd[i] if k == 0 else -hd[i]
                        p[i][k] = min(max(p[i][k], lo), hi)
            else:
                alive[i, f] = 0
            pos[i, f] = p[i]
    return {"pos": pos, "alive": alive, "leave": leave_t, "death": death_t, "cam": Cam(-120.75, 41.35, 0.16)}


def frame(ctx, t, sc, st, q):
    b = sc["beats"]
    f = min(int(t * FPS), st["pos"].shape[1] - 1)
    draw_terrain(ctx, st["cam"], ("west", "ncal"), 0.85, q)
    ctx.set_source_rgba(*hexc(SLATE, 0.25)); ctx.paint()
    a_in = smooth(ramp(t, 0, 1.5))
    territory(ctx, *NATAL, 150, a_in, seed=5, t=t)
    # the new territory, founded by the one that made it
    fa = smooth(ramp(t, b["founder"], b["founder"] + 4))
    territory(ctx, *TARGET, 135 * (0.5 + 0.5 * fa), fa, seed=9, t=t)
    lost = 0
    for i in range(N_JUV):
        tr = st["pos"][i, : f + 1]
        lt = st["leave"][i]
        if t > lt:
            k0 = int(lt * FPS)
            seg = tr[k0:]
            if len(seg) > 1:
                dead = t >= st["death"][i]
                fade_a = 1 - smooth(ramp(t, st["death"][i], st["death"][i] + 3.0)) if dead else 1.0
                trail(ctx, seg, 1.0, width=1.8, alpha=0.9 * max(fade_a, 0.25 if dead else 1), fade_len=45,
                      base_alpha=0.18 if i else 0.4, color=EMBER)
        x, y = tr[-1]
        if t >= st["death"][i]:
            lost += 1
            fa_d = 1 - smooth(ramp(t, st["death"][i], st["death"][i] + 1.6))
            glow_dot(ctx, x, y, 4.5, color=MUTED, alpha=fa_d, halo=2.5)
            # small cross where the walk ended
            ca = 0.55 * smooth(ramp(t, st["death"][i], st["death"][i] + 0.6))
            ctx.set_source_rgba(*hexc(MUTED, ca)); ctx.set_line_width(1.4)
            ctx.move_to(x - 6, y - 6); ctx.line_to(x + 6, y + 6); ctx.move_to(x - 6, y + 6); ctx.line_to(x + 6, y - 6); ctx.stroke()
        else:
            glow_dot(ctx, x, y, 5.5 if i == 0 and t > lt else 4.5, alpha=a_in, halo=3.5)
    settled = 1 if t >= b["founder"] + 1 else 0
    gone = sum(1 for i in range(N_JUV) if t > st["leave"][i])
    label(ctx, "natal territory", NATAL[0], NATAL[1] + 200, a_in * 0.9, 30, MUTED, anchor="c", face=SANS_L)
    label(ctx, "an empty territory", TARGET[0], TARGET[1] + 190, smooth(ramp(t, b["founder"] - 4, b["founder"] - 2)) * 0.9, 30, MUTED, anchor="c", face=SANS_L)
    if fa > 0.05:
        label(ctx, "a new pack", TARGET[0], TARGET[1] - 165, fa, 32, EMBER, anchor="c")
    hud(ctx, [("RUN", f"seed {SEED}"), ("LEFT", f"{gone}"), ("LOST", f"{lost}"), ("SETTLED", f"{settled}")],
        smooth(ramp(t, 1, 2.5)), title="SIMULATION")
    text(ctx, "seeded random walk · illustrative, not data", W - 64, 98, 28, MUTED, smooth(ramp(t, 1, 2.5)) * 0.9, SANS_L, anchor="r")
    vignette(ctx)
    draw_captions(ctx, sc["captions"], t)
