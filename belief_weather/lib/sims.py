"""Agent simulations, precomputed once into cache/ so render workers can seek to any frame.

  s0_cloud    50,000 agents in a 2-D latent space: diffusion, then attraction to moving 'currents'
              (centers that spin up, merge and split). Stored at 15 Hz, float16, memory-mapped.
  s1_ising    8-belief Ising network under Glauber dynamics with a scripted temperature ('attention');
              seed searched so the final state differs from the pre-shock state.
  s2_naming   naming game with memory (after Centola & Baronchelli 2015 / Centola et al. 2018) in
              10 groups of 20 with committed minorities of 2..7 agents.
  s2_kuran    threshold cascade with private vs public preference (after Kuran 1989), kNN network.
All seeded; `build.py sims` is idempotent (skips caches that exist).
"""
import json, os
import numpy as np
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(ROOT, "cache")

# ----------------------------------------------------------------------------- s0: the cloud
S0_N, S0_HZ, S0_T = 50000, 15, 40.0


def s0_centers(t):
    """Scripted currents: (x, y, strength, spin) per center at time t (latent units)."""
    from lib.core import ease, lerp
    c = []
    a = ease(t, 8, 18)
    # A and B drift together and merge 20-28 s
    m = ease(t, 19, 28)
    c.append((lerp(-1.05, -0.55, m) + 0.05 * np.sin(t * 0.3), lerp(0.42, 0.18, m), a, +1.0))
    c.append((lerp(-0.25, -0.55, m), lerp(-0.18, 0.18, m) + 0.04 * np.sin(t * 0.4), a, -1.0 + 2 * m))
    # C splits into C1, C2 30-36 s
    s = ease(t, 29, 36)
    c.append((0.85 + 0.25 * s, 0.25 + 0.35 * s, a, +1.0))
    c.append((0.85 - 0.05 * s, 0.25 - 0.55 * s, a * s, -1.0))
    # D: a slow eddy on the right edge, E: weak low-left
    c.append((1.45, -0.55 + 0.05 * np.sin(t * 0.25), a * 0.7, +1.0))
    c.append((-1.35, -0.6, a * 0.55, -1.0))
    return np.array(c, np.float64)


@njit(cache=True, fastmath=True)
def _s0_step(P, C, dt, noise, t, seed):
    n = P.shape[0]
    np.random.seed(seed)
    for i in range(n):
        x, y = P[i, 0], P[i, 1]
        # nearest active current
        best, bd = -1, 1e9
        for k in range(C.shape[0]):
            if C[k, 2] < 0.02: continue
            d = (x - C[k, 0]) ** 2 + (y - C[k, 1]) ** 2
            if d < bd: bd, best = d, k
        vx, vy = 0.0, 0.0
        # background curl-noise flow (two drifting waves)
        vx += 0.05 * np.sin(1.7 * y + 0.21 * t) + 0.03 * np.sin(3.1 * y - 0.13 * t + 1.0)
        vy += 0.05 * np.cos(1.3 * x - 0.17 * t) + 0.03 * np.cos(2.7 * x + 0.11 * t + 2.0)
        if best >= 0:
            cx, cy, s, spin = C[best, 0], C[best, 1], C[best, 2], C[best, 3]
            dx, dy = cx - x, cy - y
            d = np.sqrt(bd) + 1e-6
            pull = s * 0.5 * max(d - 0.10, 0.0) * np.exp(-d / 0.55)
            vx += pull * dx / d; vy += pull * dy / d
            sw = s * spin * 2.4 * d * np.exp(-d * 3.0)
            vx += -sw * dy / d; vy += sw * dx / d
        P[i, 0] = x + vx * dt + noise * np.random.normal()
        P[i, 1] = y + vy * dt + noise * np.random.normal()
        # reflecting walls just outside the frame
        if P[i, 0] > 2.15: P[i, 0] = 4.3 - P[i, 0]
        if P[i, 0] < -2.15: P[i, 0] = -4.3 - P[i, 0]
        if P[i, 1] > 1.22: P[i, 1] = 2.44 - P[i, 1]
        if P[i, 1] < -1.22: P[i, 1] = -2.44 - P[i, 1]


def build_s0():
    p = os.path.join(CACHE, "s0_pos.npy")
    if os.path.exists(p): return
    rng = np.random.default_rng(11)
    n_steps = int(S0_T * S0_HZ) + 1
    P = np.c_[rng.uniform(-2.15, 2.15, S0_N), rng.uniform(-1.22, 1.22, S0_N)]
    out = np.lib.format.open_memmap(p, mode="w+", dtype=np.float16, shape=(n_steps, S0_N, 2))
    centers = []
    dt = 1 / S0_HZ
    for s in range(n_steps):
        t = s * dt
        C = s0_centers(t)
        out[s] = P.astype(np.float16)
        centers.append(C)
        noise = 0.011 * (1 - 0.35 * min(1, max(0, (t - 8) / 12)))
        _s0_step(P, C, dt, noise, t, 1000 + s)
    out.flush()
    np.save(os.path.join(CACHE, "s0_centers.npy"), np.array(centers))
    print("  s0 cloud:", out.shape)


# ----------------------------------------------------------------------------- s1: Ising beliefs
S1_FPS = 30
S1_J = None


def s1_couplings():
    """Two mutually-supporting clusters {0..3} and {4..7}, weakly opposed to each other."""
    J = np.zeros((8, 8))
    A, B = [0, 1, 2, 3], [4, 5, 6, 7]
    edges = [(0, 1, .9), (1, 2, .8), (2, 3, .9), (0, 3, .6), (0, 2, .5),
             (4, 5, .9), (5, 6, .8), (6, 7, .9), (4, 7, .6), (5, 7, .5),
             (1, 4, -.6), (2, 6, -.7), (3, 5, -.5)]
    for i, j, w in edges:
        J[i, j] = J[j, i] = w
    return J, edges


def s1_temperature(t):
    from lib.core import ease
    # relax (medium-low), frozen (very low) after the shock, heat (attention), cool to settle
    T = 0.55
    T = T + (0.05 - T) * ease(t, 14, 17)          # settle
    T = T + (1.9 - T) * ease(t, 33, 39)           # attention on
    T = T + (0.04 - T) * ease(t, 41, 50)          # resettle
    return T


def energy(s, J):
    return -0.5 * float(s @ J @ s)


def build_s1():
    p = os.path.join(CACHE, "s1_ising.json")
    if os.path.exists(p): return
    J, edges = s1_couplings()
    T_END, SHOCK, SHOCK_NODE = 60.0, 21.0, 2
    n = int(T_END * S1_FPS)
    for seed in range(5000):
        rng = np.random.default_rng(seed)
        s = rng.choice([-1, 1], 8).astype(float)
        states = []
        flips = []
        for f in range(n):
            t = f / S1_FPS
            if f == int(SHOCK * S1_FPS):
                s[SHOCK_NODE] *= -1; flips.append((f, SHOCK_NODE, "shock"))
            T = s1_temperature(t)
            if t > 4 and rng.random() < 0.22:   # ~6.6 attempted flips per second
                i = rng.integers(8)
                dE = 2 * s[i] * (J[i] @ s)
                if rng.random() < 1 / (1 + np.exp(dE / max(T, 1e-3))):
                    if not (SHOCK <= t < 33):   # frozen stretch: nothing moves (low attention)
                        s[i] *= -1; flips.append((f, int(i), "glauber"))
            states.append(s.copy())
        pre = states[int(SHOCK * S1_FPS) - 1]
        end = states[-1]
        pre_ok = energy(pre, J) <= -5.0
        new_ok = not np.array_equal(pre, end) and energy(end, J) <= -9.0
        stable_end = all(np.array_equal(states[k], end) for k in range(int(52 * S1_FPS), n))
        if pre_ok and new_ok and stable_end:
            break
    out = dict(seed=seed, J=J.tolist(), edges=edges, states=[list(map(int, x)) for x in states],
               energy=[round(energy(x, J), 3) for x in states], T=[round(s1_temperature(f / S1_FPS), 4) for f in range(n)],
               flips=flips, shock=SHOCK, shock_node=SHOCK_NODE, fps=S1_FPS)
    json.dump(out, open(p, "w"))
    print(f"  s1 ising: seed {seed}; E pre-shock {energy(pre, J):.2f}, post-shock {energy(states[int(SHOCK*S1_FPS)], J):.2f}, end {energy(end, J):.2f}")


# ----------------------------------------------------------------------------- s2: naming game
S2_GROUP, S2_MINORITY = 20, [2, 3, 3, 4, 4, 5, 5, 6, 6, 7]


def naming_game(n, n_committed, M, rounds, rng):
    """Agents keep the last M names they heard; each round everyone is paired at random and each
    says the most frequent name in memory (ties -> coin flip). Committed agents always say 'new'."""
    mem = np.zeros((n, M), np.int8)  # 0 = old convention, 1 = new
    ptr = np.zeros(n, int)
    committed = np.zeros(n, bool); committed[:n_committed] = True
    hist = []
    def say(i):
        if committed[i]: return 1
        k = mem[i].sum()
        if 2 * k > M: return 1
        if 2 * k < M: return 0
        return int(rng.random() < 0.5)
    for r in range(rounds):
        hist.append([say(i) for i in range(n)])
        perm = rng.permutation(n)
        for a, b in zip(perm[::2], perm[1::2]):
            sa, sb = say(a), say(b)
            mem[a, ptr[a] % M] = sb; ptr[a] += 1
            mem[b, ptr[b] % M] = sa; ptr[b] += 1
    hist.append([say(i) for i in range(n)])
    return np.array(hist)


def build_s2():
    p = os.path.join(CACHE, "s2_naming.json")
    if not os.path.exists(p):
        M, R = 12, 80
        groups = []
        for g, k in enumerate(S2_MINORITY):
            # seed search within a fixed rule: report the median outcome over 25 runs, animate a run close to it
            outs = []
            for sd in range(25):
                h = naming_game(S2_GROUP, k, M, R, np.random.default_rng(1000 * g + sd))
                outs.append((h[-1][k:].mean(), sd, h))
            outs.sort(key=lambda x: x[0])
            med = outs[len(outs) // 2]
            groups.append(dict(k=k, frac=k / S2_GROUP, final_mean=round(float(np.mean([o[0] for o in outs])), 3),
                               hist=med[2].tolist()))
        # dose-response over the same rule (more sizes, 40 runs each) for the curve
        curve = []
        for k in range(0, 9):
            v = [naming_game(S2_GROUP, k, M, R, np.random.default_rng(77 + 31 * k + s))[-1][k:].mean() for s in range(40)]
            curve.append(dict(frac=k / S2_GROUP, adopt=round(float(np.mean(v)), 3)))
        json.dump(dict(M=M, rounds=R, groups=groups, curve=curve), open(p, "w"))
        print("  s2 naming: final adoption by group:", [(g["k"], g["final_mean"]) for g in groups])
        print("  s2 naming curve:", [(c["frac"], c["adopt"]) for c in curve])
    p = os.path.join(CACHE, "s2_kuran.npz")
    if not os.path.exists(p):
        from scipy.spatial import cKDTree
        rng = np.random.default_rng(5)
        N = 2600
        ang = rng.uniform(0, 2 * np.pi, N); rad = np.sqrt(rng.uniform(0, 1, N))
        xy = np.c_[np.cos(ang) * rad * 1.0, np.sin(ang) * rad * 0.62] + rng.normal(0, 0.04, (N, 2))
        private = rng.random(N) < 0.86
        tree = cKDTree(xy); _, nb = tree.query(xy, k=11); nb = nb[:, 1:]
        spark = int(np.argmin(np.hypot(xy[:, 0] + 0.55, xy[:, 1] - 0.05)))
        for attempt in range(200):
            tau = np.clip(rng.normal(0.2, 0.11, N), 0.04, 0.9)
            pub = np.zeros(N, bool); pub[spark] = True
            flip_step = np.full(N, -1); flip_step[spark] = 0
            for step in range(1, 200):
                frac = pub[nb].mean(1)
                new = (~pub) & private & (frac > tau)
                if not new.any(): break
                pub |= new; flip_step[new] = step
            share = pub[private].mean()
            # pre-spark check: without the spark nothing would move (frac=0 everywhere)
            if 0.85 <= share <= 0.97 and flip_step.max() >= 18:
                break
        np.savez(p, xy=xy, private=private, flip_step=flip_step, tau=tau, spark=spark)
        print(f"  s2 kuran: {pub.sum()} of {private.sum()} private dissenters went public; {flip_step.max()} steps")


def build_all():
    os.makedirs(CACHE, exist_ok=True)
    build_s0(); build_s1(); build_s2()


if __name__ == "__main__":
    import sys; sys.path.insert(0, ROOT)
    build_all()
