"""Act II prototype: the network. Influence makes its own weather; then three causes, one picture.

  python -m v2.act2 still <t> ...     -> v2/out/act2_<t>.png
  python -m v2.act2 anim              -> v2/out/act2_preview.mp4
"""
import math, os, subprocess, sys
import numpy as np, cairo
from scipy.cluster.vq import kmeans2
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.core import *
from v2.lib.spine import ladder, tile_rect, HOME_TILE, GRID_COLS, GRID_ROWS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "v2", "out")
DUR = 100.0
N, K_NEAR, N_LONG = 260, 5, 20
STUB, MU = 0.2, 0.15            # influence: weight on one's own starting view; step size
TARGET_R = 0.6                  # the triptych runs stop when neighbour agreement reaches this
STEPS = 240

CARDS = [
    (0.4, 8.0, "ONE NETWORK", ["260 people, each tied to about {deg:.0f} others", "colour = belief · no news is arriving"]),
    (8.4, 29.6, "INFLUENCE", ["Neighbours pull on each other", "patches form with no outside input"]),
    (30.0, 43.6, "A NUDGE", ["Push 12 people", "it spreads to {moved} people, but the total shift is no bigger than the push"]),
    (44.0, 59.6, "THREE CAUSES", ["Three ways to get patches", "influence · picking similar friends · shared local news"]),
    (60.0, 74.6, "ONE PICTURE", ["Neighbours agree about as much in all three", "each run stopped when agreement reached r = {tr}"]),
    (75.0, 90.6, "CAN'T TELL FROM A SNAPSHOT", ["Observational network data can't separate these", "without strong assumptions (Shalizi & Thomas 2011)"]),
    (91.0, 100.0, "NEXT", ["Millions of networks, and the news keeps coming", ""]),
]


def header(ctx, t, F):
    for t0, t1, eyebrow, lines in CARDS:
        a = fade(t, t0, t1, 0.5, 0.5)
        if a <= 0: continue
        text(ctx, eyebrow, 64, 72, 28, MUTED, a, MONO, track=2)
        for i, s in enumerate(lines):
            text(ctx, s.format(**F), 64, 128 + 46 * i, 40 if i == 0 else 30, INK if i == 0 else MUTED, a, SANS if i == 0 else SANS_L)


def r_nb(b, E):
    a = np.r_[b[E[:, 0]], b[E[:, 1]]]; c = np.r_[b[E[:, 1]], b[E[:, 0]]]
    return float(np.corrcoef(a, c)[0, 1])


def neighbours(E):
    nb = [[] for _ in range(N)]
    for i, j in E: nb[i].append(j); nb[j].append(i)
    return [np.array(n) for n in nb]


def knn_edges(P, longs):
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    Es = set(longs)
    for i in range(N):
        for j in np.argsort(D[i])[1:K_NEAR + 1]: Es.add((min(i, j), max(i, j)))
    return np.array(sorted(Es))


def sort_step(P, b, rng):
    """homophily: views fixed; each person drifts toward nearby similar people and away from nearby
    dissimilar ones (spacing kept by short-range repulsion), then ties are re-made with whoever is near."""
    d = P[None] - P[:, None]; dist = np.linalg.norm(d, axis=2) + 1e-6
    near = (dist < 0.16) & (dist > 1e-5)
    sim = 1 - np.abs(b[:, None] - b[None]) - 0.5          # +0.5 alike .. -1.5 opposite
    pull = (d * (near * sim)[..., None]).sum(1)
    rep = -(d / dist[..., None] * (np.exp(-(dist / 0.035) ** 2))[..., None]).sum(1)
    P = P + 0.012 * pull + 0.003 * rep + rng.normal(0, 0.002, P.shape)
    return np.clip(P, 0.0, 1.0)


def simulate():
    rng = np.random.default_rng(4)
    P = rng.uniform(0, 1, (N, 2))
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    Es = set()
    for i in range(N):
        for j in np.argsort(D[i])[1:K_NEAR + 1]: Es.add((min(i, j), max(i, j)))
    for _ in range(N_LONG):
        i, j = rng.choice(N, 2, replace=False); Es.add((min(i, j), max(i, j)))
    E = np.array(sorted(Es)); nb = neighbours(E)
    b0 = rng.uniform(-1, 1, N)

    def influence(b_anchor, b_start, steps):
        b = b_start.copy(); out = [b.copy()]
        for _ in range(steps):
            nm = np.array([b[n].mean() for n in nb])
            b = b + MU * (((1 - STUB) * nm + STUB * b_anchor) - b); out.append(b.copy())
        return out

    # beat 2: influence from random
    inf = influence(b0, b0, STEPS)
    # beat 3: nudge 12 central people (their own anchor moves +1)
    seeds = np.argsort(np.linalg.norm(P - [0.5, 0.5], axis=1))[:12]
    b0n = b0.copy(); b0n[seeds] = np.clip(b0n[seeds] + 1.0, -1, 1)
    nud = influence(b0n, inf[-1], 120)
    dlt = nud[-1] - inf[-1]
    moved = int((np.abs(dlt) > 0.05).sum()); ratio = float(dlt.sum() / (b0n - b0).sum())
    # triptych: each mechanism from the same random start, stopped at TARGET_R
    A = [b0.copy()]; b = b0.copy()
    while r_nb(b, E) < TARGET_R and len(A) < 400:
        nm = np.array([b[n].mean() for n in nb]); b = b + MU * (((1 - STUB) * nm + STUB * b0) - b); A.append(b.copy())
    longs = [tuple(e) for e in E if np.linalg.norm(P[e[0]] - P[e[1]]) > 0.2]
    Bb, BE, BP = b0.copy(), [E.copy()], [P.copy()]
    PP = P.copy(); EE = E.copy(); rr = np.random.default_rng(7)
    while r_nb(Bb, EE) < TARGET_R and len(BE) < 400:
        PP = sort_step(PP, Bb, rr); EE = knn_edges(PP, longs); BE.append(EE.copy()); BP.append(PP.copy())
    _, lab = kmeans2(P, 7, seed=3, minit="++")
    med = np.random.default_rng(9).uniform(-0.9, 0.9, 7)
    C = [b0.copy()]; b = b0.copy(); rc = np.random.default_rng(5)
    while r_nb(b, E) < TARGET_R and len(C) < 400:
        b = np.clip(b + 0.012 * (med[lab] - b) + rc.normal(0, 0.01, N), -1, 1); C.append(b.copy())
    # the mind from Act I: a node near the middle whose starting view leans the same way (blue-ish)
    cand = np.where((b0 > -0.5) & (b0 < -0.2))[0]
    you = int(cand[np.argmin(np.linalg.norm(P[cand] - [0.5, 0.5], axis=1))])
    # 39 more communities like this one (same wiring rules, own random starts), for the hand-off to Act III
    rows = np.r_[E[:, 0], E[:, 1]]; cols = np.r_[E[:, 1], E[:, 0]]
    import scipy.sparse as sp
    M = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), (N, N)); M = sp.diags(1 / np.asarray(M.sum(1)).ravel()) @ M
    rt = np.random.default_rng(11); T0 = rt.uniform(-1, 1, (N, 40)); T = T0.copy()
    for _ in range(len(A) - 1): T = T + MU * (((1 - STUB) * (M @ T) + STUB * T0) - T)
    T[:, HOME_TILE] = A[-1]
    flips = rt.integers(0, 4, 40)
    return dict(P=P, E=E, b0=b0, inf=inf, nud=nud, seeds=seeds, moved=moved, ratio=ratio,
                A=A, BE=BE, BP=BP, C=C, lab=lab, med=med, you=you, tiles=T, flips=flips)


NET = (560, 250, 800, 680)


def you_xy(S):
    x0, y0, w, h = NET; p = S["P"][S["you"]]
    return x0 + p[0] * w, y0 + p[1] * h


def facts(S):
    return dict(deg=2 * len(S["E"]) / N, moved=S["moved"], ratio=S["ratio"], tr=TARGET_R)


def colour(b): return diverge(np.clip(b / 0.5, -1, 1))


def net(ctx, P, E, b, x0, y0, w, h, a, r_dot=5.0, ring_idx=None, ring_a=0.0, zoom=1.0, pivot=None, edge_a=1.0):
    X = x0 + P[:, 0] * w; Y = y0 + P[:, 1] * h
    if zoom != 1.0:                                   # camera: spread positions about the pivot, dots keep their size
        X = pivot[0] + (X - pivot[0]) * zoom; Y = pivot[1] + (Y - pivot[1]) * zoom
    ctx.set_source_rgba(*hexc(MUTED, 0.22 * a * edge_a)); ctx.set_line_width(1.0)
    for i, j in E:
        ctx.move_to(X[i], Y[i]); ctx.line_to(X[j], Y[j])
    ctx.stroke()
    col = colour(b)
    for i in range(len(b)):
        ctx.set_source_rgba(col[i][0], col[i][1], col[i][2], a)
        ctx.arc(X[i], Y[i], r_dot, 0, 2 * math.pi); ctx.fill()
    if ring_idx is not None and ring_a > 0:
        for i in ring_idx: ring(ctx, X[i], Y[i], r_dot + 5, GOLD, ring_a, 2.0)


def at(seq, f):
    """seq of states, f in [0,1] -> interpolated state."""
    x = clamp(f) * (len(seq) - 1); i = int(x); k = x - i
    j = min(i + 1, len(seq) - 1)
    return seq[i] * (1 - k) + seq[j] * k


def readout(ctx, x, y, label, val, a, anchor="l"):
    text(ctx, f"{label} r = {val:.2f}", x, y, 30, INK, a, MONO, anchor=anchor)


def draw(ctx, t, S, F):
    header(ctx, t, F)
    P, E = S["P"], S["E"]
    # beats 1-3: one big network
    a = fade(t, -1.0, 44.4, 0.8, 0.8)
    if a > 0:
        x0, y0, w, h = NET
        if t < 30: b = at(S["inf"], smooth(ramp(t, 9.0, 27.0)))
        else: b = at(S["nud"], smooth(ramp(t, 32.0, 41.0)))
        z = math.exp(math.log(30.0) * (1 - smooth(ramp(t, 0.6, 6.0))))        # pull out from Act I's single mind
        yx, yy = you_xy(S)
        net(ctx, P, E, b, x0, y0, w, h, a, 5.5, S["seeds"], fade(t, 30.5, 44.4, 0.6, 0.6),
            zoom=z, pivot=(yx, yy), edge_a=smooth(ramp(t, 1.0, 4.0)))
        ring(ctx, yx, yy, 11, INK, a * 0.9, 2.0)                                  # the mind from Act I, kept marked
        text(ctx, "the mind from before", yx + 18, yy - 16, 26, INK, fade(t, 1.5, 12.0, 0.6, 0.8), SANS_L)
        ar = a * smooth(ramp(t, 5.0, 6.5))
        readout(ctx, 1400, 520, "neighbours agree:", r_nb(b, E), ar)
        text(ctx, "0 = no more than strangers", 1400, 560, 28, MUTED, ar, SANS_L)
        text(ctx, "1 = neighbours identical", 1400, 596, 28, MUTED, ar, SANS_L)
        if t >= 32:
            d = b - S["inf"][-1]
            text(ctx, f"moved: {int((np.abs(d) > 0.05).sum())} people", 1400, 680, 30, INK, a * fade(t, 32, 44.4, 0.5, 0.6), MONO)
    # beat 4: triptych
    a2 = fade(t, 44.0, 91.0, 0.8, 0.8)
    if a2 > 0:
        f = smooth(ramp(t, 47.0, 58.0))
        panels = [("influence", "ties fixed, views move"), ("picking similar friends", "views fixed, people re-sort"),
                  ("shared local news", "ties fixed, 7 local outlets")]
        w, h, y0 = 520, 450, 370
        for k, (nm, sub) in enumerate(panels):
            x0 = 90 + k * 600
            if k == 0: b, PP, EE = at(S["A"], f), P, E
            elif k == 1:
                i = int(round(f * (len(S["BE"]) - 1))); b, PP, EE = S["b0"], S["BP"][i], S["BE"][i]
            else: b, PP, EE = at(S["C"], f), P, E
            net(ctx, PP, EE, b, x0, y0, w, h, a2, 4.0)
            text(ctx, nm, x0, 330, 34, INK, a2, SANS)
            text(ctx, sub, x0, 870, 28, MUTED, a2, SANS_L)
            readout(ctx, x0, 916, "neighbours agree:", r_nb(b, EE), a2 * smooth(ramp(t, 59.0, 60.5)) if t < 60 else a2)
    # hand-off: this network shrinks into one tile of 40 communities (Act III starts on the same grid)
    if t >= 90.6:
        f = smooth(ramp(t, 91.0, 95.0))
        tx, ty, tw, th = tile_rect(HOME_TILE); x0, y0, w, h = NET
        rx, ry, rw, rh = lerp(x0, tx, f), lerp(y0, ty, f), lerp(w, tw, f), lerp(h, th, f)
        net(ctx, P, E, S["tiles"][:, HOME_TILE], rx, ry, rw, rh, smooth(ramp(t, 90.6, 91.4)), lerp(5.5, 1.8, f))
        ao = smooth(ramp(t, 94.5, 97.5))
        if ao > 0:
            for c in range(GRID_COLS * GRID_ROWS):
                if c == HOME_TILE: continue
                Pc = P.copy(); fl = S["flips"][c]
                if fl & 1: Pc[:, 0] = 1 - Pc[:, 0]
                if fl & 2: Pc[:, 1] = 1 - Pc[:, 1]
                tx, ty, tw, th = tile_rect(c)
                net(ctx, Pc, E, S["tiles"][:, c], tx, ty, tw, th, ao, 1.8)
    ladder(ctx, 1 + smooth(ramp(t, 96.0, 99.5)))
    tag(ctx, "MODEL", "NETWORK", "simulated people and ties, not fitted to data", 1.0)


def surface(scale):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W * scale), int(H * scale))
    ctx = cairo.Context(surf); setup_ctx(ctx, scale); paint_bg(ctx)
    return surf, ctx


def still(t, scale=1.0, S=None):
    S = S or simulate(); F = facts(S)
    surf, ctx = surface(scale); draw(ctx, float(t), S, F)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"act2_{float(t):05.1f}.png"); surf.write_to_png(p); return p


def anim(scale=0.5, fps=30):
    S = simulate(); F = facts(S)
    w, h = int(W * scale), int(H * scale)
    p = os.path.join(OUT, "act2_preview.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    for i in range(int(DUR * fps)):
        surf, ctx = surface(scale); draw(ctx, i / fps, S, F)
        surf.flush(); ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); ff.wait(); return p


if __name__ == "__main__":
    if sys.argv[1] == "facts":
        S = simulate(); print(facts(S), "steps A/B/C:", len(S["A"]), len(S["BE"]), len(S["C"]),
                              "final r:", round(r_nb(S["A"][-1], S["E"]), 2), round(r_nb(S["b0"], S["BE"][-1]), 2), round(r_nb(S["C"][-1], S["E"]), 2))
    elif sys.argv[1] == "still":
        S = simulate()
        for t in sys.argv[2:]: print(still(t, S=S))
    else: print(anim())
