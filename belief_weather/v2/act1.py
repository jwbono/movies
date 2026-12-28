"""Act I prototype: one head, one input.

  A belief = a best guess + how sure (a curve). The same news reaches three kinds of mind; the 'backfire'
  mind is shown and then checked against experiments; then a long stream of mixed news.

  python -m v2.act1 still <t> ...     -> v2/out/act1_<t>.png
  python -m v2.act1 anim              -> v2/out/act1_preview.mp4
"""
import math, os, subprocess, sys
import numpy as np, cairo
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lib.core import *
from v2.lib.spine import ladder, person_col

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "v2", "out")
DUR = 84.0
NEWS_X, NEWS_SD = 0.55, 0.35            # the single piece of news (beats 1-3)
TRUE, SIG, Q, DISC = 0.2, 1.0, 0.004, 0.25   # the long stream (beat 4)

# --- the three minds: prior mean, prior sd, identity side (0 = none), weight on news against its side
MINDS = [("Open", -0.35, 0.55, 0, 1.0, "unsure, so it moves"),
         ("Settled", -0.35, 0.16, 0, 1.0, "sure, so it barely moves"),
         ("Motivated", -0.35, 0.55, -1, DISC, "discounts news that cuts against its side")]

CARDS = [
    (0.4, 8.0, "ONE HEAD", ["A belief is a best guess and how sure you are", "the curve: where the guess sits, how wide it spreads"]),
    (8.4, 23.6, "SAME NEWS, THREE MINDS", ["One piece of news arrives", "how far each guess moves depends on the mind, not the news"]),
    (24.0, 31.5, "THE BACKFIRE MIND", ["A fourth kind: news pushes it the other way", "a popular idea; does it hold up?"]),
    (31.9, 40.0, "CHECKED IN EXPERIMENTS", ["Rarely. People move toward the evidence", "Wood & Porter 2019: 52 issues, 10,100+ people, no backfire"]),
    (40.4, 62.0, "A STREAM OF MIXED NEWS", ["80 pieces of news, true value marked", "open minds meet in the middle; motivated minds stay apart"]),
    (62.4, 76.0, "HOW MUCH OF THIS IS REAL?", ["The stream is a model", "in experiments, both sides tend to move the same way (Guess & Coppock 2020)"]),
    (76.4, 84.0, "NEXT", ["One head can't make weather", "add other heads"]),
]


def header(ctx, t):
    for t0, t1, eyebrow, lines in CARDS:
        a = fade(t, t0, t1, 0.5, 0.5)
        if a <= 0: continue
        text(ctx, eyebrow, 64, 72, 28, MUTED, a, MONO, track=2)
        for i, s in enumerate(lines):
            text(ctx, s, 64, 128 + 46 * i, 40 if i == 0 else 30, INK if i == 0 else MUTED, a, SANS if i == 0 else SANS_L)


def update(m, s, x, sd, ident, disc):
    w = 1.0 if ident == 0 or np.sign(x - m) == ident else disc
    prec = 1 / s ** 2 + w / sd ** 2
    return (m / s ** 2 + w * x / sd ** 2) / prec, math.sqrt(1 / prec)


def stream():
    rng = np.random.default_rng(11)
    x = rng.normal(TRUE, SIG, 80)
    out = {}
    for nm, m, s, ident in (("open, leans left", -0.8, 0.6, 0), ("open, leans right", 0.8, 0.6, 0),
                            ("motivated, left", -0.8, 0.6, -1), ("motivated, right", 0.8, 0.6, 1)):
        ms = [m]
        for xi in x:
            s = math.sqrt(s * s + Q)
            m, s = update(m, s, xi, SIG, ident, DISC)
            ms.append(m)
        out[nm] = np.array(ms)
    return x, out


def gauss(xs, m, s):
    return np.exp(-0.5 * ((xs - m) / s) ** 2)


def curve(ctx, x0, y0, w, h, m, s, color, alpha, width=3.0, fill=0.0, dash=None):
    """belief curve on the axis [-1.5, 1.5]; peak height scales with sureness (area ~ constant)."""
    xs = np.linspace(-1.5, 1.5, 241)
    ys = gauss(xs, m, s) * min(1.0, 0.16 / s * 1.0) ** 0.5
    ctx.save()
    if dash: ctx.set_dash(dash)
    ctx.set_source_rgba(*hexc(color, alpha)); ctx.set_line_width(width)
    for i, (a, b) in enumerate(zip(xs, ys)):
        px, py = x0 + (a + 1.5) / 3 * w, y0 - b * h
        (ctx.line_to if i else ctx.move_to)(px, py)
    if fill > 0:
        ctx.stroke_preserve(); ctx.line_to(x0 + w, y0); ctx.line_to(x0, y0); ctx.close_path()
        ctx.set_source_rgba(*hexc(color, alpha * fill)); ctx.fill()
    else:
        ctx.stroke()
    ctx.restore()


def axis(ctx, x0, y0, w, a, labels=True):
    line(ctx, x0, y0, x0 + w, y0, MUTED, 0.7 * a, 1.2)
    if labels:
        text(ctx, "no", x0, y0 + 36, 28, MUTED, a, SANS_L)
        text(ctx, "yes", x0 + w, y0 + 36, 28, MUTED, a, SANS_L, anchor="r")


def PX(x0, w, v): return x0 + (v + 1.5) / 3 * w


def beat_one(ctx, t):
    """0-8 s: a single mind, its curve breathing from unsure to sure and back."""
    a = fade(t, 0.3, 8.4, 0.8, 0.6)
    if a <= 0: return
    x0, y0, w, h = 460, 800, 1000, 420
    s = 0.55 - 0.35 * smooth(ramp(t, 2.0, 4.5)) + 0.35 * smooth(ramp(t, 5.0, 7.0))
    xm = PX(x0, w, -0.35)
    ca = a * smooth(ramp(t, 1.6, 2.8))                      # the person first, then what's inside: the curve
    axis(ctx, x0, y0, w, ca)
    dot(ctx, xm, y0, 9, person_col(-0.35), a)
    text(ctx, "one person · colour = where their guess sits", xm, y0 + 44, 26, MUTED, a * fade(t, 0.5, 8.4, 0.6, 0.6), SANS_L, anchor="c")
    a = ca
    curve(ctx, x0, y0, w, h, -0.35, s, INK, a, 3.5, fill=0.12)
    line(ctx, xm, y0, xm, y0 - h * 1.02, INK, 0.5 * a, 1.2, dash=[5, 6])
    text(ctx, "best guess", xm, y0 - h - 20, 28, INK, a, SANS_L, anchor="c")
    text(ctx, "narrow = sure · wide = unsure", x0 + w, y0 - h * 0.6, 28, MUTED, a, SANS_L, anchor="r")


def beat_minds(ctx, t):
    """8-40 s: same news, three minds (+ the backfire ghost and the experimental check)."""
    a = fade(t, 8.4, 40.4, 0.6, 0.8)
    if a <= 0: return
    news_in = smooth(ramp(t, 11.0, 13.0))        # news curve slides in
    move = smooth(ramp(t, 14.0, 18.0))           # minds update
    bf = fade(t, 24.0, 40.4, 0.8, 0.8)           # backfire panel
    xs0 = [80, 680, 1280]
    w, h, y0 = 560, 250, 770
    n_panels = 3
    for i, (nm, m0, s0, ident, disc, note) in enumerate(MINDS):
        x0 = xs0[i]
        m1, s1 = update(m0, s0, NEWS_X, NEWS_SD, ident, disc)
        m, s = lerp(m0, m1, move), lerp(s0, s1, move)
        dim = 1 - bf                              # clear the stage for the backfire beat
        axis(ctx, x0, y0, w, a * dim, labels=(i == 0))
        text(ctx, nm, x0, 330, 34, INK, a * dim, SANS)
        text(ctx, note, x0, 372, 28, MUTED, a * dim * smooth(ramp(t, 18.0, 19.5)), SANS_L)
        curve(ctx, x0, y0, w, h, m0, s0, MUTED, a * dim * 0.6 * move, 2.0, dash=[6, 6])   # where it started
        curve(ctx, x0, y0, w, h, NEWS_X, NEWS_SD, GOLD, a * dim * news_in * (1 - 0.6 * move), 2.0)
        curve(ctx, x0, y0, w, h, m, s, INK, a * dim, 3.5, fill=0.12)
        dot(ctx, PX(x0, w, m), y0, 8, person_col(m), a * dim)
        if move > 0.98:
            text(ctx, f"moved {m1 - m0:+.2f}", x0, 420, 30, INK, a * dim * smooth(ramp(t, 18.0, 19.0)), MONO)
    if news_in > 0:
        text(ctx, "the news", PX(xs0[0], w, NEWS_X) + 60, 560, 28, GOLD, a * news_in * (1 - bf) * (1 - move), SANS_L)
    if bf > 0:
        # backfire ghost across the full width, then the verdict from experiments
        x0, w2, y0b = 460, 1000, 860
        m0, s0 = -0.35, 0.4
        go = smooth(ramp(t, 25.5, 28.5))
        m = lerp(m0, -0.85, go)
        axis(ctx, x0, y0b, w2, bf)
        curve(ctx, x0, y0b, w2, 300, NEWS_X, NEWS_SD, GOLD, bf * 0.8, 2.0)
        curve(ctx, x0, y0b, w2, 300, m0, s0, MUTED, bf * 0.6 * go, 2.0, dash=[6, 6])
        verdict = smooth(ramp(t, 32.0, 33.0))
        curve(ctx, x0, y0b, w2, 300, m, s0, CORAL, bf * (1 - 0.7 * verdict), 3.5, dash=[10, 7] if verdict > 0 else None)
        if go > 0.5:
            xa, xb = PX(x0, w2, m0), PX(x0, w2, m)
            line(ctx, xa, y0b - 330, xb, y0b - 330, CORAL, bf * (1 - 0.7 * verdict), 2.5)
            text(ctx, "away from the news", (xa + xb) / 2, y0b - 350, 28, CORAL, bf * (1 - 0.7 * verdict), SANS_L, anchor="c")
        if verdict > 0:
            ctx.save(); ctx.translate(x0 + w2 / 2, y0b - 440); ctx.rotate(-0.04)
            text(ctx, "RARE IN EXPERIMENTS", 0, 0, 40, INK, bf * verdict, MONO, anchor="c", track=2)
            ctx.restore()


def beat_stream(ctx, t, x, traj):
    """40-76 s: a long stream of mixed news; four minds' best guesses over time."""
    a = fade(t, 40.4, 76.4, 0.8, 0.8)
    if a <= 0: return
    n = len(x)
    k = clamp((t - 42.0) / 18.0) * n                # pieces of news delivered so far
    x0, x1, yc, sy = 200, 1500, 600, 190
    def XX(i): return x0 + (x1 - x0) * i / n
    def YY(v): return yc - v * sy
    # true value + axis
    line(ctx, x0, YY(TRUE), x1, YY(TRUE), INK, 0.45 * a, 1.5, dash=[8, 6])
    text(ctx, "true value", x0 - 16, YY(TRUE) + 9, 28, INK, a, SANS_L, anchor="r")
    text(ctx, "yes ↑", x0 - 16, YY(1.2) + 9, 28, MUTED, a, SANS_L, anchor="r")
    text(ctx, "no ↓", x0 - 16, YY(-1.2) + 9, 28, MUTED, a, SANS_L, anchor="r")
    line(ctx, x0, YY(-1.5), x1, YY(-1.5), MUTED, 0.5 * a, 1)
    text(ctx, "pieces of news →", x1, YY(-1.5) + 40, 28, MUTED, a, SANS_L, anchor="r")
    # each piece of news: a gold tick at its value (clipped), newest brightest
    for i in range(int(k)):
        v = float(np.clip(x[i], -1.45, 1.45))
        line(ctx, XX(i + 1), YY(v) - 6, XX(i + 1), YY(v) + 6, GOLD, a * (0.25 + 0.6 * math.exp(-(k - i) / 3)), 2)
    cols = {"open, leans left": BLUE, "open, leans right": CORAL, "motivated, left": BLUE, "motivated, right": CORAL}
    for nm, ms in traj.items():
        mot = nm.startswith("motivated")
        ctx.save(); ctx.set_source_rgba(*hexc(cols[nm], a)); ctx.set_line_width(3.2 if mot else 2.2)
        if not mot: ctx.set_dash([2, 6]); ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        upto = int(k)
        for i in range(upto + 1):
            (ctx.line_to if i else ctx.move_to)(XX(i), YY(ms[i]))
        ctx.stroke(); ctx.restore()
        dot(ctx, XX(upto), YY(ms[upto]), 6 if mot else 5, person_col(ms[upto]), a)
    # end labels, de-overlapped, once the stream is done
    la = a * smooth(ramp(t, 60.0, 61.5))
    if la > 0:
        labs = sorted([[YY(ms[-1]), nm] for nm, ms in traj.items()])
        for i in range(1, len(labs)):
            labs[i][0] = max(labs[i][0], labs[i - 1][0] + 34)
        for yy, nm in labs:
            text(ctx, nm, x1 + 16, yy + 9, 28, cols[nm], la, SANS_L)
        gap0 = traj["motivated, right"][0] - traj["motivated, left"][0]
        gap1 = traj["motivated, right"][-1] - traj["motivated, left"][-1]
        o1 = abs(traj["open, leans right"][-1] - traj["open, leans left"][-1])
        text(ctx, f"gap between motivated minds: {gap0:.2f} → {gap1:.2f}  ·  between open minds: {gap0:.2f} → {o1:.2f}",
             x0, 300, 30, INK, la, SANS_L)


def surface(scale):
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, int(W * scale), int(H * scale))
    ctx = cairo.Context(surf); setup_ctx(ctx, scale); paint_bg(ctx)
    return surf, ctx


_HAND = None
def handoff():
    """where Act II's camera starts: its 'mind from before' node, its screen position and colour."""
    global _HAND
    if _HAND is None:
        from v2 import act2
        S = act2.simulate(); yx, yy = act2.you_xy(S)
        _HAND = (yx, yy, tuple(float(c) for c in act2.colour(np.array([S["b0"][S["you"]]]))[0]))
    return _HAND


def beat_handoff(ctx, t):
    """76-84 s: the curve folds back into one dot, which becomes a node in Act II."""
    if t < 76.4: return
    yx, yy, col = handoff()
    a = smooth(ramp(t, 76.4, 77.4))
    k = smooth(ramp(t, 78.2, 81.0))                       # 0 = full curve, 1 = folded into the dot
    w, h = lerp(420, 12, k), lerp(200, 0, k)
    if k < 0.999:
        axis(ctx, yx - w / 2, yy, w, a * (1 - k), labels=False)
        curve(ctx, yx - w / 2 + w * (0.35 / 3), yy, w, h, -0.35, 0.3, INK, a * (1 - k), 3.0, fill=0.12)
    dot(ctx, yx, yy, 5.5, col, a)
    ring(ctx, yx, yy, 11, INK, 0.9 * smooth(ramp(t, 81.0, 82.5)), 2.0)


def draw(ctx, t, x, traj):
    header(ctx, t)
    beat_one(ctx, t)
    beat_minds(ctx, t)
    beat_stream(ctx, t, x, traj)
    beat_handoff(ctx, t)
    ladder(ctx, smooth(ramp(t, 80.0, 83.5)))
    exp = 32.0 <= t < 40.4 or 62.4 <= t < 76.4
    tag(ctx, "MODEL", "ONE MIND" if t < 40 else "MIXED NEWS",
        ("checked against survey experiments" if exp else "a Bayesian sketch, not fitted to data"), 1.0)


def still(t, scale=1.0):
    x, traj = stream()
    surf, ctx = surface(scale); draw(ctx, float(t), x, traj)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"act1_{float(t):05.1f}.png"); surf.write_to_png(p); return p


def anim(scale=0.5, fps=30):
    x, traj = stream()
    w, h = int(W * scale), int(H * scale)
    p = os.path.join(OUT, "act1_preview.mp4")
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}",
                           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", p], stdin=subprocess.PIPE)
    for i in range(int(DUR * fps)):
        surf, ctx = surface(scale); draw(ctx, i / fps, x, traj)
        surf.flush(); ff.stdin.write(bytes(surf.get_data()))
    ff.stdin.close(); ff.wait(); return p


if __name__ == "__main__":
    if sys.argv[1] == "still":
        for t in sys.argv[2:]: print(still(t))
    else: print(anim())
