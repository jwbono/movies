"""Shared drawing toolkit. All drawing is in 1920x1080 logical units; `scale` maps to device pixels.

Two layers per frame:
  1. Canvas: a float32 light buffer in numpy. Points are bilinear-splatted (additive), blurred into a
     glow, tone-mapped over the background. This is the 'one dark latent space'.
  2. cairo on top: type, HUD clock, evidence tag, charts, two-layer (private/public) points for small N.
"""
import math, os
import cairo
import numpy as np
from scipy import ndimage

W, H = 1920, 1080
BG = "#0A0C10"; BLUE = "#4C8DFF"; CORAL = "#FF6B5A"; NEUTRAL = "#9AA1AD"; GOLD = "#F2D16B"
INK = "#E8EAF0"; MUTED = "#7E8796"; DIM = "#3A414D"; RED = "#FF3B30"
SANS, SANS_L, MONO = "Inter", "Inter Light", "JetBrains Mono"
UNITS = ["HOURS", "WEEKS", "YEARS", "DECADES", "GENERATIONS", "MILLENNIA", "NOW"]


def hexc(h, a=1.0):
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)


def rgb(h):
    return np.array(hexc(h)[:3], np.float32)


# ------------------------------------------------------------------ easing
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x


def ramp(t, t0, t1):
    if t1 <= t0: return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0))


def smooth(x):
    x = clamp(x); return x * x * (3 - 2 * x)


def ease(t, t0, t1):
    x = ramp(t, t0, t1); return x * x * x * (x * (x * 6 - 15) + 10)


def lerp(a, b, x):
    return a + (b - a) * x


def fade(t, t0, t1, fin=0.6, fout=0.6):
    return smooth(ramp(t, t0, t0 + fin)) * (1 - smooth(ramp(t, t1 - fout, t1)))


# ------------------------------------------------------------------ color
_B, _N, _C = rgb(BLUE), rgb("#8E95A1"), rgb(CORAL)


def diverge(v):
    """v in [-1, 1] -> blue .. neutral grey .. coral (N,3). Position only, never party."""
    v = np.clip(np.asarray(v, np.float32), -1, 1)[..., None]
    a = np.where(v < 0, _B, _C)
    x = np.abs(v) ** 0.8
    return _N * (1 - x) + a * x


def diverge1(v):
    return tuple(float(c) for c in diverge(np.array([v]))[0])


# ------------------------------------------------------------------ cairo setup + text
def setup_ctx(ctx, scale):
    ctx.scale(scale, scale)
    fo = cairo.FontOptions(); fo.set_antialias(cairo.ANTIALIAS_GRAY); fo.set_hint_style(cairo.HINT_STYLE_NONE)
    fo.set_hint_metrics(cairo.HINT_METRICS_OFF); ctx.set_font_options(fo)


def font(ctx, size, face=SANS, bold=False):
    ctx.select_font_face(face, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)


def text(ctx, s, x, y, size=30, color=INK, alpha=1.0, face=SANS, anchor="l", bold=False, track=0.0):
    if alpha <= 0.003 or not s: return 0
    font(ctx, size, face, bold)
    if track:
        widths = [ctx.text_extents(ch)[4] + track for ch in s]
        tw = sum(widths) - track
    else:
        tw = ctx.text_extents(s)[4]
    if anchor == "c": x -= tw / 2
    elif anchor == "r": x -= tw
    col = color if isinstance(color, tuple) else hexc(color)
    ctx.set_source_rgba(col[0], col[1], col[2], alpha)
    if track:
        cx = x
        for ch, w in zip(s, widths):
            ctx.move_to(cx, y); ctx.show_text(ch); cx += w
    else:
        ctx.move_to(x, y); ctx.show_text(s)
    return tw


def text_w(ctx, s, size, face=SANS):
    font(ctx, size, face); return ctx.text_extents(s)[4]


def wrap(ctx, s, size, maxw, face=SANS_L):
    font(ctx, size, face)
    words, lines, cur = s.split(), [], ""
    for w in words:
        t = (cur + " " + w).strip()
        if ctx.text_extents(t)[4] > maxw and cur:
            lines.append(cur); cur = w
        else:
            cur = t
    if cur: lines.append(cur)
    return lines


def balanced_wrap(ctx, s, size, maxw, face=SANS_L):
    lines = wrap(ctx, s, size, maxw, face)
    n = len(lines)
    if n <= 1: return lines
    lo, hi, best = maxw * 0.45, maxw, lines
    for _ in range(16):
        mid = (lo + hi) / 2
        l2 = wrap(ctx, s, size, mid, face)
        if len(l2) <= n: best, hi = l2, mid
        else: lo = mid
    return best


def rounded(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0); ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi); ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()


def line(ctx, x0, y0, x1, y1, color=MUTED, alpha=1.0, width=1.5, dash=None):
    if alpha <= 0.003: return
    ctx.set_source_rgba(*hexc(color, alpha) if isinstance(color, str) else (*color[:3], alpha))
    ctx.set_line_width(width)
    if dash: ctx.set_dash(dash)
    ctx.move_to(x0, y0); ctx.line_to(x1, y1); ctx.stroke()
    if dash: ctx.set_dash([])


def dot(ctx, x, y, r, color, alpha=1.0):
    if alpha <= 0.003: return
    c = color if isinstance(color, tuple) else hexc(color)
    ctx.set_source_rgba(c[0], c[1], c[2], alpha); ctx.arc(x, y, r, 0, 2 * math.pi); ctx.fill()


def ring(ctx, x, y, r, color, alpha=1.0, width=1.5):
    if alpha <= 0.003: return
    c = color if isinstance(color, tuple) else hexc(color)
    ctx.set_source_rgba(c[0], c[1], c[2], alpha); ctx.set_line_width(width)
    ctx.arc(x, y, r, 0, 2 * math.pi); ctx.stroke()


def glow(ctx, x, y, r, color, alpha=1.0):
    if alpha <= 0.003: return
    c = color if isinstance(color, tuple) else hexc(color)
    g = cairo.RadialGradient(x, y, 0, x, y, r)
    g.add_color_stop_rgba(0, c[0], c[1], c[2], 0.5 * alpha)
    g.add_color_stop_rgba(0.3, c[0], c[1], c[2], 0.15 * alpha)
    g.add_color_stop_rgba(1, c[0], c[1], c[2], 0)
    ctx.set_source(g); ctx.arc(x, y, r, 0, 2 * math.pi); ctx.fill()


def two_layer(ctx, x, y, r, private, public, alpha=1.0, t=0.0, seed=0):
    """Inner core = private belief, outer ring = public expression. When they differ, the ring shimmers."""
    if alpha <= 0.003: return
    pc = private if isinstance(private, tuple) else hexc(private)
    qc = public if isinstance(public, tuple) else hexc(public)
    diff = sum(abs(a - b) for a, b in zip(pc[:3], qc[:3])) / 3
    sh = 1.0 - 0.55 * min(1, diff * 2.5) * (0.5 + 0.5 * math.sin(t * 7.0 + seed * 2.39))
    ctx.set_source_rgba(qc[0], qc[1], qc[2], alpha * sh); ctx.set_line_width(max(1.2, r * 0.42))
    ctx.arc(x, y, r * 1.55, 0, 2 * math.pi); ctx.stroke()
    ctx.set_source_rgba(pc[0], pc[1], pc[2], alpha); ctx.arc(x, y, r * 0.8, 0, 2 * math.pi); ctx.fill()


# ------------------------------------------------------------------ the light canvas
class Canvas:
    """Additive light buffer at device resolution. Points splat bilinearly; glow = blurred copy."""

    def __init__(self, scale, bg=BG):
        self.s = scale
        self.w, self.h = int(W * scale), int(H * scale)
        self.buf = np.zeros((self.h * self.w, 3), np.float32)
        self.bg = rgb(bg)

    def points(self, x, y, col, wgt=1.0, size=1.0):
        """x, y logical coords (arrays); col (N,3) or (3,); wgt brightness (N,) or scalar; size in logical px.
        Sizes > 1.6 get rendered as small 3x3 stamps for a softer, larger dot."""
        s = self.s
        px = np.asarray(x, np.float32) * s; py = np.asarray(y, np.float32) * s
        col = np.broadcast_to(np.asarray(col, np.float32), (len(px), 3))
        wgt = np.broadcast_to(np.asarray(wgt, np.float32), (len(px),)) * (s ** 2)
        if size * s > 1.6:
            r = size * s * 0.45
            offs = [(0, 0, 1.0)] + [(dx * r, dy * r, 0.45) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))] + \
                   [(dx * r * 0.8, dy * r * 0.8, 0.25) for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1))]
            tot = sum(o[2] for o in offs)
            k = min(4.0, size * s * 0.9) / tot
            self._splat(np.concatenate([px + dx for dx, _, _ in offs]), np.concatenate([py + dy for _, dy, _ in offs]),
                        np.tile(col, (len(offs), 1)), np.concatenate([wgt * f * k for _, _, f in offs]))
        else:
            self._splat(px, py, col, wgt)

    def _splat(self, px, py, col, wgt):
        x0 = np.floor(px).astype(np.int32); y0 = np.floor(py).astype(np.int32)
        fx = px - x0; fy = py - y0
        ok = (x0 >= 0) & (y0 >= 0) & (x0 < self.w - 1) & (y0 < self.h - 1) & (wgt > 0)
        if not ok.any(): return
        x0, y0, fx, fy, col, wgt = x0[ok], y0[ok], fx[ok], fy[ok], col[ok], wgt[ok]
        n = self.w * self.h
        base = y0 * self.w + x0
        idx = np.concatenate([base, base + 1, base + self.w, base + self.w + 1])
        ww = np.concatenate([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]) * np.tile(wgt, 4)
        cc = np.tile(col, (4, 1))
        for c in range(3):
            self.buf[:, c] += np.bincount(idx, weights=ww * cc[:, c], minlength=n)

    def compose(self, exposure=1.0, glow_amt=0.9, glow_sigma=6.0):
        img = self.buf.reshape(self.h, self.w, 3)
        if glow_amt > 0:
            k = 4
            hh, ww = self.h // k * k, self.w // k * k
            small = img[:hh, :ww].reshape(hh // k, k, ww // k, k, 3).mean((1, 3))
            sg = max(0.8, glow_sigma * self.s / k)
            small = ndimage.gaussian_filter(small, (sg, sg, 0))
            big = np.repeat(np.repeat(small, k, 0), k, 1)
            big = ndimage.uniform_filter(big, (k, k, 1))
            g = np.zeros_like(img); g[:hh, :ww] = big
            img = img + g * glow_amt * k * k * 0.25
        light = 1.0 - np.exp(-img * exposure)
        out = self.bg + (1 - self.bg) * light
        return out

    def blit(self, ctx, exposure=1.0, glow_amt=0.9, glow_sigma=6.0, alpha=1.0):
        out = self.compose(exposure, glow_amt, glow_sigma)
        surf, _buf = array_surface(out)
        ctx.save(); ctx.identity_matrix()
        ctx.set_source_surface(surf, 0, 0); ctx.paint_with_alpha(alpha)
        ctx.restore()


def array_surface(rgbf):
    h, w, _ = rgbf.shape
    a = (np.clip(rgbf, 0, 1) * 255 + 0.5).astype(np.uint8)
    stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, w)
    buf = np.full((h, stride // 4, 4), 255, np.uint8)
    buf[:, :w, 0] = a[..., 2]; buf[:, :w, 1] = a[..., 1]; buf[:, :w, 2] = a[..., 0]
    s = cairo.ImageSurface.create_for_data(memoryview(buf), cairo.FORMAT_ARGB32, w, h, stride)
    return s, buf


def paint_bg(ctx, color=BG, alpha=1.0):
    ctx.set_source_rgba(*hexc(color, alpha)); ctx.paint()


# ------------------------------------------------------------------ HUD: timescale clock + evidence tag
def clock(ctx, t, unit, counter=None, alpha=1.0, prev_unit=None, switch=(0.0, 1.4)):
    """Top-right: the ladder of timescales with the current one lit, plus a ticking counter."""
    if alpha <= 0.003: return
    x1, y = W - 64, 74
    font(ctx, 28, MONO)
    # current unit with a scramble-in when it changes
    k = ramp(t, *switch) if prev_unit else 1.0
    lab = unit
    if prev_unit and k < 1:
        n = len(unit); m = int(n * k)
        rng = np.random.default_rng(int(t * 30))
        lab = unit[:m] + "".join(rng.choice(list("ABCDEFGHIKLMNORSTUVWXY#/")) for _ in range(n - m))
    text(ctx, "TIMESCALE", x1, y - 2, 28, MUTED, alpha * 0.9, MONO, anchor="r", track=3)
    text(ctx, lab, x1, y + 40, 40, INK, alpha, MONO, anchor="r", track=4)
    if counter:
        text(ctx, counter, x1, y + 82, 28, MUTED, alpha, MONO, anchor="r")
    # ladder ticks
    if unit in UNITS:
        i = UNITS.index(unit)
        for j in range(len(UNITS)):
            xx = x1 - (len(UNITS) - 1 - j) * 22
            a = 0.9 if j == i else 0.25
            ctx.set_source_rgba(*hexc(INK if j == i else MUTED, a * alpha))
            hgt = 16 if j == i else 9
            ctx.rectangle(xx - 7, y + 104 - hgt, 14, hgt); ctx.fill()


TAG_COL = {"DATA": "#9FD4A3", "MODEL": "#B9A6FF"}


def tag(ctx, kind, evidence=None, note=None, alpha=1.0):
    """Bottom-left evidence tag. kind: DATA or MODEL; evidence: EXPERIMENT / SURVEY / TIME SERIES / ..."""
    alpha = 0.4 + 0.6 * clamp(alpha)      # never fully off: every shot carries its tag
    _TAGS_DRAWN.append((kind, evidence))
    x, y = 64, H - 64
    font(ctx, 28, MONO)
    w1 = ctx.text_extents(kind)[4] + 26
    ctx.set_source_rgba(*hexc(TAG_COL.get(kind, INK), 0.92 * alpha)); rounded(ctx, x, y - 40, w1, 46, 5); ctx.fill()
    text(ctx, kind, x + 13, y - 8, 28, BG, alpha, MONO, track=1)
    xx = x + w1 + 14
    if evidence:
        tw = text(ctx, evidence, xx, y - 8, 28, INK, alpha * 0.95, MONO, track=2)
        xx += tw + 18
    if note:
        text(ctx, note, xx, y - 8, 28, MUTED, alpha * 0.9, SANS_L)


_TAGS_DRAWN = []


def cite(ctx, s, alpha=1.0, y=None):
    """Small source line, bottom-right, above where subtitles sit."""
    if alpha <= 0.003 or not s: return
    text(ctx, s, W - 64, y or (H - 72), 28, MUTED, alpha * 0.9, SANS_L, anchor="r")


# ------------------------------------------------------------------ subtitles (preview narration)
CAP_SIZE = 36


def captions(ctx, sc, t):
    """Burned-in subtitles only while the film has no voice; with narration, the SRT carries them."""
    if sc.get("timed_by") == "voice" and not os.environ.get("BW_BURN_CAPTIONS"):
        return
    for c in sc["captions"]:
        if c["t0"] - 0.1 <= t <= c["t1"] + 0.3:
            a = smooth(ramp(t, c["t0"] - 0.1, c["t0"] + 0.15)) * (1 - smooth(ramp(t, c["t1"], c["t1"] + 0.3)))
            lines = balanced_wrap(ctx, c["text"], CAP_SIZE, 1300)
            lh = CAP_SIZE * 1.34
            y0 = H - 150 - (len(lines) - 1) * lh
            font(ctx, CAP_SIZE, SANS_L)
            wmax = max(ctx.text_extents(l)[4] for l in lines)
            ctx.set_source_rgba(*hexc("#05070A", 0.62 * a)); rounded(ctx, W / 2 - wmax / 2 - 22, y0 - CAP_SIZE - 6, wmax + 44, lh * len(lines) + 20, 8); ctx.fill()
            for i, l in enumerate(lines):
                text(ctx, l, W / 2, y0 + i * lh, CAP_SIZE, INK, a, SANS_L, anchor="c")


# ------------------------------------------------------------------ transitions: the camera never cuts
def warp(cv, t, t0, t1, direction=+1, n=2500, seed=0, col=None, cx=W / 2, cy=H / 2, alpha=1.0):
    """Streaming particles that rush outward (push in, direction=+1) or inward (pull back, -1)."""
    if not (t0 <= t <= t1): return
    x = (t - t0) / (t1 - t0)
    rng = np.random.default_rng(seed)
    ang = rng.uniform(0, 2 * np.pi, n); r0 = rng.uniform(0.02, 1.0, n) ** 0.6
    sp = rng.uniform(0.6, 1.4, n)
    env = math.sin(math.pi * x) * alpha
    for k in range(4):   # short trails
        xx = clamp(x - k * 0.012)
        rr = r0 * np.exp((xx if direction > 0 else (1 - xx)) * 2.6 * sp) * 120
        X = cx + np.cos(ang) * rr; Y = cy + np.sin(ang) * rr * 0.9
        c = col if col is not None else diverge(np.cos(ang) * 0.9)
        cv.points(X, Y, c, 0.5 * env * (1 - k * 0.22))


def vignette(ctx, strength=0.6):
    g = cairo.RadialGradient(W / 2, H / 2, H * 0.3, W / 2, H / 2, H * 1.0)
    g.add_color_stop_rgba(0, 0, 0, 0, 0)
    g.add_color_stop_rgba(1, 0.0, 0.0, 0.0, strength)
    ctx.set_source(g); ctx.paint()


def fade_black(ctx, a):
    if a > 0.002:
        ctx.set_source_rgba(*hexc(BG, a)); ctx.paint()


def panel(ctx, x, y, w, h, alpha=1.0, fill=0.72):
    if alpha <= 0.003: return
    ctx.set_source_rgba(*hexc("#0C0F14", fill * alpha)); rounded(ctx, x, y, w, h, 8); ctx.fill()
    ctx.set_source_rgba(*hexc(DIM, 0.9 * alpha)); ctx.set_line_width(1.2); rounded(ctx, x, y, w, h, 8); ctx.stroke()
