"""Shared drawing toolkit: camera/projection, terrain mipmaps, vector layers, ember glyphs,
HUD, labels, captions. All drawing happens in 1920x1080 logical units."""
import json, math, os
import cairo
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H = 1920, 1080

def hexc(h, a=1.0):
    h = h.lstrip("#")
    return (int(h[0:2], 16) / 255, int(h[2:4], 16) / 255, int(h[4:6], 16) / 255, a)

SLATE = "#0E1116"; CONTOUR = "#2C3440"; EMBER = "#FF8A3D"; CONFLICT = "#B5474B"
ASPEN = "#E8C766"; BONE = "#D8D2C4"; INK = "#E6E2D8"; MUTED = "#8A94A3"; RIVER = "#2B4256"
SANS, SANS_L, MONO = "Inter", "Inter Light", "JetBrains Mono"

# ------------------------------------------------------------------ easing / timing
def clamp(x, a=0.0, b=1.0):
    return a if x < a else b if x > b else x

def ramp(t, t0, t1):
    if t1 <= t0:
        return 1.0 if t >= t1 else 0.0
    return clamp((t - t0) / (t1 - t0))

def smooth(x):
    x = clamp(x); return x * x * (3 - 2 * x)

def ease(t, t0, t1):
    x = ramp(t, t0, t1); return x * x * x * (x * (x * 6 - 15) + 10)

def lerp(a, b, x):
    return a + (b - a) * x

def fade(t, t0, t1, fin=0.6, fout=0.6):
    return smooth(ramp(t, t0, t0 + fin)) * (1 - smooth(ramp(t, t1 - fout, t1)))

# ------------------------------------------------------------------ camera
class Cam:
    """Camera centered on (lon, lat) with scale kmpp (km per logical pixel)."""
    def __init__(self, lon, lat, kmpp, lat_ref=40.0):
        self.lon, self.lat, self.kmpp, self.lat_ref = lon, lat, kmpp, lat_ref
        self.kx = 111.32 * math.cos(math.radians(lat_ref)); self.ky = 110.57

    def xy(self, lon, lat):
        return (W / 2 + (lon - self.lon) * self.kx / self.kmpp,
                H / 2 - (lat - self.lat) * self.ky / self.kmpp)

    def xya(self, ll):
        ll = np.asarray(ll, float)
        return np.stack([W / 2 + (ll[..., 0] - self.lon) * self.kx / self.kmpp,
                         H / 2 - (ll[..., 1] - self.lat) * self.ky / self.kmpp], -1)

    def inv(self, x, y):
        return (self.lon + (x - W / 2) * self.kmpp / self.kx, self.lat - (y - H / 2) * self.kmpp / self.ky)

    def bounds(self):
        a = self.inv(0, H); b = self.inv(W, 0)
        return a[0], b[0], a[1], b[1]

def cam_lerp(c0, c1, x):
    return Cam(lerp(c0.lon, c1.lon, x), lerp(c0.lat, c1.lat, x),
               math.exp(lerp(math.log(c0.kmpp), math.log(c1.kmpp), x)), lerp(c0.lat_ref, c1.lat_ref, x))

def cam_path(t, keys):
    """keys: list of (time, Cam). Eased interpolation between consecutive keys."""
    if t <= keys[0][0]:
        return keys[0][1]
    for (ta, ca), (tb, cb) in zip(keys, keys[1:]):
        if t <= tb:
            return cam_lerp(ca, cb, ease(t, ta, tb))
    return keys[-1][1]

# ------------------------------------------------------------------ terrain
_KEEP = []
class Raster:
    def __init__(self, name, kind="topo"):
        meta = json.load(open(os.path.join(ROOT, "terrain", f"dem_{name}.json")))
        self.name = name
        self.lon0, self.lon1, self.lat0, self.lat1 = meta["lon0"], meta["lon1"], meta["lat0"], meta["lat1"]
        img = Image.open(os.path.join(ROOT, "terrain", f"{kind}_{name}.png")).convert("RGBA")
        self.levels = []
        lvl = img
        for i in range(5):
            self.levels.append(self._surface(lvl))
            if min(lvl.size) < 300:
                break
            lvl = lvl.resize((lvl.size[0] // 2, lvl.size[1] // 2), Image.LANCZOS)
        self.w0, self.h0 = img.size
        self.native_km = (self.lon1 - self.lon0) / self.w0 * 111.32 * math.cos(math.radians((self.lat0 + self.lat1) / 2))

    @staticmethod
    def _surface(img):
        a = np.asarray(img, np.float32) / 255.0
        rgb = a[..., :3] * a[..., 3:4]
        bgra = np.dstack([rgb[..., 2], rgb[..., 1], rgb[..., 0], a[..., 3]])
        data = (bgra * 255 + 0.5).astype(np.uint8)
        h, w = data.shape[:2]
        stride = cairo.ImageSurface.format_stride_for_width(cairo.FORMAT_ARGB32, w)
        buf = np.zeros((h, stride // 4, 4), np.uint8); buf[:, :w] = data
        s = cairo.ImageSurface.create_for_data(memoryview(buf), cairo.FORMAT_ARGB32, w, h, stride)
        _KEEP.append(buf)
        return s

    def draw(self, ctx, cam, alpha=1.0, out_scale=1.0, mask=None):
        if alpha <= 0.003:
            return
        l0, l1, b0, b1 = cam.bounds()
        if l1 < self.lon0 or l0 > self.lon1 or b1 < self.lat0 or b0 > self.lat1:
            return
        x0, y0 = cam.xy(self.lon0, self.lat1)
        x1, y1 = cam.xy(self.lon1, self.lat0)
        dev_px = (x1 - x0) * out_scale
        # choose mip level whose width is >= the on-screen device width
        lvl = 0
        for i, s in enumerate(self.levels):
            if s.get_width() >= dev_px * 0.9:
                lvl = i
        s = self.levels[lvl]
        sx, sy = s.get_width() / (x1 - x0), s.get_height() / (y1 - y0)
        pat = cairo.SurfacePattern(s)
        pat.set_matrix(cairo.Matrix(xx=sx, yy=sy, x0=-x0 * sx, y0=-y0 * sy))
        pat.set_filter(cairo.FILTER_BILINEAR)
        ctx.save(); ctx.set_source(pat)
        if mask is None:
            ctx.paint_with_alpha(alpha)
        else:
            ctx.mask(mask)
        ctx.restore()

_RASTERS = {}
def raster(name, kind="topo"):
    if (name, kind) not in _RASTERS:
        _RASTERS[(name, kind)] = Raster(name, kind)
    return _RASTERS[(name, kind)]

def draw_terrain(ctx, cam, names=("west", "ncal", "sierra", "svalley"), alpha=1.0, out_scale=1.0, glow=None):
    """glow: list of (lon, lat, radius_km, strength): contour lines light up around those points."""
    ctx.set_source_rgba(*hexc(SLATE)); ctx.paint()
    used = []
    for i, n in enumerate(names):
        r = raster(n)
        if i == 0:
            a = 1.0
        else:  # fade finer rasters in once the camera is zoomed in enough to need them
            a = 1 - smooth(ramp(cam.kmpp, r.native_km * 2.0, r.native_km * 3.2))
        r.draw(ctx, cam, a * alpha, out_scale)
        used.append((n, a))
    if glow:
        n, a = max(used, key=lambda u: (u[1] > 0.5, -raster(u[0]).native_km))
        g = raster(n, "glow")
        for lon, lat, rkm, k in glow:
            if k <= 0.01: continue
            x, y = cam.xy(lon, lat); R = rkm / cam.kmpp
            m = cairo.RadialGradient(x, y, 0, x, y, R)
            m.add_color_stop_rgba(0, 0, 0, 0, 0.55 * k * alpha)
            m.add_color_stop_rgba(0.45, 0, 0, 0, 0.22 * k * alpha)
            m.add_color_stop_rgba(1, 0, 0, 0, 0)
            g.draw(ctx, cam, 1.0, out_scale, mask=m)
    if alpha < 1:
        ctx.set_source_rgba(*hexc(SLATE, 1 - alpha)); ctx.paint()

# ------------------------------------------------------------------ vectors
_VEC = None
def vec():
    global _VEC
    if _VEC is None:
        _VEC = json.load(open(os.path.join(ROOT, "data", "vec.json")))
    return _VEC

def poly(ctx, cam, ring, close=False):
    p = cam.xya(ring)
    ctx.move_to(*p[0])
    for x, y in p[1:]:
        ctx.line_to(x, y)
    if close:
        ctx.close_path()

def draw_states(ctx, cam, alpha=1.0, names=None, color="#5A6575", width=1.4):
    if alpha <= 0: return
    ctx.set_source_rgba(*hexc(color, alpha)); ctx.set_line_width(width)
    for n, rings in vec()["states"].items():
        if names and n not in names: continue
        for r in rings:
            poly(ctx, cam, r)
    ctx.stroke()

def draw_counties(ctx, cam, alpha=1.0, states=("06",), color="#3A4452"):
    if alpha <= 0: return
    ctx.set_source_rgba(*hexc(color, alpha)); ctx.set_line_width(0.9)
    ctx.set_dash([4, 5])
    for k, c in vec()["counties"].items():
        if k[:2] in states:
            for r in c["rings"]:
                poly(ctx, cam, r)
    ctx.stroke(); ctx.set_dash([])

def county_center(state_fips, name):
    return vec()["counties"][f"{state_fips}:{name}"]["c"]

def draw_county(ctx, cam, state_fips, name, fill_rgba=None, stroke_rgba=None, width=1.6):
    c = vec()["counties"][f"{state_fips}:{name}"]
    for r in c["rings"]:
        poly(ctx, cam, r, close=True)
    if fill_rgba:
        ctx.set_source_rgba(*fill_rgba); ctx.fill_preserve()
    if stroke_rgba:
        ctx.set_source_rgba(*stroke_rgba); ctx.set_line_width(width); ctx.stroke()
    ctx.new_path()

def draw_water(ctx, cam, alpha=1.0, min_rank=99):
    if alpha <= 0: return
    ctx.set_source_rgba(*hexc(RIVER, 0.75 * alpha)); ctx.set_line_width(1.1)
    for rv in vec()["rivers"]:
        if (rv["sr"] or 0) <= min_rank:
            for r in rv["rings"]:
                poly(ctx, cam, r)
    ctx.stroke()
    for lk in vec()["lakes"]:
        for r in lk["rings"]:
            poly(ctx, cam, r, close=True)
    ctx.set_source_rgba(*hexc("#16212C", alpha)); ctx.fill_preserve()
    ctx.set_source_rgba(*hexc(RIVER, alpha)); ctx.set_line_width(1.0); ctx.stroke()

# ------------------------------------------------------------------ text
def font(ctx, size, face=SANS, bold=False):
    ctx.select_font_face(face, cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(size)

def text(ctx, s, x, y, size=30, color=INK, alpha=1.0, face=SANS, anchor="l", bold=False, track=0.0, glow=None):
    if alpha <= 0.003: return 0
    font(ctx, size, face, bold)
    if track:
        widths = [ctx.text_extents(ch)[4] + track for ch in s]
        tw = sum(widths) - track
    else:
        tw = ctx.text_extents(s)[4]
    if anchor == "c": x -= tw / 2
    elif anchor == "r": x -= tw
    if glow:
        for rad, ga in ((6, 0.10), (3, 0.18)):
            ctx.set_source_rgba(*hexc(glow, ga * alpha))
            for dx, dy in ((rad, 0), (-rad, 0), (0, rad), (0, -rad)):
                ctx.move_to(x + dx, y + dy); ctx.show_text(s)
    ctx.set_source_rgba(*hexc(color, alpha))
    if track:
        cx = x
        for ch, w in zip(s, widths):
            ctx.move_to(cx, y); ctx.show_text(ch); cx += w
    else:
        ctx.move_to(x, y); ctx.show_text(s)
    return tw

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
    """Wrap into the minimum number of lines, then balance line lengths."""
    lines = wrap(ctx, s, size, maxw, face)
    n = len(lines)
    if n <= 1: return lines
    lo, hi = maxw * 0.45, maxw
    best = lines
    for _ in range(18):
        mid = (lo + hi) / 2
        l2 = wrap(ctx, s, size, mid, face)
        if len(l2) <= n:
            best, hi = l2, mid
        else:
            lo = mid
    return best

# ------------------------------------------------------------------ captions (the narration)
CAP_SIZE = 46
def draw_caption(ctx, cap, t):
    t0, t1, s = cap["t0"], cap["t1"], cap["text"]
    if t < t0 - 0.05 or t > t1 + 0.05: return
    out = 1 - smooth(ramp(t, t1 - 0.7, t1))
    lines = balanced_wrap(ctx, s, CAP_SIZE, 1240)
    lh = CAP_SIZE * 1.38
    base_y = H - 118 - (len(lines) - 1) * lh
    # soft band behind the text for legibility over bright map content
    band_a = 0.55 * smooth(ramp(t, t0 - 0.2, t0 + 0.4)) * out
    g = cairo.LinearGradient(0, base_y - 120, 0, H)
    g.add_color_stop_rgba(0, *hexc(SLATE, 0)[:3], 0)
    g.add_color_stop_rgba(0.45, *hexc(SLATE)[:3], band_a)
    g.add_color_stop_rgba(1, *hexc(SLATE)[:3], band_a)
    ctx.set_source(g); ctx.rectangle(0, base_y - 120, W, H - base_y + 120); ctx.fill()
    # small ember rule above the text
    ra = smooth(ramp(t, t0, t0 + 0.6)) * out
    ctx.set_source_rgba(*hexc(EMBER, 0.85 * ra)); ctx.set_line_width(2)
    rw = 46 * ra
    ry = base_y - CAP_SIZE - 16
    ctx.move_to(W / 2 - rw / 2, ry); ctx.line_to(W / 2 + rw / 2, ry); ctx.stroke()
    # word-by-word reveal: each word fades/rises in over 0.45 s, 16 words per second
    font(ctx, CAP_SIZE, SANS_L)
    wi = 0
    space = ctx.text_extents("a b")[4] - ctx.text_extents("ab")[4]
    for li, line in enumerate(lines):
        words = line.split()
        lw = ctx.text_extents(line)[4]
        x = W / 2 - lw / 2
        y = base_y + li * lh
        for w in words:
            ws = t0 + wi * (1 / 16.0)
            a = smooth(ramp(t, ws, ws + 0.45)) * out
            dy = (1 - smooth(ramp(t, ws, ws + 0.6))) * 10
            if a > 0.003:
                ctx.set_source_rgba(*hexc(INK, a))
                ctx.move_to(x, y + dy); ctx.show_text(w)
            x += ctx.text_extents(w)[4] + space
            wi += 1

def draw_captions(ctx, caps, t):
    for c in caps:
        draw_caption(ctx, c, t)

# ------------------------------------------------------------------ ember glyphs
def glow_dot(ctx, x, y, r=7, color=EMBER, alpha=1.0, halo=5.0):
    if alpha <= 0.003: return
    c = hexc(color)
    g = cairo.RadialGradient(x, y, 0, x, y, r * halo)
    g.add_color_stop_rgba(0, c[0], c[1], c[2], 0.55 * alpha)
    g.add_color_stop_rgba(0.25, c[0], c[1], c[2], 0.18 * alpha)
    g.add_color_stop_rgba(1, c[0], c[1], c[2], 0)
    ctx.set_source(g); ctx.arc(x, y, r * halo, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(1, 0.93, 0.85, alpha); ctx.arc(x, y, r * 0.55, 0, 2 * math.pi); ctx.fill()
    ctx.set_source_rgba(c[0], c[1], c[2], alpha); ctx.set_line_width(r * 0.35)
    ctx.arc(x, y, r * 0.75, 0, 2 * math.pi); ctx.stroke()

def trail(ctx, pts, head_frac=1.0, color=EMBER, width=2.4, alpha=1.0, fade_len=60, base_alpha=0.35):
    """pts: Nx2 screen coords. Draw path up to head index; recent part bright, older part dim."""
    n = len(pts)
    if n < 2 or alpha <= 0: return None
    hi = head_frac * (n - 1)
    k = int(hi)
    c = hexc(color)
    if k >= 1:
        ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        # dim persistent track
        ctx.set_source_rgba(c[0], c[1], c[2], base_alpha * alpha); ctx.set_line_width(width)
        ctx.move_to(*pts[0])
        for p in pts[1:k + 1]: ctx.line_to(*p)
        ctx.stroke()
        # bright fading head
        s = max(0, k - fade_len)
        for i in range(s, k):
            f = (i - s) / max(1, k - s)
            ctx.set_source_rgba(c[0], c[1], c[2], (base_alpha + (1 - base_alpha) * f) * alpha)
            ctx.set_line_width(width * (1 + 0.6 * f))
            ctx.move_to(*pts[i]); ctx.line_to(*pts[i + 1]); ctx.stroke()
    f = hi - k
    if k + 1 < n:
        hx = pts[k][0] + (pts[k + 1][0] - pts[k][0]) * f; hy = pts[k][1] + (pts[k + 1][1] - pts[k][1]) * f
    else:
        hx, hy = pts[-1]
    return hx, hy

_HR = {}
def _home_range(seed):
    """Simulated GPS fixes for one pack and kernel-density isopleths (50% core, 95% range),
    in unit coordinates. This is how home ranges are actually estimated from collar data."""
    if seed in _HR: return _HR[seed]
    rng = np.random.default_rng(seed)
    k = rng.integers(2, 4)
    cents = rng.normal(0, 0.32, (k, 2)); wts = rng.dirichlet(np.ones(k) * 2)
    n = 260
    comp = rng.choice(k, n, p=wts)
    pts = cents[comp] + rng.normal(0, 1, (n, 2)) * rng.uniform(0.18, 0.3, (k, 2))[comp]
    g = np.linspace(-1.6, 1.6, 90)
    X, Y = np.meshgrid(g, g)
    bw = 0.17
    Z = np.zeros_like(X)
    for px, py in pts:
        Z += np.exp(-((X - px) ** 2 + (Y - py) ** 2) / (2 * bw * bw))
    Z /= Z.sum()
    zs = np.sort(Z.ravel())[::-1]; cs = np.cumsum(zs)
    lev = {q: zs[np.searchsorted(cs, q)] for q in (0.5, 0.95)}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(); cs_ = plt.contour(X, Y, Z, levels=[lev[0.95], lev[0.5]]); plt.close(fig)
    paths = []
    for li, segs in enumerate(cs_.allsegs):
        paths.append([np.asarray(sg) for sg in segs if len(sg) > 3])
    _HR[seed] = (pts, paths)
    return _HR[seed]

def territory(ctx, x, y, r, alpha=1.0, seed=0, color=EMBER, t=0.0, fixes=True):
    """Pack home range: soft fill + 95% / 50% kernel-density isopleths + faint GPS fixes."""
    if alpha <= 0.003 or r <= 0: return
    pts, (p95, p50) = _home_range(seed % 997)
    c = hexc(color)
    breathe = 1 + 0.02 * math.sin(t * 0.7 + seed)
    rr = r * breathe
    g = cairo.RadialGradient(x, y, 0, x, y, rr * 1.2)
    g.add_color_stop_rgba(0, c[0], c[1], c[2], 0.13 * alpha); g.add_color_stop_rgba(1, c[0], c[1], c[2], 0)
    for seg in p95:
        ctx.move_to(x + seg[0][0] * rr, y + seg[0][1] * rr)
        for px, py in seg[1:]: ctx.line_to(x + px * rr, y + py * rr)
        ctx.close_path()
    ctx.set_source(g); ctx.fill_preserve()
    ctx.set_source_rgba(c[0], c[1], c[2], 0.55 * alpha); ctx.set_line_width(1.1); ctx.stroke()
    for seg in p50:
        ctx.move_to(x + seg[0][0] * rr, y + seg[0][1] * rr)
        for px, py in seg[1:]: ctx.line_to(x + px * rr, y + py * rr)
        ctx.close_path()
    ctx.set_source_rgba(c[0], c[1], c[2], 0.10 * alpha); ctx.fill_preserve()
    ctx.set_source_rgba(c[0], c[1], c[2], 0.8 * alpha); ctx.set_line_width(1.4); ctx.stroke()
    if fixes and rr > 25:
        ctx.set_source_rgba(c[0], c[1], c[2], 0.35 * alpha)
        step = 1 if rr > 70 else 3
        for px, py in pts[::step]:
            ctx.rectangle(x + px * rr - 0.8, y + py * rr - 0.8, 1.6, 1.6)
        ctx.fill()

def territory_blob(ctx, x, y, r, alpha=1.0, seed=0, color=EMBER, t=0.0):
    """Soft ember territory blob: a handful of overlapping radial gradients, gently breathing."""
    if alpha <= 0.003 or r <= 0: return
    rng = np.random.default_rng(seed)
    c = hexc(color)
    offs = rng.normal(0, 0.28, (6, 2)); rs = rng.uniform(0.55, 0.85, 6); ph = rng.uniform(0, 6.28, 6)
    for (ox, oy), rr, p in zip(offs, rs, ph):
        br = 1 + 0.04 * math.sin(t * 0.8 + p)
        cx, cy, R = x + ox * r, y + oy * r, rr * r * br
        g = cairo.RadialGradient(cx, cy, 0, cx, cy, R)
        g.add_color_stop_rgba(0, c[0], c[1], c[2], 0.16 * alpha)
        g.add_color_stop_rgba(0.6, c[0], c[1], c[2], 0.09 * alpha)
        g.add_color_stop_rgba(1, c[0], c[1], c[2], 0)
        ctx.set_source(g); ctx.arc(cx, cy, R, 0, 2 * math.pi); ctx.fill()

def ring_pulse(ctx, x, y, r, alpha, color=EMBER, width=2.0):
    if alpha <= 0.003: return
    ctx.set_source_rgba(*hexc(color, alpha)); ctx.set_line_width(width)
    ctx.arc(x, y, r, 0, 2 * math.pi); ctx.stroke()

# ------------------------------------------------------------------ HUD + tags
def hud(ctx, rows, alpha=1.0, x=64, y=60, title="TELEMETRY"):
    """rows: list of (key, value). Collar-readout style, monospace, ember."""
    if alpha <= 0.003: return
    w, lh = 430, 40
    h = 56 + lh * len(rows)
    ctx.set_source_rgba(*hexc("#0A0D11", 0.72 * alpha)); ctx.rectangle(x, y, w, h); ctx.fill()
    ctx.set_source_rgba(*hexc(EMBER, 0.55 * alpha)); ctx.set_line_width(1.2)
    L = 18  # corner brackets
    for (cx, cy, dx, dy) in ((x, y, 1, 1), (x + w, y, -1, 1), (x, y + h, 1, -1), (x + w, y + h, -1, -1)):
        ctx.move_to(cx + dx * L, cy); ctx.line_to(cx, cy); ctx.line_to(cx, cy + dy * L)
    ctx.stroke()
    blink = 1.0
    glow_dot(ctx, x + 26, y + 30, r=4, alpha=alpha * blink, halo=3)
    text(ctx, title, x + 42, y + 40, 28, EMBER, alpha * 0.85, MONO, track=2)
    for i, (k, v) in enumerate(rows):
        yy = y + 40 + lh * (i + 1)
        text(ctx, k, x + 22, yy, 28, MUTED, alpha, MONO)
        text(ctx, v, x + 150, yy, 30, EMBER, alpha, MONO, glow=EMBER)

def approx_tag(ctx, alpha=1.0, label="APPROXIMATE", note="reconstructed from county-level descriptions"):
    if alpha <= 0.003: return
    font(ctx, 28, MONO)
    s = f"≈ {label}"
    tw = ctx.text_extents(s)[4]
    x, y = W - 64 - tw - 28, 62
    ctx.set_source_rgba(*hexc("#0A0D11", 0.7 * alpha)); rounded(ctx, x, y, tw + 28, 44, 6); ctx.fill()
    ctx.set_source_rgba(*hexc(EMBER, 0.6 * alpha)); ctx.set_line_width(1.2); rounded(ctx, x, y, tw + 28, 44, 6); ctx.stroke()
    text(ctx, s, x + 14, y + 31, 28, EMBER, alpha, MONO)
    if note:
        text(ctx, note, W - 64, y + 80, 28, MUTED, alpha * 0.9, SANS_L, anchor="r")

def rounded(ctx, x, y, w, h, r):
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0); ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi); ctx.arc(x + r, y + r, r, math.pi, 1.5 * math.pi)
    ctx.close_path()

def label(ctx, s, x, y, alpha=1.0, size=30, color=INK, sub=None, sub_color=MUTED, anchor="l", face=SANS):
    text(ctx, s, x, y, size, color, alpha, face, anchor=anchor)
    if sub:
        text(ctx, sub, x, y + size * 1.15, 28, sub_color, alpha * 0.95, SANS_L, anchor=anchor)

def leader(ctx, x0, y0, x1, y1, alpha=1.0, color=MUTED):
    if alpha <= 0: return
    ctx.set_source_rgba(*hexc(color, 0.7 * alpha)); ctx.set_line_width(1.0)
    ctx.move_to(x0, y0); ctx.line_to(x1, y1); ctx.stroke()

def vignette(ctx, strength=0.55):
    g = cairo.RadialGradient(W / 2, H / 2, H * 0.35, W / 2, H / 2, H * 1.05)
    g.add_color_stop_rgba(0, 0, 0, 0, 0)
    g.add_color_stop_rgba(1, 0.02, 0.025, 0.03, strength)
    ctx.set_source(g); ctx.paint()

def fade_black(ctx, a):
    if a > 0.002:
        ctx.set_source_rgba(*hexc(SLATE, a)); ctx.paint()

# ------------------------------------------------------------------ geometry helpers
def catmull(points, n_per=24):
    P = np.asarray(points, float)
    P = np.vstack([P[0], P, P[-1]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for s in np.linspace(0, 1, n_per, endpoint=False):
            s2, s3 = s * s, s * s * s
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s3))
    out.append(P[-2])
    return np.array(out)

def meander(path, amp, seed, freq=9):
    """Add smooth seeded wobble perpendicular to a lon/lat path."""
    rng = np.random.default_rng(seed)
    n = len(path)
    d = np.gradient(path, axis=0)
    nrm = np.stack([-d[:, 1], d[:, 0]], -1)
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    s = np.linspace(0, 1, n)
    w = np.zeros(n)
    for k in range(1, 5):
        w += rng.normal(0, 1 / k) * np.sin(2 * math.pi * (freq * k * s / 2) + rng.uniform(0, 6.28))
    taper = np.minimum(1, np.minimum(s, 1 - s) * 30)
    return path + nrm * (w * amp * taper)[:, None]

def path_length_km(ll):
    ll = np.asarray(ll)
    dlon = np.diff(ll[:, 0]) * 111.32 * np.cos(np.radians(ll[:-1, 1]))
    dlat = np.diff(ll[:, 1]) * 110.57
    return np.concatenate([[0], np.cumsum(np.hypot(dlon, dlat))])

# ------------------------------------------------------------------ 3D terrain layer
def draw_3d(ctx, cam3, q, exposure=1.25):
    """Render the oblique terrain at device resolution and paint it. Returns (depth, q) for overlays."""
    from lib import terrain3d as T3
    w, h = int(W * q), int(H * q)
    img, depth, _ = T3.render(cam3, w, h, n_steps=900 if q >= 1 else 520)
    img = np.clip(img * exposure, 0, 1) ** 0.85
    bgra = np.zeros((h, w, 4), np.uint8)
    bgra[..., 0] = (img[..., 2] * 255).astype(np.uint8); bgra[..., 1] = (img[..., 1] * 255).astype(np.uint8)
    bgra[..., 2] = (img[..., 0] * 255).astype(np.uint8); bgra[..., 3] = 255
    surf = cairo.ImageSurface.create_for_data(memoryview(bgra), cairo.FORMAT_ARGB32, w, h, w * 4)
    ctx.save(); ctx.scale(1 / q, 1 / q); ctx.set_source_surface(surf, 0, 0); ctx.paint(); ctx.restore()
    surf.finish()
    return depth

def proj3(cam3, depth, q, lon, lat, lift=0.03):
    """Project lon/lat to logical screen coords; returns x, y, visible mask."""
    from lib import terrain3d as T3
    w, h = int(W * q), int(H * q)
    sx, sy, z = T3.project(cam3, np.atleast_1d(lon), np.atleast_1d(lat), w, h, lift_km=lift)
    vis = T3.visible(depth, sx, sy, z)
    return sx / q, sy / q, vis, z
