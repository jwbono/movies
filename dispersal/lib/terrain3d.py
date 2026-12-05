"""Oblique 3D terrain at night: a vectorized 'voxel space' height-field renderer in numpy.

For each screen column we march outward along the view ray at geometrically spaced depths,
sample height + moonlit texture, project to a screen row, and resolve occlusion front-to-back
with a running minimum. Distance haze fades to the night sky. The same camera exposes
`project()` so overlays (tracks, dots, labels) sit on the terrain."""
import json, math, os
import numpy as np
from PIL import Image
from scipy import ndimage

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKY_TOP = np.array([0.020, 0.024, 0.032]); SKY_HZ = np.array([0.075, 0.090, 0.115])
HAZE = np.array([0.070, 0.085, 0.108])


class Field:
    """Height (km) and color texture on a local km grid (x east, y north) for one DEM region."""
    def __init__(self, name, step=1):
        meta = json.load(open(os.path.join(ROOT, "terrain", f"dem_{name}.json")))
        e = np.load(os.path.join(ROOT, "terrain", f"dem_{name}.npy"))[::step, ::step]
        topo = np.asarray(Image.open(os.path.join(ROOT, "terrain", f"topo_{name}.png")).convert("RGB"), np.float32)[::step, ::step] / 255
        self.lon0, self.lon1, self.lat0, self.lat1 = meta["lon0"], meta["lon1"], meta["lat0"], meta["lat1"]
        self.lat_ref = (self.lat0 + self.lat1) / 2
        self.kx = 111.32 * math.cos(math.radians(self.lat_ref)); self.ky = 110.57
        H, W = e.shape
        self.H, self.W = H, W
        self.dx = (self.lon1 - self.lon0) * self.kx / W     # km per cell
        self.dy = (self.lat1 - self.lat0) * self.ky / H
        land = e > 0.5
        self.h = np.where(land, e, 0).astype(np.float32) / 1000.0
        # moonlit shading: low sun from the west-northwest, cool tint, plus the topo texture's contours
        gy, gx = np.gradient(self.h * 1000 * 2.2, self.dy * 1000, self.dx * 1000)
        slope = np.arctan(np.hypot(gx, gy)); aspect = np.arctan2(-gx, gy)
        az, alt = np.radians(290), np.radians(28)
        hs = np.clip(np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - aspect), 0, 1)
        moon = np.array([0.55, 0.66, 0.85], np.float32)
        base = (0.045 + 0.40 * hs[..., None] ** 1.3 * moon[None, None, :]).astype(np.float32)
        snow = np.clip((self.h - 3.0) / 0.9, 0, 1)[..., None] * 0.10 * hs[..., None]
        tex = base + snow + (topo - topo.mean()) * 0.0
        tex = np.where(land[..., None], tex, np.array([0.03, 0.04, 0.055]))
        self.tex = np.clip(tex, 0, 1).astype(np.float32)
        # a blurred copy for far distances (anti-shimmer)
        self.tex_mid = ndimage.uniform_filter(self.tex, size=(3, 3, 1))
        self.tex_far = ndimage.uniform_filter(self.tex, size=(7, 7, 1))
        self.h_far = ndimage.uniform_filter(self.h, size=5)

    def ll_to_xy(self, lon, lat):
        return (np.asarray(lon) - self.lon0) * self.kx, (np.asarray(lat) - self.lat0) * self.ky

    def height_at(self, x, y):
        i = np.clip(((self.lat1 - self.lat0) * self.ky - y) / self.dy, 0, self.H - 1).astype(int)
        j = np.clip(x / self.dx, 0, self.W - 1).astype(int)
        return self.h[i, j]


_F = {}
def field(name):
    if name not in _F:
        _F[name] = Field(name)
    return _F[name]


class Cam3:
    def __init__(self, f, lon, lat, alt_km, yaw_deg, pitch=0.0, fov=58, ve=1.8):
        self.f = f
        self.x, self.y = f.ll_to_xy(lon, lat)
        self.alt = float(f.height_at(self.x, self.y)) * ve + alt_km   # alt_km = clearance above ground
        self.yaw = math.radians(yaw_deg); self.pitch = pitch; self.fov = fov; self.ve = ve

    def basis(self):
        fx, fy = math.sin(self.yaw), math.cos(self.yaw)     # yaw 0 = looking north
        rx, ry = fy, -fx
        return fx, fy, rx, ry


def render(cam, w, h, n_steps=900, z_near=0.4, z_far=260.0, stars_seed=3):
    f = cam.f
    focal = (w / 2) / math.tan(math.radians(cam.fov / 2))
    horizon = h * (0.40 + cam.pitch)
    fx, fy, rx, ry = cam.basis()
    jit = np.random.default_rng(11).uniform(0, 1, w)[None, :]          # per-column dither breaks depth banding
    zs2 = z_near * (z_far / z_near) ** ((np.arange(n_steps)[:, None] + jit) / n_steps)
    zs = zs2.mean(1)
    cols = (np.arange(w) - w / 2) / focal
    X = cam.x + fx * zs2 + rx * zs2 * cols[None, :]
    Y = cam.y + fy * zs2 + ry * zs2 * cols[None, :]
    i = ((f.lat1 - f.lat0) * f.ky - Y) / f.dy
    j = X / f.dx
    inside = (i >= 0) & (i < f.H - 1) & (j >= 0) & (j < f.W - 1)
    i = np.clip(i, 0, f.H - 1.001); j = np.clip(j, 0, f.W - 1.001)
    ii = i.astype(np.int32); jj = j.astype(np.int32)
    fi = (i - ii).astype(np.float32); fj = (j - jj).astype(np.float32)
    far = zs[:, None] > 60
    hsrc = f.h
    hgt = (hsrc[ii, jj] * (1 - fi) * (1 - fj) + hsrc[ii + 1, jj] * fi * (1 - fj)
           + hsrc[ii, jj + 1] * (1 - fi) * fj + hsrc[ii + 1, jj + 1] * fi * fj)
    hgt = np.where(inside, hgt, -0.5)
    ys = horizon + (cam.alt - hgt * cam.ve) * focal / zs2
    ys = np.clip(ys, -1, h)
    ymin = np.minimum.accumulate(ys, axis=0)            # front-to-back occlusion
    rows = np.arange(h, dtype=np.float32)
    idx = np.empty((h, w), np.int32)
    neg = -ymin
    for c in range(w):
        idx[:, c] = np.searchsorted(neg[:, c], -rows, side="left")
    sky = idx >= n_steps
    idc = np.minimum(idx, n_steps - 1)
    cc = np.broadcast_to(np.arange(w)[None, :], (h, w))
    ti, tj = ii[idc, cc], jj[idc, cc]
    a, b = fi[idc, cc][..., None], fj[idc, cc][..., None]
    zf = zs2[idc, cc]
    T = f.tex
    tex = (T[ti, tj] * (1 - a) * (1 - b) + T[ti + 1, tj] * a * (1 - b) + T[ti, tj + 1] * (1 - a) * b + T[ti + 1, tj + 1] * a * b)
    # mip by depth relative to altitude (oblique compression is what aliases)
    comp = zf / max(cam.alt, 0.3)
    tex = np.where((comp > 4)[..., None], f.tex_mid[ti, tj], tex)
    tex = np.where((comp > 12)[..., None], f.tex_far[ti, tj], tex)
    tex = np.where(inside[idc, cc][..., None], tex, HAZE * 0.8)
    fog = (1 - np.exp(-zf / 140.0))[..., None] ** 1.2
    img = tex * (1 - fog) + HAZE * fog
    # sky
    t = np.clip(rows / max(horizon, 1), 0, 1)[:, None, None]
    skyc = SKY_TOP * (1 - t) + SKY_HZ * t
    img = np.where(sky[..., None], np.broadcast_to(skyc, (h, w, 3)), img)
    rng = np.random.default_rng(stars_seed)
    n = int(w * h / 2500)
    sx = rng.integers(0, w, n); sy = rng.integers(0, int(max(horizon - 20, 1)), n); sb = rng.uniform(0.15, 0.6, n)
    ok = sky[sy, sx]
    img[sy[ok], sx[ok]] = np.maximum(img[sy[ok], sx[ok]], sb[ok][:, None] * np.array([0.85, 0.9, 1.0]))
    depth = np.where(sky, np.inf, zf)
    return img.astype(np.float32), depth, (focal, horizon)


def project(cam, lon, lat, w, h, lift_km=0.03, ground=True):
    """lon/lat (arrays) -> screen x, y, depth z (km). Points behind the camera get z<=0."""
    f = cam.f
    focal = (w / 2) / math.tan(math.radians(cam.fov / 2))
    horizon = h * (0.40 + cam.pitch)
    x, y = f.ll_to_xy(lon, lat)
    fx, fy, rx, ry = cam.basis()
    dx, dy = x - cam.x, y - cam.y
    z = dx * fx + dy * fy
    lat_ = dx * rx + dy * ry
    hg = f.height_at(x, y) if ground else 0
    zz = np.where(z > 0.05, z, 0.05)
    sx = w / 2 + lat_ / zz * focal
    sy = horizon + (cam.alt - (hg + lift_km) * cam.ve) * focal / zz
    return sx, sy, z


def visible(depth, sx, sy, z, tol=1.5):
    """Occlusion test of projected points against the rendered depth buffer."""
    h, w = depth.shape
    xi = np.clip(np.asarray(sx).astype(int), 0, w - 1); yi = np.clip(np.asarray(sy).astype(int), 0, h - 1)
    onscreen = (sx >= 0) & (sx < w) & (sy >= 0) & (sy < h) & (z > 0.1)
    return onscreen & (np.asarray(z) <= depth[yi, xi] * 1.03 + tol)
