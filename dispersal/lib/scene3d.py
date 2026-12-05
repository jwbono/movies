"""Helpers for drawing telemetry overlays on the oblique 3D terrain."""
import math
import numpy as np
from lib.core import *
from lib import terrain3d as T3


def cam3_lerp(f, a, b, x):
    """a, b: dict(lon, lat, alt, yaw, pitch, fov)."""
    yaw = a["yaw"] + ((b["yaw"] - a["yaw"] + 180) % 360 - 180) * x
    return T3.Cam3(f, lerp(a["lon"], b["lon"], x), lerp(a["lat"], b["lat"], x), lerp(a["alt"], b["alt"], x),
                   yaw, lerp(a.get("pitch", 0.05), b.get("pitch", 0.05), x), lerp(a.get("fov", 58), b.get("fov", 58), x))


def cam3_path(f, t, keys):
    if t <= keys[0][0]:
        return cam3_lerp(f, keys[0][1], keys[0][1], 0)
    for (ta, a), (tb, b) in zip(keys, keys[1:]):
        if t <= tb:
            return cam3_lerp(f, a, b, ease(t, ta, tb))
    return cam3_lerp(f, keys[-1][1], keys[-1][1], 0)


def follow_cam(f, ll_target, back_deg=(0.42, -0.10), alt=7.0, pitch=0.07, fov=56):
    """Camera trailing a target: offset in (lat, lon) degrees, yawed to look at the target."""
    lon, lat = ll_target
    clat, clon = lat + back_deg[0], lon + back_deg[1]
    dx = (lon - clon) * f.kx; dy = (lat - clat) * f.ky
    yaw = math.degrees(math.atan2(dx, dy))
    return T3.Cam3(f, clon, clat, alt, yaw, pitch, fov)


def line3d(ctx, cam, depth, q, ll, color=EMBER, alpha=1.0, width=2.2, glow=True, lift=0.04, dash=None):
    ll = np.asarray(ll)
    x, y, vis, z = proj3(cam, depth, q, ll[:, 0], ll[:, 1], lift)
    c = hexc(color)
    passes = ((7, 0.10), (3.5, 0.22), (width, 0.95)) if glow else ((width, 0.9),)
    for wd, a in passes:
        ctx.set_source_rgba(c[0], c[1], c[2], a * alpha); ctx.set_line_width(wd)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND); ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        if dash: ctx.set_dash(dash)
        pen = False
        for i in range(len(x)):
            if vis[i] and abs(x[i]) < 5000 and abs(y[i]) < 5000:
                if pen: ctx.line_to(x[i], y[i])
                else: ctx.move_to(x[i], y[i]); pen = True
            else:
                pen = False
        ctx.stroke(); ctx.set_dash([])
    return x, y, vis


def trail3d(ctx, cam, depth, q, path, frac, alpha=1.0, base_alpha=0.45, lift=0.04):
    """Draw a lon/lat path up to frac with a bright head; returns head screen position (or None)."""
    n = len(path)
    k = max(1, int(frac * (n - 1)))
    if k < 1: return None
    pts = path[: k + 1]
    x, y, vis, z = proj3(cam, depth, q, pts[:, 0], pts[:, 1], lift)
    c = hexc(EMBER)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    for i in range(len(x) - 1):
        if not (vis[i] and vis[i + 1]): continue
        f_ = i / max(1, len(x) - 1)
        recent = clamp((i - (len(x) - 50)) / 50)
        a = (base_alpha + (1 - base_alpha) * recent) * alpha
        ctx.set_source_rgba(c[0], c[1], c[2], a); ctx.set_line_width(2.0 + 1.6 * recent)
        ctx.move_to(x[i], y[i]); ctx.line_to(x[i + 1], y[i + 1]); ctx.stroke()
    return (x[-1], y[-1], bool(vis[-1]), z[-1])


def label3d(ctx, cam, depth, q, lon, lat, s, alpha=1.0, size=28, color=INK, dy=-18, anchor="c", lift=0.05, face=None, tick=True):
    x, y, vis, z = proj3(cam, depth, q, lon, lat, lift)
    if not vis[0] or alpha <= 0.01: return None
    if tick:
        ctx.set_source_rgba(*hexc(color, 0.6 * alpha)); ctx.set_line_width(1)
        ctx.move_to(x[0], y[0]); ctx.line_to(x[0], y[0] + dy + 6); ctx.stroke()
    text(ctx, s, x[0], y[0] + dy, size, color, alpha, face or SANS_L, anchor=anchor)
    return x[0], y[0]


def county_line(name, state="06"):
    rings = vec()["counties"][f"{state}:{name}"]["rings"]
    return max(rings, key=len)
