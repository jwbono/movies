"""Bake each DEM region into a 'night topo' raster: faint hillshade + thin contours on slate.
Output terrain/topo_<region>.png (RGBA, alpha feathered at edges so finer rasters blend
over coarser ones) plus a metadata json."""
import json, os, sys
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TERR = os.path.join(ROOT, "terrain")

BASE = np.array([0x0E, 0x11, 0x16], np.float32) / 255
CONTOUR = "#2C3440"
INTERVAL = {"west": 300, "ncal": 200, "sierra": 200, "svalley": 100, "yell": 100}
FEATHER = {"west": 90, "ncal": 60, "sierra": 60, "svalley": 120, "yell": 0}


def hillshade(e, lat_mid, deg_px_x, deg_px_y, az=315, alt=40, zf=1.6):
    dx = deg_px_x * 111320 * np.cos(np.radians(lat_mid))
    dy = deg_px_y * 110570
    gy, gx = np.gradient(e * zf, dy, dx)
    slope = np.arctan(np.hypot(gx, gy))
    aspect = np.arctan2(-gx, gy)
    a, b = np.radians(az), np.radians(alt)
    hs = np.sin(b) * np.cos(slope) + np.cos(b) * np.sin(slope) * np.cos(a - aspect)
    return np.clip(hs, 0, 1)


def bake(name):
    e = np.load(os.path.join(TERR, f"dem_{name}.npy"))
    m = json.load(open(os.path.join(TERR, f"dem_{name}.json")))
    H, W = e.shape
    lat_mid = (m["lat0"] + m["lat1"]) / 2
    land = e > 0.5
    el = np.where(land, e, 0)
    hs = hillshade(el, lat_mid, (m["lon1"] - m["lon0"]) / W, (m["lat1"] - m["lat0"]) / H)
    # night topo: shade modulates a narrow band around the base color
    shade = (hs - 0.55) * 0.16
    hi = np.clip(el / 4000.0, 0, 1) * 0.03
    rgb = BASE[None, None, :] + (shade + hi)[..., None] * np.array([0.85, 0.95, 1.15])[None, None, :]
    rgb = np.where(land[..., None], rgb, BASE * 0.82)
    rgb = np.clip(rgb, 0, 1)
    # contours via matplotlib, drawn at native raster resolution
    dpi = 100
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    ax.imshow(rgb, interpolation="nearest", aspect="auto")
    iv = INTERVAL[name]
    levels = np.arange(iv, 4500, iv)
    lw = 0.55 if name != "west" else 0.45
    ax.contour(np.where(land, e, -1), levels=levels, colors=CONTOUR, linewidths=lw, antialiased=True)
    ax.contour(np.where(land, e, -1), levels=levels[4::5], colors="#36404E", linewidths=lw * 1.4)
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    alpha = np.full((H, W), 255, np.uint8)
    f = FEATHER[name]
    if f:
        yy = np.minimum(np.arange(H), np.arange(H)[::-1])[:, None]
        xx = np.minimum(np.arange(W), np.arange(W)[::-1])[None, :]
        d = np.minimum(yy, xx).astype(np.float32)
        a = np.clip(d / f, 0, 1)
        a = a * a * (3 - 2 * a)
        alpha = (a * 255).astype(np.uint8)
    out = np.dstack([img, alpha])
    Image.fromarray(out, "RGBA").save(os.path.join(TERR, f"topo_{name}.png"))
    # contour-only layer, used to make the terrain 'light up' around a moving wolf
    fig = plt.figure(figsize=(W / dpi, H / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); fig.patch.set_alpha(0)
    ax.contour(np.where(land, e, -1), levels=levels, colors="#FFB27A", linewidths=lw * 1.5, antialiased=True)
    ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
    fig.canvas.draw()
    g = np.asarray(fig.canvas.buffer_rgba()).copy()
    plt.close(fig)
    g[..., 3] = (g[..., 3].astype(np.float32) * (alpha.astype(np.float32) / 255)).astype(np.uint8)
    Image.fromarray(g, "RGBA").save(os.path.join(TERR, f"glow_{name}.png"))
    print("baked", name, out.shape)


if __name__ == "__main__":
    for r in (sys.argv[1:] or INTERVAL):
        bake(r)
