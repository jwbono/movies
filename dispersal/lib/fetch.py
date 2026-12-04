"""Download public input data: AWS Terrain Tiles (terrarium; SRTM + USGS 3DEP/NED sources),
Natural Earth vectors, and US Census county boundaries (via plotly's mirror of the Census
cartographic boundary file). Everything lands in data/raw/ and is treated as data only."""
import io, json, math, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
TERR = os.path.join(ROOT, "terrain")

NE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/{}.geojson"
VECTORS = {
    "states": NE.format("ne_10m_admin_1_states_provinces"),
    "rivers": NE.format("ne_10m_rivers_lake_centerlines"),
    "rivers_na": NE.format("ne_10m_rivers_north_america"),
    "lakes": NE.format("ne_10m_lakes"),
    "lakes_na": NE.format("ne_10m_lakes_north_america"),
    "parks": NE.format("ne_10m_parks_and_protected_lands_area"),
    "counties": "https://raw.githubusercontent.com/plotly/datasets/master/geojson-counties-fips.json",
}
TILE = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"

# Terrain regions: name -> (lon0, lon1, lat0, lat1, zoom)
REGIONS = {
    "west":   (-128.5, -107.0, 30.5, 48.5, 8),
    "ncal":   (-124.2, -118.8, 38.3, 43.0, 9),
    "sierra": (-121.0, -116.8, 34.0, 39.2, 9),
    "svalley":(-121.25, -119.25, 38.85, 40.35, 11),
    "yell":   (-111.7, -108.3, 43.85, 45.45, 10),
}


def curl(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    tmp = dest + ".part"
    for attempt in range(4):
        r = subprocess.run(["curl", "-sfL", "-m", "300", "-o", tmp, url])
        if r.returncode == 0:
            os.replace(tmp, dest)
            return dest
    raise RuntimeError(f"download failed: {url}")


def fetch_vectors():
    os.makedirs(RAW, exist_ok=True)
    for k, u in VECTORS.items():
        curl(u, os.path.join(RAW, k + ".geojson"))
        print("vector", k, "ok")


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = (lon + 180) / 360 * n
    y = (1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n
    return x, y


def fetch_region(name):
    lon0, lon1, lat0, lat1, z = REGIONS[name]
    tdir = os.path.join(RAW, "tiles", str(z))
    os.makedirs(tdir, exist_ok=True)
    x0, y0 = lonlat_to_tile(lon0, lat1, z)
    x1, y1 = lonlat_to_tile(lon1, lat0, z)
    xs = range(int(x0), int(x1) + 1)
    ys = range(int(y0), int(y1) + 1)
    jobs = [(x, y) for x in xs for y in ys]

    def get(xy):
        x, y = xy
        return curl(TILE.format(z=z, x=x, y=y), os.path.join(tdir, f"{x}_{y}.png"))

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get, jobs))
    W, H = len(xs) * 256, len(ys) * 256
    mosaic = np.zeros((H, W), np.float32)
    for (x, y) in jobs:
        a = np.asarray(Image.open(os.path.join(tdir, f"{x}_{y}.png")).convert("RGB"), np.float32)
        e = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
        mosaic[(y - ys[0]) * 256:(y - ys[0] + 1) * 256, (x - xs[0]) * 256:(x - xs[0] + 1) * 256] = e
    # resample to an equirectangular lon/lat grid at ~ native resolution
    deg_per_px = 360 / (2 ** z * 256)
    nx = int(round((lon1 - lon0) / deg_per_px))
    ny = int(round((lat1 - lat0) / (deg_per_px * math.cos(math.radians((lat0 + lat1) / 2)))))
    lons = np.linspace(lon0, lon1, nx)
    lats = np.linspace(lat1, lat0, ny)
    tx = ((lons + 180) / 360 * 2 ** z - xs[0]) * 256
    ty = ((1 - np.arcsinh(np.tan(np.radians(lats))) / np.pi) / 2 * 2 ** z - ys[0]) * 256
    gx, gy = np.meshgrid(tx, ty)
    ix = np.clip(gx.astype(int), 0, W - 2); fx = gx - ix
    iy = np.clip(gy.astype(int), 0, H - 2); fy = gy - iy
    e = (mosaic[iy, ix] * (1 - fx) * (1 - fy) + mosaic[iy, ix + 1] * fx * (1 - fy)
         + mosaic[iy + 1, ix] * (1 - fx) * fy + mosaic[iy + 1, ix + 1] * fx * fy)
    os.makedirs(TERR, exist_ok=True)
    np.save(os.path.join(TERR, f"dem_{name}.npy"), e.astype(np.float32))
    with open(os.path.join(TERR, f"dem_{name}.json"), "w") as f:
        json.dump({"lon0": lon0, "lon1": lon1, "lat0": lat0, "lat1": lat1, "zoom": z,
                   "shape": list(e.shape)}, f)
    print("dem", name, e.shape, float(e.min()), float(e.max()))


if __name__ == "__main__":
    fetch_vectors()
    for r in (sys.argv[1:] or REGIONS):
        fetch_region(r)
