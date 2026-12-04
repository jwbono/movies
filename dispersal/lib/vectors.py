"""Clip and simplify the public vector inputs into data/vec.json (lon/lat rings)."""
import json, os
from shapely.geometry import shape, box, mapping

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
BBOX = box(-127, 31, -108, 48)


def rings(geom, tol):
    g = geom.intersection(BBOX).simplify(tol, preserve_topology=True)
    out = []
    if g.is_empty:
        return out
    gs = getattr(g, "geoms", [g])
    for p in gs:
        if p.geom_type == "Polygon":
            out.append([[round(x, 4), round(y, 4)] for x, y in p.exterior.coords])
        elif p.geom_type == "LineString":
            out.append([[round(x, 4), round(y, 4)] for x, y in p.coords])
        elif hasattr(p, "geoms"):
            for q in p.geoms:
                out.extend(rings(q, tol))
    return out


def load(name):
    return [f for f in json.load(open(os.path.join(RAW, name + ".geojson")))["features"] if f.get("geometry")]


def main():
    vec = {"states": {}, "counties": {}, "rivers": [], "lakes": [], "parks": {}}
    for f in load("states"):
        p = f["properties"]
        if p.get("adm0_a3") in ("USA", "MEX", "CAN"):
            g = shape(f["geometry"])
            if g.intersects(BBOX):
                vec["states"][p["name"]] = rings(g.boundary, 0.01)
    for f in load("counties"):
        p = f["properties"]
        if p["STATE"] in ("06", "41", "32"):
            g = shape(f["geometry"])
            c = g.centroid
            vec["counties"][p["STATE"] + ":" + p["NAME"]] = {
                "rings": rings(g.boundary, 0.005), "c": [round(c.x, 3), round(c.y, 3)]}
    for k in ("rivers", "rivers_na"):
        for f in load(k):
            g = shape(f["geometry"])
            if g.intersects(BBOX):
                vec["rivers"].append({"name": f["properties"].get("name"),
                                      "sr": f["properties"].get("scalerank"),
                                      "rings": rings(g, 0.003)})
    for k in ("lakes", "lakes_na"):
        for f in load(k):
            g = shape(f["geometry"])
            if g.intersects(BBOX):
                vec["lakes"].append({"name": f["properties"].get("name"), "rings": rings(g, 0.002)})
    for f in load("parks"):
        n = f["properties"].get("name")
        if n in ("Yellowstone", "Sequoia", "Kings Canyon", "Lassen Volcanic", "Crater Lake", "Yosemite"):
            vec["parks"][n] = rings(shape(f["geometry"]), 0.003)
    json.dump(vec, open(os.path.join(ROOT, "data", "vec.json"), "w"))
    print({k: len(v) for k, v in vec.items()})


if __name__ == "__main__":
    main()
