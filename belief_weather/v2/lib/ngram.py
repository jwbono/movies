"""Aggregate the filtered Ngram 1-grams: case variants summed, per million words in print, 1800-2019.
Also volumes per year (from totalcounts) for the evidence ladder."""
import glob, json, os
import numpy as np
from .ngram_fetch import WORDS, OUT as RAW

Y0, Y1 = 1800, 2019


def run():
    yrs = np.arange(Y0, Y1 + 1)
    tot = np.zeros(len(yrs)); vols = np.zeros(len(yrs))
    for f in open(os.path.join(RAW, "totalcounts.txt")).read().split("\t"):
        p = f.strip().split(",")
        if len(p) == 4 and Y0 <= int(p[0]) <= Y1:
            tot[int(p[0]) - Y0] = int(p[1]); vols[int(p[0]) - Y0] = int(p[3])
    cnt = {w: np.zeros(len(yrs)) for w in WORDS}
    variants = {w: [] for w in WORDS}
    for fn in glob.glob(os.path.join(RAW, "[0-9]*.tsv")):
        for line in open(fn, encoding="utf-8", errors="replace"):
            parts = line.rstrip("\n").split("\t")
            w = parts[0].lower()
            if w not in cnt: continue
            variants[w].append(parts[0])
            for rec in parts[1:]:
                y, m, _ = rec.split(",")
                y = int(y)
                if Y0 <= y <= Y1: cnt[w][y - Y0] += int(m)
    pm = {w: (1e6 * cnt[w] / np.maximum(tot, 1)).round(4).tolist() for w in WORDS}
    missing = [w for w in WORDS if not variants[w]]
    json.dump(dict(years=yrs.tolist(), per_million=pm, volumes=vols.astype(int).tolist(), tokens=tot.astype(int).tolist(),
                   missing=missing), open(os.path.join(os.path.dirname(RAW), "ngram.json"), "w"))
    return yrs, pm, vols, missing


if __name__ == "__main__":
    yrs, pm, vols, missing = run()
    print("missing:", missing)
    print("volumes 1800/1850/1900/1950/2000/2019:", [int(vols[y - Y0]) for y in (1800, 1850, 1900, 1950, 2000, 2019)])
    for w, v in sorted(pm.items()):
        v = np.array(v)
        sm = lambda y: v[max(0, y - 2 - Y0):y + 3 - Y0].mean()
        print(f"{w:12s}", " ".join(f"{sm(y):8.1f}" for y in (1810, 1850, 1865, 1900, 1940, 1970, 2000, 2017)))
