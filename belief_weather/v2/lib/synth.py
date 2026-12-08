"""Synthetic population, 1952-2024 (MODEL, calibrated to DATA).

N agents, each with a birth year, a death age, a slow partisan trait f and one private trait per belief.
Traits drift as AR(1) processes (yearly persistence RHO). Each year, agent i holds belief b when
    z_ib = -lam_b(y) f_i + sqrt(1 - lam_b(y)^2) e_ib  <  Phi^-1( share_b(cohort_i, y) )
so every cohort's share in every year matches the survey estimate by construction. lam_b(y) is the
belief's observed correlation with party ID that year (de-attenuated), so partisan sorting is driven by
data, not drawn. What the model adds, and what is NOT data: the continuity of individuals between
surveys, how fast they drift (RHO), and a single partisan factor as the only link between beliefs.
"""
import json, os
import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "v2", "data")
N, RHO, SEED = 3000, 0.95, 11
Y_MEASURES = ["care", "trust", "confed"]   # y-axis: 'trust' where asked, else 'care', else 'confed'


def run():
    meta = json.load(open(os.path.join(D, "beliefs.json")))
    years, cohorts = np.array(meta["years"]), np.array(meta["cohorts"])
    z = np.load(os.path.join(D, "surfaces.npz"))
    keys = list(meta["beliefs"])
    rng = np.random.default_rng(SEED)
    # birth years: weight cohorts by how many adults of that cohort are alive over the period (flat births,
    # a simple proxy) -> uniform over 1870..2006; death age ~ N(78, 11), at least 19
    birth = rng.integers(cohorts.min(), cohorts.max() + 1, N)
    death = np.clip(rng.normal(78, 11, N), 19, 100)
    ci = birth - cohorts.min()
    f = rng.normal(0, 1, N); e = rng.normal(0, 1, (len(keys), N))
    s = np.sqrt(1 - RHO ** 2)
    out = {k: np.full((len(years), N), np.nan, np.float32) for k in keys}
    present = np.zeros((len(years), N), np.float32)
    F = np.zeros((len(years), N), np.float32)
    for j, yr in enumerate(years):
        if j:
            f = RHO * f + s * rng.normal(0, 1, N)
            e = RHO * e + s * rng.normal(0, 1, (len(keys), N))
        age = yr - birth
        present[j] = np.clip((age - 17.5) / 1.5, 0, 1) * np.clip((death - age) / 1.5, 0, 1)
        F[j] = f
        for b, k in enumerate(keys):
            share = z[f"S_{k}"][ci, j]
            r = z[f"L_{k}"][j]
            if np.isnan(r): continue
            lam = float(np.clip(r / 0.8, -0.95, 0.95))        # point-biserial -> latent (approx.)
            zz = -lam * f + np.sqrt(1 - lam ** 2) * e[b]
            t = norm.ppf(np.clip(share, 1e-3, 1 - 1e-3))
            out[k][j] = np.where(np.isnan(share), np.nan, t - zz)   # margin: > 0 holds the belief
    # check: simulated share vs survey share, population-wide
    errs = []
    for k in keys:
        for yr, v in meta["beliefs"][k]["share"].items():
            j = int(yr) - years[0]
            m = ~np.isnan(out[k][j]) & (present[j] > 0.5)
            if m.sum() > 100: errs.append(abs((out[k][j][m] > 0).mean() - v))
    print(f"simulated vs survey share: mean |err| {100 * np.mean(errs):.1f} pts, max {100 * np.max(errs):.1f} pts over {len(errs)} belief-years")
    np.savez_compressed(os.path.join(D, "synth.npz"), present=present, birth=birth, F=F, keys=np.array(keys),
                        **{f"M_{k}": v for k, v in out.items()})


if __name__ == "__main__":
    run()
