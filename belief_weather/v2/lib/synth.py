"""Synthetic population, 1952-2024 (MODEL, calibrated to DATA).

N agents. Each has a birth year, a death age, a race group (drawn from its cohort's mix in the surveys),
and two slow latent traits that drift as AR(1) processes (yearly persistence RHO):
    F  partisan lean (+ = Republican)
    G  religiosity, correlated with F by rho(y) = the observed within-race party-religiosity correlation
Agent i holds belief b in year y when
    z_ib = -(bF F_i + bG G_i) + s e_ib  <  Phi^-1(share_b(cohort_i, y)) + delta_b,race_i(y) - mean_race delta
where (bF, bG) solve the 2x2 system for the observed within-race correlations of b with party and with
religiosity (de-attenuated by 0.8), and delta is the observed probit gap between the agent's race group
and everyone that year. Cohort-year shares match the surveys by construction; race gaps, partisan and
religious sorting come from the data. Not data: individual continuity between surveys, drift rate,
and the assumption that two latent factors plus race carry all the structure.
"""
import json, os
import numpy as np
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "v2", "data")
N, RHO, SEED = 3000, 0.95, 11
RACES = (1, 2, 3)


def run():
    meta = json.load(open(os.path.join(D, "beliefs.json")))
    years, cohorts = np.array(meta["years"]), np.array(meta["cohorts"])
    z = np.load(os.path.join(D, "surfaces.npz"))
    keys = list(meta["beliefs"])
    rng = np.random.default_rng(SEED)
    birth = rng.integers(cohorts.min(), cohorts.max() + 1, N)
    death = np.clip(rng.normal(78, 11, N), 19, 100)
    ci = birth - cohorts.min()
    rs = z["race_share"][ci]                                   # (N, 3)
    race = np.array([rng.choice(3, p=p / p.sum()) for p in rs]) + 1
    F = rng.normal(0, 1, N); H = rng.normal(0, 1, N); e = rng.normal(0, 1, (len(keys), N))
    s = np.sqrt(1 - RHO ** 2)
    out = {k: np.full((len(years), N), np.nan, np.float32) for k in keys}
    present = np.zeros((len(years), N), np.float32)
    FF = np.zeros((len(years), N), np.float32); GG = np.zeros((len(years), N), np.float32)
    for j, yr in enumerate(years):
        if j:
            F = RHO * F + s * rng.normal(0, 1, N); H = RHO * H + s * rng.normal(0, 1, N)
            e = RHO * e + s * rng.normal(0, 1, (len(keys), N))
        rho = float(z["rhoFG"][j])
        G = rho * F + np.sqrt(1 - rho ** 2) * H
        age = yr - birth
        present[j] = np.clip((age - 17.5) / 1.5, 0, 1) * np.clip((death - age) / 1.5, 0, 1)
        FF[j], GG[j] = F, G
        Sig = np.array([[1, rho], [rho, 1]])
        for b, k in enumerate(keys):
            share = z[f"S_{k}"][ci, j]
            rp, ra = z[f"RP_{k}"][j], z[f"RA_{k}"][j]
            if np.isnan(rp): continue
            r = np.clip(np.array([rp, 0.0 if np.isnan(ra) else ra]) / 0.8, -0.95, 0.95)
            beta = np.linalg.solve(Sig, r)
            expl = float(beta @ Sig @ beta)
            if expl > 0.9: beta *= np.sqrt(0.9 / expl); expl = 0.9
            zz = -(beta[0] * F + beta[1] * G) + np.sqrt(1 - expl) * e[b]
            dl = np.stack([np.nan_to_num(z[f"D_{k}_{g}"][j]) for g in RACES])      # (3,)
            shift = dl[race - 1] - rs @ dl                                       # recentred within cohort
            t = norm.ppf(np.clip(share, 1e-3, 1 - 1e-3)) + shift
            out[k][j] = np.where(np.isnan(share), np.nan, t - zz)
    # checks against the data
    errs = []
    for k in keys:
        for yr, v in meta["beliefs"][k]["share"].items():
            j = int(yr) - years[0]; m = ~np.isnan(out[k][j]) & (present[j] > 0.5)
            if m.sum() > 100: errs.append(abs((out[k][j][m] > 0).mean() - v))
    print(f"shares: mean |err| {100 * np.mean(errs):.1f} pts, max {100 * np.max(errs):.1f} over {len(errs)} belief-years")
    for yr in (1956, 1968, 2016):
        j = yr - years[0]; m = (present[j] > 0.5) & ~np.isnan(out["dem"][j])
        print(f"  {yr} Democratic share of partisans: Black {100 * (out['dem'][j][m & (race == 2)] > 0).mean():.0f}%  "
              f"white {100 * (out['dem'][j][m & (race == 1)] > 0).mean():.0f}%")
    for yr in (1976, 2022):
        j = yr - years[0]; m = present[j] > 0.5
        print(f"  {yr} corr(F, G) in population: {np.corrcoef(FF[j][m], GG[j][m])[0, 1]:+.2f}")
    np.savez_compressed(os.path.join(D, "synth.npz"), present=present, birth=birth, race=race, F=FF, G=GG,
                        keys=np.array(keys), **{f"M_{k}": v for k, v in out.items()})


if __name__ == "__main__":
    run()
