"""Act IV data layer: US beliefs 1952-2024 from ANES (1948-2016) and GSS (1972-2024).

Every belief is a yes/no proposition; values are weighted shares agreeing. Outputs (v2/data/):
  beliefs.json   per belief: label, kind, source, question text, yearly share, survey years
  surfaces.npz   per belief: share by birth cohort x year (kernel-smoothed within survey year,
                 interpolated between survey years, NaN outside the observed span), and the
                 belief's yearly correlation with party ID (its 'loading' on the partisan axis)
  dust.npz       a sample of real respondents per survey year, as quantiles, for the faint layer
No splicing: each belief comes from one survey. Where the survey stops, the belief stops.
"""
import json, os
import numpy as np, pandas as pd, pyreadr
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "v2", "data")
YEARS = np.arange(1952, 2025)
COHORTS = np.arange(1870, 2007)

# id: (label, kind, source, column, yes-values, valid-values, question)
BELIEFS = {
 "dem":      ("Democrat (of partisans)", "identity", "ANES", "VCF0301", {1, 2, 3}, {1, 2, 3, 5, 6, 7}, "Party identification, leaners included; independents excluded"),
 "dem_g":    ("Democrat (of partisans)", "identity", "GSS", "partyid", {0, 1, 2}, {0, 1, 2, 4, 5, 6}, "Party identification, leaners included; independents excluded"),
 "attend":   ("Attends services weekly+", "identity", "GSS", "attend", {7, 8}, set(range(9)), "How often do you attend religious services?"),
 "trust":    ("Trusts govt most of the time", "trust", "ANES", "VCF0604", {3, 4}, {1, 2, 3, 4}, "How much of the time can you trust the government in Washington to do what is right?"),
 "care":     ("Officials care what I think", "trust", "ANES", "VCF0609", {2}, {1, 2, 3}, "Public officials don't care much what people like me think (disagree)"),
 "confed":   ("Great confidence in federal govt", "trust", "GSS", "confed", {1}, {1, 2, 3}, "Confidence in the people running the executive branch"),
 "isol":     ("Better off staying home", "world", "ANES", "VCF0823", {1}, {1, 2}, "This country would be better off if we just stayed home"),
 "schools":  ("Govt should ensure school integration", "race", "ANES", "VCF0816", {1}, {1, 2}, "Should the government see to it that white and Black children go to the same schools?"),
 "natarms":  ("Too little spent on defense", "policy", "GSS", "natarms", {1}, {1, 2, 3}, "Are we spending too much, too little, or about the right amount on the military?"),
 "natfare":  ("Too little spent on welfare", "policy", "GSS", "natfare", {1}, {1, 2, 3}, "... on welfare?"),
 "natrace":  ("Too little spent on Black Americans", "policy", "GSS", "natrace", {1}, {1, 2, 3}, "... on improving the conditions of Black Americans?"),
 "homosex":  ("Same-sex relations not wrong", "moral", "GSS", "homosex", {4}, {1, 2, 3, 4}, "Sexual relations between two adults of the same sex are ... not wrong at all"),
 "grass":    ("Marijuana should be legal", "moral", "GSS", "grass", {1}, {1, 2}, "Do you think the use of marijuana should be made legal?"),
 "abany":    ("Abortion for any reason", "moral", "GSS", "abany", {1}, {1, 2}, "Legal abortion if the woman wants it for any reason"),
 "cappun":   ("Favor death penalty", "moral", "GSS", "cappun", {1}, {1, 2}, "Do you favor or oppose the death penalty for murder?"),
}
PARTY = {"ANES": ("VCF0301", lambda v: (v - 4) / 3),       # -1 strong Dem .. +1 strong Rep
         "GSS": ("partyid", lambda v: (v - 3) / 3)}


def load():
    a = list(pyreadr.read_r(os.path.join(RAW, "anes", "timeseries_cum.rda")).values())[0]
    an = pd.DataFrame({"year": pd.to_numeric(a.VCF0004, errors="coerce"),
                       "age": pd.to_numeric(a.VCF0101, errors="coerce"),
                       "w": pd.to_numeric(a.VCF0009z, errors="coerce").fillna(1.0)})
    for b in BELIEFS.values():
        if b[2] == "ANES": an[b[3]] = pd.to_numeric(a[b[3]], errors="coerce")
    an["cohort"] = an.year - an.age
    an["race"] = pd.to_numeric(a.VCF0106, errors="coerce")                    # 1 white, 2 Black, 3 other (3 from 1972)
    rel = pd.to_numeric(a.VCF0130, errors="coerce")                          # 1 weekly .. 5 never, 7 no religion
    an["relig"] = rel.map({1: 4, 2: 3, 3: 2, 4: 1, 5: 0, 7: 0})               # 1970-2016
    gcols = ["year", "cohort", "age", "wtssps", "wtssall", "race", "attend"] + [b[3] for b in BELIEFS.values() if b[2] == "GSS"]
    g = pd.read_parquet(os.path.join(RAW, "gss_all.parquet"), columns=[c for c in dict.fromkeys(gcols)])
    g["w"] = g.wtssps.fillna(g.wtssall).fillna(1.0)
    g.loc[g.cohort > 2010, "cohort"] = np.nan
    g["relig"] = g["attend"]                                                  # 0 never .. 8 more than weekly
    return {"ANES": an, "GSS": g}


def series(df, col, yes, valid):
    d = df[df[col].isin(valid)]
    d = d.assign(y=d[col].isin(yes).astype(float))
    s = d.groupby("year").apply(lambda x: np.average(x.y, weights=x.w), include_groups=False)
    n = d.groupby("year").size()
    return {int(k): round(float(v), 4) for k, v in s.items() if n[k] >= 200}, d, {int(k): int(v) for k, v in n.items() if v >= 200}


def surface(d, yrs):
    """share by cohort x survey year: Gaussian kernel over cohort (bw 6 y), within year."""
    S = np.full((len(COHORTS), len(yrs)), np.nan)
    for j, yr in enumerate(yrs):
        x = d[(d.year == yr) & d.cohort.notna()]
        if len(x) < 200: continue
        k = np.exp(-0.5 * ((COHORTS[:, None] - x.cohort.values[None]) / 6.0) ** 2) * x.w.values[None]
        num, den = k @ x.y.values, k.sum(1)
        alive = (yr - COHORTS >= 18) & (yr - COHORTS <= 89)
        S[:, j] = np.where(alive & (den > 3), num / np.maximum(den, 1e-9), np.nan)
    return S


def interp_years(S, yrs):
    out = np.full((S.shape[0], len(YEARS)), np.nan)
    for i in range(S.shape[0]):
        ok = ~np.isnan(S[i])
        if ok.sum() < 2: continue
        ys, vs = np.array(yrs)[ok], S[i, ok]
        m = (YEARS >= ys.min()) & (YEARS <= ys.max())
        out[i, m] = np.interp(YEARS[m], ys, vs)
    return out


def loading(df, d, src, col):
    """correlation of the belief (0/1) with party ID (-1 Dem .. +1 Rep), per survey year, smoothed."""
    pc, f = PARTY[src]
    x = df.loc[d.index]
    p = pd.to_numeric(x[pc], errors="coerce")
    ok = p.isin(range(0, 8)) if src == "GSS" else p.isin(range(1, 8))
    if src == "GSS": ok &= p != 7
    z = pd.DataFrame({"year": x.year, "y": d.y, "p": f(p)})[ok]
    r = z.groupby("year").apply(lambda q: np.corrcoef(q.y, q.p)[0, 1] if len(q) > 200 else np.nan, include_groups=False).dropna()
    yrs, vals = r.index.values.astype(int), r.values
    sm = np.array([np.average(vals, weights=np.exp(-0.5 * ((yrs - y) / 4.0) ** 2)) for y in yrs])
    full = np.full(len(YEARS), np.nan)
    m = (YEARS >= yrs.min()) & (YEARS <= yrs.max())
    full[m] = np.interp(YEARS[m], yrs, sm)
    return full, {int(a): round(float(b), 3) for a, b in zip(yrs, vals)}


RACES = (1, 2, 3)


def _smooth_years(yrs, vals, bw=4.0, hold=False):
    yrs, vals = np.asarray(yrs, float), np.asarray(vals, float)
    ok = ~np.isnan(vals); yrs, vals = yrs[ok], vals[ok]
    full = np.full(len(YEARS), np.nan)
    if len(yrs) < 2: return full
    sm = np.array([np.average(vals, weights=np.exp(-0.5 * ((yrs - y) / bw) ** 2)) for y in yrs])
    m = (YEARS >= yrs.min()) & (YEARS <= yrs.max())
    full[m] = np.interp(YEARS[m], yrs, sm)
    if hold:                                      # hold the first/last value outside the observed span
        full[YEARS < yrs.min()] = sm[0]; full[YEARS > yrs.max()] = sm[-1]
    return full


def factors(df, d, src):
    """race shifts (probit, per group) and within-race correlations with party and religiosity."""
    pc, f = PARTY[src]
    x = df.loc[d.index]
    p = pd.to_numeric(x[pc], errors="coerce")
    p = p.where(p.isin(range(1, 8)) if src == "ANES" else p.isin(range(0, 7)))
    z = pd.DataFrame({"year": x.year, "y": d.y, "w": x.w, "race": x.race, "p": f(p), "a": x.relig})
    shifts = {g: [] for g in RACES}; rp, ra, yrs = [], [], []
    for yr, q in z.groupby("year"):
        if len(q) < 200: continue
        yrs.append(yr)
        pall = np.clip(np.average(q.y, weights=q.w), 1e-3, 1 - 1e-3)
        for g in RACES:
            qg = q[q.race == g]
            shifts[g].append(norm.ppf(np.clip(np.average(qg.y, weights=qg.w), 1e-3, 1 - 1e-3)) - norm.ppf(pall) if len(qg) >= 60 else np.nan)
        # within-race: demean by race group
        def wr(col):
            qq = q.dropna(subset=[col, "race"])
            if len(qq) < 200 or qq[col].std() == 0: return np.nan
            yy = qq.y - qq.groupby("race").y.transform("mean"); cc = qq[col] - qq.groupby("race")[col].transform("mean")
            return float(np.corrcoef(yy, cc)[0, 1])
        rp.append(wr("p")); ra.append(wr("a"))
    return ({g: _smooth_years(yrs, shifts[g], bw=1.5, hold=True) for g in RACES},
            _smooth_years(yrs, rp, hold=True), _smooth_years(yrs, ra, hold=True))


def rho_fg(dfs):
    """within-race correlation of party (+Rep) with religiosity, by year: the 'God gap'."""
    out = {}
    for src, df in dfs.items():
        pc, f = PARTY[src]
        p = pd.to_numeric(df[pc], errors="coerce")
        p = p.where(p.isin(range(1, 8)) if src == "ANES" else p.isin(range(0, 7)))
        z = pd.DataFrame({"year": df.year, "p": f(p), "a": df.relig, "race": df.race}).dropna()
        for yr, q in z.groupby("year"):
            if len(q) < 300: continue
            pp = q.p - q.groupby("race").p.transform("mean"); aa = q.a - q.groupby("race").a.transform("mean")
            out.setdefault(int(yr), []).append(float(np.corrcoef(pp, aa)[0, 1]))
    yrs = sorted(out)
    return _smooth_years(yrs, [np.mean(out[y]) for y in yrs], hold=True), {y: round(float(np.mean(out[y])), 3) for y in yrs}


def race_shares(dfs):
    """share of each race group by birth cohort (pooled surveys, weighted), smoothed over cohorts."""
    z = pd.concat([d[["cohort", "race", "w"]] for d in dfs.values()]).dropna()
    out = np.zeros((len(COHORTS), 3))
    for i, c in enumerate(COHORTS):
        k = np.exp(-0.5 * ((z.cohort.values - c) / 4.0) ** 2) * z.w.values
        for j, g in enumerate(RACES): out[i, j] = (k * (z.race.values == g)).sum()
        out[i] /= max(out[i].sum(), 1e-9)
    return out


def dust(dfs):
    """real respondents per survey year as quantile positions: party (x), and trust-type answer (y)."""
    rng = np.random.default_rng(4)
    rows = []
    for src, df in dfs.items():
        pc, f = PARTY[src]
        for yr, x in df.groupby("year"):
            p = pd.to_numeric(x[pc], errors="coerce")
            ok = p.isin(range(1, 8)) if src == "ANES" else (p.isin(range(0, 7)))
            x = x[ok]; p = p[ok]
            if len(x) < 200: continue
            # quantile midpoint of each respondent's party category within that year
            vc = p.value_counts(normalize=True).sort_index(); cdf = vc.cumsum()
            mid = {k: cdf[k] - vc[k] / 2 for k in vc.index}
            q = p.map(mid).values
            take = rng.choice(len(x), min(600, len(x)), replace=False)
            for i in take:
                rows.append((int(yr), 0 if src == "ANES" else 1, float(q[i]), float(x.cohort.iloc[i]) if pd.notna(x.cohort.iloc[i]) else np.nan))
    a = np.array(rows, dtype=np.float32)
    return a


def run():
    dfs = load()
    meta, surf, load_, loads_raw, extra = {}, {}, {}, {}, {}
    for k, (lab, kind, src, col, yes, valid, q) in BELIEFS.items():
        s, d, nn = series(dfs[src], col, set(yes), set(valid))
        yrs = sorted(s)
        S = interp_years(surface(d, yrs), yrs)
        L, lr = loading(dfs[src], d, src, col)
        sh_, RP, RA = factors(dfs[src], d, src)
        for g in RACES: extra[f"D_{k}_{g}"] = sh_[g].astype(np.float32)
        extra[f"RP_{k}"] = RP.astype(np.float32); extra[f"RA_{k}"] = RA.astype(np.float32)
        meta[k] = dict(label=lab, kind=kind, source=src, column=col, question=q, share=s, n=nn, years=yrs, party_r=lr)
        surf[k] = S.astype(np.float32); load_[k] = L.astype(np.float32)
        print(f"{k:9s} {src} {yrs[0]}-{yrs[-1]} ({len(yrs)} surveys)  first {100*s[yrs[0]]:.0f}%  last {100*s[yrs[-1]]:.0f}%  "
              f"r(party) {next(iter(lr.values()), float('nan')):+.2f} -> {list(lr.values())[-1]:+.2f}")
    os.makedirs(OUT, exist_ok=True)
    rho, rho_raw = rho_fg(dfs)
    print("God gap, within-race corr(party +Rep, religiosity):", {y: v for y, v in rho_raw.items() if y % 8 == 0 or y in (1970, 1972, 2024)})
    meta_extra = dict(rho_fg=rho_raw)
    json.dump(dict(years=YEARS.tolist(), cohorts=COHORTS.tolist(), beliefs=meta, **meta_extra), open(os.path.join(OUT, "beliefs.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "surfaces.npz"), **{f"S_{k}": v for k, v in surf.items()}, **{f"L_{k}": v for k, v in load_.items()},
                        **extra, rhoFG=rho.astype(np.float32), race_share=race_shares(dfs).astype(np.float32))
    np.save(os.path.join(OUT, "dust.npy"), dust(dfs))


if __name__ == "__main__":
    run()
