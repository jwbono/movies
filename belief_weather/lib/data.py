"""`build.py data`: download + cache every source, derive the small processed files the scenes read,
print the provenance table.

Raw downloads land in data/raw/ (git-ignored). Processed, committed outputs in data/:
  voteview_house.npz   DW-NOMINATE dim1/dim2 for every House member, Congress 72-119 (1931-2026)
  gss_network.json     per-decade belief network (|r| between 42 GSS items), node layout, ideology ties
  gss_trends.json      yearly item means for the backdrop + same-sex marriage, and cohort decompositions
  seshat.json          social complexity by NGA x century, MG coding (present / known-absent / unknown),
                       logistic fits with unknowns coded as absent vs dropped
  midterms.json        House seat change of the president's party, 1938-2026 (hand-entered, sourced)
  gallup_ssm.json      Gallup same-sex marriage support points cited on screen

Hosts that the build environment could reach are used directly; where the canonical host was blocked
(voteview.com, gss.norc.org, seshat-db.com) a public mirror is used and named in the provenance table.
"""
import json, os, subprocess, sys, urllib.request
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
D = os.path.join(ROOT, "data")

SOURCES = [
    # key, canonical source, what we actually fetched, local path
    ("voteview", "https://voteview.com/static/data/out/members/HSall_members.csv",
     "https://media.githubusercontent.com/media/clarkep/votes-in-congress/HEAD/raw/HSall_members.csv (mirror of the Voteview file, Congress 1-119)",
     "HSall_members.csv"),
    ("gss", "https://gss.norc.org/us/en/gss/get-the-data.html (GSS 1972-2024 cumulative, R2)",
     "https://github.com/kjhealy/gssr (data/gss_all.rda, packaged NORC cumulative file 1972-2024)",
     "gssr"),
    ("seshat_whitehouse", "Seshat Global History Databank export of 10 Jan 2018, as used by Whitehouse et al. 2019",
     "https://github.com/pesavage/moralizing-gods (authors' code + ImpDatRepl.csv)",
     "moralizing-gods"),
    ("seshat_beheim", "Beheim et al. 2021 reanalysis materials",
     "https://github.com/babeheim/moralizing-gods-reanalysis (original exportdat.csv with 'unknown' codes)",
     "moralizing-gods-reanalysis"),
]


def sh(*a):
    subprocess.run(a, check=True)


def fetch():
    os.makedirs(RAW, exist_ok=True)
    p = os.path.join(RAW, "HSall_members.csv")
    if not os.path.exists(p):
        print("  voteview ...")
        urllib.request.urlretrieve("https://media.githubusercontent.com/media/clarkep/votes-in-congress/HEAD/raw/HSall_members.csv", p)
    for repo, name in (("kjhealy/gssr", "gssr"), ("pesavage/moralizing-gods", "moralizing-gods"),
                       ("babeheim/moralizing-gods-reanalysis", "moralizing-gods-reanalysis")):
        if not os.path.exists(os.path.join(RAW, name)):
            print("  clone", repo, "...")
            sh("git", "clone", "-q", "--depth", "1", f"https://github.com/{repo}", os.path.join(RAW, name))
    pq = os.path.join(RAW, "gss_all.parquet")
    if not os.path.exists(pq):
        import pyreadr
        print("  gss rda -> parquet ...")
        pyreadr.read_r(os.path.join(RAW, "gssr", "data", "gss_all.rda"))["gss_all"].to_parquet(pq)


# ----------------------------------------------------------------------------- Voteview
def voteview():
    m = pd.read_csv(os.path.join(RAW, "HSall_members.csv"))
    h = m[(m.chamber == "House") & m.nominate_dim1.notna() & (m.congress >= 72)].copy()
    h = h.drop_duplicates(["congress", "icpsr"])
    out = dict(congress=h.congress.values.astype(np.int16), icpsr=h.icpsr.values.astype(np.int32),
               d1=h.nominate_dim1.values.astype(np.float32), d2=h.nominate_dim2.values.astype(np.float32),
               party=h.party_code.values.astype(np.int16))
    np.savez_compressed(os.path.join(D, "voteview_house.npz"), **out)
    stats = []
    for c, d in h.groupby("congress"):
        Dm, R = d[d.party_code == 100], d[d.party_code == 200]
        ov = int((Dm.nominate_dim1 > R.nominate_dim1.min()).sum() + (R.nominate_dim1 < Dm.nominate_dim1.max()).sum())
        stats.append(dict(congress=int(c), year=1789 + 2 * (int(c) - 1), n=len(d), sd1=round(float(d.nominate_dim1.std()), 3),
                          sd2=round(float(d.nominate_dim2.std()), 3), overlap=ov))
    json.dump(stats, open(os.path.join(D, "voteview_stats.json"), "w"), indent=0)
    s = {x["congress"]: x for x in stats}
    print(f"  voteview: {len(h)} member-Congresses; dim-2 SD {s[80]['sd2']} (1947) -> {s[119]['sd2']} (2025); "
          f"party overlap on dim 1: {s[80]['overlap']} (1947) -> {s[119]['overlap']} (2025)")


# ----------------------------------------------------------------------------- GSS
NET_ITEMS = {  # item: (short label, domain)
    "polviews": ("ideology", "politics"), "partyid": ("party", "politics"),
    "natfare": ("welfare $", "spending"), "natenvir": ("environment $", "spending"), "natheal": ("health $", "spending"),
    "natcity": ("cities $", "spending"), "nateduc": ("education $", "spending"), "natarms": ("military $", "spending"),
    "natrace": ("Black Americans $", "spending"), "natcrime": ("crime $", "spending"), "natdrug": ("drug rehab $", "spending"),
    "abany": ("abortion, any", "sex & family"), "abnomore": ("abortion, no more kids", "sex & family"),
    "homosex": ("same-sex relations", "sex & family"), "premarsx": ("premarital sex", "sex & family"),
    "xmarsex": ("extramarital sex", "sex & family"), "divlaw": ("divorce law", "sex & family"), "pornlaw": ("porn law", "sex & family"),
    "grass": ("marijuana", "law & order"), "cappun": ("death penalty", "law & order"), "gunlaw": ("gun permits", "law & order"),
    "courts": ("courts harsh", "law & order"), "fepol": ("women in politics", "gender"),
    "prayer": ("school prayer", "religion"), "attend": ("church attendance", "religion"), "postlife": ("afterlife", "religion"),
    "spkcom": ("speech: communist", "civil liberties"), "spkath": ("speech: atheist", "civil liberties"),
    "spkrac": ("speech: racist", "civil liberties"), "colath": ("teach: atheist", "civil liberties"),
    "libath": ("library: atheist book", "civil liberties"), "trust": ("trust people", "trust"), "fair": ("people fair", "trust"),
    "helpful": ("people helpful", "trust"), "confed": ("conf. federal govt", "confidence"), "conpress": ("conf. press", "confidence"),
    "conjudge": ("conf. Supreme Court", "confidence"), "conbus": ("conf. business", "confidence"),
    "conclerg": ("conf. religion", "confidence"), "conlabor": ("conf. labor", "confidence"),
    "letdie1": ("euthanasia", "life & death"), "suicide1": ("suicide if incurable", "life & death"),
}


def gss_network(v):
    items = list(NET_ITEMS)
    v = v.copy(); v["dec"] = (v.year // 10 * 10).astype(int)
    decs = sorted(v.dec.unique())
    out = dict(items=[dict(id=k, label=NET_ITEMS[k][0], domain=NET_ITEMS[k][1]) for k in items], decades=[])
    for d in decs:
        g = v[v.dec == d]
        C = g[items].corr(min_periods=150).values.copy()
        np.fill_diagonal(C, 0)
        C = np.nan_to_num(C)
        pol = g[items].corrwith(g.polviews).values  # + = more conservative
        A = np.abs(C)
        stats = dict(mean_abs_r=round(float(A[np.triu_indices(len(items), 1)].mean()), 4),
                     share_r_gt_02=round(float((A[np.triu_indices(len(items), 1)] > 0.2).mean()), 4),
                     n_tied_to_ideology=int((np.abs(pol[2:]) > 0.15).sum()),
                     mean_abs_r_ideology=round(float(np.abs(pol[2:]).mean()), 4))
        out["decades"].append(dict(decade=int(d), n=int(len(g)), r=np.round(C, 3).tolist(), pol=np.round(pol, 3).tolist(), **stats))
    # force-directed layout per decade, warm-started from the previous decade so the motion is continuous
    rng = np.random.default_rng(7)
    pos = rng.normal(0, 1, (len(items), 2))
    for dd in out["decades"]:
        pos = force_layout(np.abs(np.array(dd["r"])), pos)
        dd["xy"] = np.round(pos, 4).tolist()
    json.dump(out, open(os.path.join(D, "gss_network.json"), "w"))
    for dd in out["decades"]:
        print(f"  gss net {dd['decade']}s: n={dd['n']}, mean|r|={dd['mean_abs_r']:.3f}, items with |r|>.15 to ideology: {dd['n_tied_to_ideology']}/40")


def force_layout(A, pos, iters=600):
    """Fruchterman-Reingold-ish: springs on |r| above a floor, global repulsion, gentle centering.
    Deterministic (no randomness after the seed layout)."""
    n = len(A)
    Wt = np.where(A > 0.08, A, 0.0)
    pos = pos.copy()
    for it in range(iters):
        dlt = pos[:, None, :] - pos[None, :, :]
        dist = np.sqrt((dlt ** 2).sum(-1)) + 1e-6
        rep = (dlt / dist[..., None] ** 2 * 0.012).sum(1)
        att = -(dlt * (Wt * dist)[..., None] * 1.6).sum(1)
        cen = -pos * 0.02
        step = 0.08 * (1 - it / iters) + 0.005
        f = rep + att + cen
        L = np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
        pos += f / L * np.minimum(L, step)
    pos -= pos.mean(0)
    return pos / (np.abs(pos).max() + 1e-9)


def firebaugh(v, y):
    d = v.dropna(subset=[y, "cohort"]); d = d[d.cohort < 2010]
    X = np.c_[np.ones(len(d)), d.year, d.cohort]; W = d.w.values
    b = np.linalg.lstsq(X * np.sqrt(W)[:, None], d[y].values * np.sqrt(W), rcond=None)[0]
    y0, y1 = d.year.min(), d.year.max()
    s0, s1 = d.year == y0, d.year == y1
    c0, c1 = np.average(d.cohort[s0], weights=W[s0]), np.average(d.cohort[s1], weights=W[s1])
    m0, m1 = np.average(d[y][s0], weights=W[s0]), np.average(d[y][s1], weights=W[s1])
    within, repl = b[1] * (y1 - y0), b[2] * (c1 - c0)
    return dict(y0=int(y0), y1=int(y1), m0=round(float(m0), 3), m1=round(float(m1), 3), within=round(float(within), 3),
                replacement=round(float(repl), 3), share_within=round(float(within / (within + repl)), 3))


def gss_trends(v):
    v = v.copy()
    v["w"] = v.wtssps.fillna(1.0)
    # same-sex marriage: NORC split MARHOMO across MARSAME (1988, 2004, 2021+) and MARSAME1 (2006-2018)
    ssm = v.marsame.fillna(v.marsame1)
    v["y_ssm"] = np.where(ssm.notna(), (ssm <= 2).astype(float), np.nan)        # strongly agree / agree
    v["y_prem"] = np.where(v.premarsx.isin([1, 2, 3, 4]), (v.premarsx == 4).astype(float), np.nan)  # not wrong at all
    series = {}
    def ys(col):
        g = v.dropna(subset=[col])
        return {int(k): round(float(np.average(x[col], weights=x.w)), 4) for k, x in g.groupby("year") if len(x) > 200}
    series["ssm"] = ys("y_ssm"); series["premarsx"] = ys("y_prem")
    # backdrop: every network item, as share giving the most common 'liberal-direction' top answer, normalized
    back = {}
    for k in NET_ITEMS:
        if k in ("polviews", "partyid"): continue
        g = v.dropna(subset=[k])
        m = g.groupby("year").apply(lambda x: np.average(x[k], weights=x.w))
        m = m[g.groupby("year").size() > 200]
        lo, hi = g[k].min(), g[k].max()
        back[k] = {int(a): round(float((b - lo) / (hi - lo)), 4) for a, b in m.items()}
    # cross-item 'speed': largest change in share/points per year on a common 0-1 scale
    dec = dict(ssm=firebaugh(v, "y_ssm"), premarsx=firebaugh(v, "y_prem"))
    json.dump(dict(series=series, backdrop=back, decomposition=dec), open(os.path.join(D, "gss_trends.json"), "w"))
    for k, x in dec.items():
        print(f"  gss {k}: {x['y0']}-{x['y1']} {x['m0']:.2f}->{x['m1']:.2f}; within-cohort {x['within']:+.2f}, replacement {x['replacement']:+.2f} ({x['share_within']:.0%} within)")


# ----------------------------------------------------------------------------- Seshat
def seshat():
    from sklearn.linear_model import LogisticRegression
    i = pd.read_csv(os.path.join(RAW, "moralizing-gods", "ImpDatRepl.csv"))
    cols = ["PolPop", "PolTerr", "CapPop", "levels", "government", "infrastr", "writing", "texts", "money"]
    sc = []
    for k, g in i.groupby("irep"):   # Whitehouse et al.: PC1 of 9 complexity variables, averaged over 20 imputations
        X = g[cols].values; X = (X - X.mean(0)) / X.std(0)
        _, _, vt = np.linalg.svd(X, full_matrices=False); pc = X @ vt[0]
        if np.corrcoef(pc, g.PolPop)[0, 1] < 0: pc = -pc
        sc.append(pc)
    r = i[i.irep == 1].copy()
    r["SC"] = np.mean(sc, 0); r["SC"] = (r.SC - r.SC.min()) / (r.SC.max() - r.SC.min())
    e = pd.read_csv(os.path.join(RAW, "moralizing-gods-reanalysis", "data", "exportdat.csv"), encoding="latin1")
    mvars = ["High Gods (creator gods)", "supernatural enforcement of human reciprocity",
             "supernatural enforcement of in-group loyalty", "supernatural enforcement of fairness"]
    m = e[e.Variable.isin(mvars)]
    def code(g):
        s = g["Value From"].astype(str).str.lower()
        if s.str.contains("present").any(): return 1.0
        if s.str.contains("absent").any(): return 0.0
        return np.nan
    known = m.groupby(["NGA", "Polity"]).apply(code).rename("known").reset_index()
    r = r.merge(known, left_on=["NGA", "PolID"], right_on=["NGA", "Polity"], how="left")
    # status used on screen: 1 present, 0 known absent, -1 coded 0 in the analysis but 'unknown' in the source
    r["status"] = np.where(r.MoralisingGods == 1, 1, np.where(r.known == 0, 0, -1))
    xs = np.linspace(0, 1, 101)
    def fit(d):
        lr = LogisticRegression(C=1e6).fit(d[["SC"]].values, d.MoralisingGods.values)
        return lr.predict_proba(xs[:, None])[:, 1]
    p_orig = fit(r); p_rev = fit(r[r.status != -1])
    ngas = r.groupby("NGA").Time.min().sort_values().index.tolist()
    zeros = int((r.MoralisingGods == 0).sum()); unk = int((r.status == -1).sum())
    out = dict(ngas=ngas, rows=[dict(nga=a, t=int(b), sc=round(float(c), 4), s=int(d)) for a, b, c, d in
                                 zip(r.NGA, r.Time, r.SC, r.status)],
               xs=xs.round(3).tolist(), p_orig=p_orig.round(4).tolist(), p_rev=p_rev.round(4).tolist(),
               n=len(r), n_zero=zeros, n_unknown_as_zero=unk)
    json.dump(out, open(os.path.join(D, "seshat.json"), "w"))
    print(f"  seshat: {len(r)} NGA-centuries in {r.NGA.nunique()} NGAs; {zeros} coded 'absent', of which {unk} are 'unknown' in the source; "
          f"P(MG | SC=0.3): {p_orig[30]:.2f} (unknown->absent) vs {p_rev[30]:.2f} (unknowns dropped)")


# ----------------------------------------------------------------------------- hand-entered tables
MIDTERMS = [  # year, president's party, House seat change (Brookings Vital Statistics on Congress, Table 2-4)
    (1938, "D", -72), (1942, "D", -45), (1946, "D", -55), (1950, "D", -29), (1954, "R", -18), (1958, "R", -48),
    (1962, "D", -4), (1966, "D", -47), (1970, "R", -12), (1974, "R", -48), (1978, "D", -15), (1982, "R", -26),
    (1986, "R", -5), (1990, "R", -8), (1994, "D", -52), (1998, "D", 5), (2002, "R", 8), (2006, "R", -30),
    (2010, "D", -63), (2014, "D", -13), (2018, "R", -40), (2022, "D", -9),
    (2026, "R", -45),   # provisional: AP count Nov 30 2026 (R 173, D 259), two races uncalled; net D gain "at least 45"
]


def tables():
    json.dump(dict(rows=[dict(year=a, party=b, change=c) for a, b, c in MIDTERMS],
                   note="1938-2022: Brookings Vital Statistics on Congress Table 2-4 (sources differ by 1-2 seats in some years); "
                        "2026 provisional (AP, Nov 30 2026)."), open(os.path.join(D, "midterms.json"), "w"), indent=1)
    json.dump(dict(points=[dict(year=1996, pct=27), dict(year=2022, pct=71), dict(year=2023, pct=71),
                           dict(year=2025, pct=69), dict(year=2026, pct=65)],
                   note="Gallup Values and Beliefs; see FACTS.md G1-G3"), open(os.path.join(D, "gallup_ssm.json"), "w"), indent=1)


def run():
    fetch()
    voteview()
    cols = ["year", "cohort", "wtssps", "marsame", "marsame1"] + list(NET_ITEMS)
    v = pd.read_parquet(os.path.join(RAW, "gss_all.parquet"), columns=cols)
    gss_network(v)
    gss_trends(v)
    seshat()
    tables()
    print("\nPROVENANCE")
    print(f"{'source':20s} {'canonical':60s} fetched-from")
    for k, canon, got, _ in SOURCES:
        print(f"{k:20s} {canon[:60]:60s} {got}")
    print(f"{'midterms':20s} {'Brookings Vital Statistics on Congress, Table 2-4':60s} hand-entered (brookings.edu blocked), see FACTS.md")
    print(f"{'gallup':20s} {'news.gallup.com same-sex marriage trend':60s} hand-entered from Gallup releases, see FACTS.md")


if __name__ == "__main__":
    run()
