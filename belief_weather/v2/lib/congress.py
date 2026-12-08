"""Every member of Congress 1789-2025 (House + Senate) in DW-NOMINATE space, plus per-Congress stats.
Source: Voteview HSall_members.csv (data/raw). Writes v2/data/congress.npz + congress.json."""
import json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "v2", "data")
PARTY = {5000: "Pro-Administration", 4000: "Anti-Administration", 1: "Federalist", 13: "Democratic-Republican",
         555: "Jacksonian", 22: "Adams", 26: "Anti-Masonic", 29: "Whig", 44: "Nullifier", 100: "Democrat", 200: "Republican",
         310: "American", 340: "Populist", 537: "Farmer-Labor", 328: "Independent", 1060: "Silver"}


def run():
    d = pd.read_csv(os.path.join(ROOT, "data", "raw", "HSall_members.csv"),
                    usecols=["congress", "chamber", "icpsr", "party_code", "nominate_dim1", "nominate_dim2"])
    d = d[d.chamber != "President"].dropna(subset=["nominate_dim1", "nominate_dim2"])
    d["year"] = 1789 + 2 * (d.congress - 1)
    stats = []
    for c, g in d.groupby("congress"):
        top = g.party_code.value_counts().index[:2].tolist()
        m = {p: g[g.party_code == p].nominate_dim1 for p in top}
        L, R = sorted(top, key=lambda p: m[p].mean())
        # overlap: members of the right party left of the left party's rightmost member, and vice versa
        ov = int((m[R] < m[L].max()).sum() + (m[L] > m[R].min()).sum())
        stats.append(dict(congress=int(c), year=int(1789 + 2 * (c - 1)), n=int(len(g)),
                          left=PARTY.get(int(L), str(int(L))), right=PARTY.get(int(R), str(int(R))),
                          mL=float(m[L].mean()), mR=float(m[R].mean()), gap=float(m[R].mean() - m[L].mean()),
                          overlap=ov, d2sd=float(g.nominate_dim2.std()), d1sd=float(g.nominate_dim1.std())))
    # side: -1 member of the left major party, +1 right major party, 0 other
    side = np.zeros(len(d))
    lut = {(s["congress"], k): v for s in stats for k, v in ()} 
    sl = {s["congress"]: s for s in stats}
    inv = {v: k for k, v in PARTY.items()}
    for i, (c, p) in enumerate(zip(d.congress.values, d.party_code.values)):
        s = sl[c]; nm = PARTY.get(int(p), str(int(p)))
        side[i] = -1 if nm == s["left"] else (1 if nm == s["right"] else 0)
    np.savez_compressed(os.path.join(OUT, "congress.npz"), year=d.year.values.astype(np.int16),
                        congress=d.congress.values.astype(np.int16), icpsr=d.icpsr.values.astype(np.int32),
                        d1=d.nominate_dim1.values.astype(np.float32), d2=d.nominate_dim2.values.astype(np.float32),
                        side=side.astype(np.int8), senate=(d.chamber == "Senate").values)
    json.dump(stats, open(os.path.join(OUT, "congress.json"), "w"))
    return stats


if __name__ == "__main__":
    st = run()
    for s in st[::8] + st[-1:]:
        print(s["year"], s["left"][:12].ljust(12), s["right"][:12].ljust(12), f"gap {s['gap']:.2f} overlap {s['overlap']:3d} d2sd {s['d2sd']:.2f} n {s['n']}")
