"""`build.py facts`: confirm every fact tag in the script resolves in FACTS.md, that no ⟦verify⟧
markers remain, and write a sentence-level diff of the narration vs. the original brief."""
import difflib, os, re, sys
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sentences(s):
    return [x.strip() for x in re.split(r"(?<=[.!?:])\s+", s) if x.strip()]


def check(script):
    raw = open(os.path.join(ROOT, "script", "scenes.yaml")).read()
    facts = open(os.path.join(ROOT, "FACTS.md")).read()
    ok = True
    if "⟦verify" in raw or "⟦verify" in facts:
        print("FAIL: ⟦verify⟧ marker remains"); ok = False
    tags = sorted(set(re.findall(r"\[(F\d+)\]", raw)), key=lambda x: int(x[1:]))
    rows = set(re.findall(r"^\| (F\d+) \|", facts, re.M))
    missing = [t for t in tags if t not in rows]
    if missing:
        print("FAIL: tags without a FACTS.md row:", missing); ok = False
    print(f"fact tags in script: {len(tags)}; resolved in FACTS.md: {len(tags) - len(missing)}")
    brief = yaml.safe_load(open(os.path.join(ROOT, "script", "brief_original.yaml")))
    out = ["# Script diff: production brief → fact-checked script", "",
           "Sentence-level diff. `-` = brief, `+` = what renders. Reasons are in FACTS.md.", ""]
    for sc in script["scenes"]:
        if sc["id"] not in brief: continue
        new = " ".join(c["text"] for c in sc["captions"])
        a, b = sentences(brief[sc["id"]]), sentences(new)
        d = [l for l in difflib.unified_diff(a, b, lineterm="", n=0) if not l.startswith(("---", "+++", "@@"))]
        out += [f"## {sc['id']} — {sc['name']}", "", "```diff", *(d or ["  (unchanged)"]), "```", ""]
    p = os.path.join(ROOT, "SCRIPT_DIFF.md")
    open(p, "w").write("\n".join(out))
    print("wrote", p)
    if not ok: sys.exit(1)
