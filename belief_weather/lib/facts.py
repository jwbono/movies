"""`build.py facts`: check that every [F#] in the script resolves in FACTS.md, that no ⟦verify⟧ marker
survives, and write SCRIPT_DIFF.md (brief's narration -> patched narration, word-level)."""
import difflib, os, re, sys
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def wdiff(a, b):
    aw, bw = a.split(), b.split()
    out = []
    for op, i0, i1, j0, j1 in difflib.SequenceMatcher(None, aw, bw).get_opcodes():
        if op == "equal":
            out.append(" ".join(aw[i0:i1]))
        if op in ("delete", "replace"):
            out.append("~~" + " ".join(aw[i0:i1]) + "~~")
        if op in ("insert", "replace"):
            out.append("**" + " ".join(bw[j0:j1]) + "**")
    return " ".join(out)


def check(script):
    raw = open(os.path.join(ROOT, "script", "scenes.yaml")).read()
    facts = open(os.path.join(ROOT, "FACTS.md")).read()
    tags = sorted(set(re.findall(r"\[(F\d+)\]", raw)), key=lambda s: int(s[1:]))
    rows = set(re.findall(r"^\| (F\d+) \|", facts, re.M))
    missing = [t for t in tags if t not in rows]
    unused = sorted(rows - set(tags), key=lambda s: int(s[1:]))
    left = raw.count("⟦verify") + facts.count("⟦verify")
    brief = yaml.safe_load(open(os.path.join(ROOT, "script", "brief_original.yaml")))["scenes"]
    md = ["# SCRIPT_DIFF: brief → patched script", "",
          "Narration only (on-screen claims follow). ~~struck~~ = removed, **bold** = added. Reasons per line: FACTS.md.", ""]
    for sc in script["scenes"]:
        if sc["id"] not in brief: continue
        a = re.sub(r"\s*⟦[^⟧]*⟧", "", brief[sc["id"]]["vo"]).strip()
        b = " ".join(sc["vo"])
        md.append(f"## {sc['id']}: {sc['name']}")
        md.append("")
        md.append("unchanged" if a == b else wdiff(a, b))
        md.append("")
        bs = brief[sc["id"]]["screen"]
        if bs or sc.get("screen"):
            md.append("On screen, brief: " + (" · ".join(bs) if bs else "—"))
            md.append("")
            md.append("On screen, now: " + (" · ".join(sc.get("screen") or []) or "—"))
            md.append("")
    words = {sc["id"]: len(" ".join(sc["vo"]).split()) for sc in script["scenes"]}
    est = {k: v / script["wpm"] * 60 for k, v in words.items()}
    md.append("## Narration length (estimated at %d wpm)" % script["wpm"])
    md.append("")
    md.append("| scene | words | est. VO s | scene s |")
    md.append("|---|---|---|---|")
    for sc in script["scenes"]:
        md.append(f"| {sc['id']} | {words[sc['id']]} | {est[sc['id']]:.0f} | {sc['duration']} |")
    md.append(f"| total | {sum(words.values())} | {sum(est.values()):.0f} | {sum(s['duration'] for s in script['scenes'])} |")
    open(os.path.join(ROOT, "SCRIPT_DIFF.md"), "w").write("\n".join(md) + "\n")
    print(f"fact tags in script: {len(tags)}; missing rows: {missing or 'none'}; rows not cited: {unused or 'none'}")
    print(f"⟦verify⟧ markers left in script/FACTS: {left}")
    for sc in script["scenes"]:
        if sc["vo"] and sc["vo_start"] + est[sc["id"]] + 2.5 > sc["duration"]:
            print(f"  WARNING {sc['id']}: est. narration {est[sc['id']]:.0f}s from {sc['vo_start']}s overruns {sc['duration']}s")
    print("wrote SCRIPT_DIFF.md")
    if missing or left:
        sys.exit(1)
