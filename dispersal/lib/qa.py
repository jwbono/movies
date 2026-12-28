"""`build.py qa`: the brief's checklist, measured rather than asserted."""
import os, re, subprocess, json
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(script, quality):
    import build
    from lib import core
    res = []
    raw = (open(os.path.join(ROOT, "script", f"{build.STEM}.yaml")).read() + open(os.path.join(ROOT, "script", "scenes.yaml")).read()
           + open(os.path.join(ROOT, "FACTS.md")).read())
    res.append(("No ⟦verify⟧ markers remain", "⟦verify" not in raw, ""))
    # approximate tags: every scene that draws reconstructed geography must call approx_tag
    need = {"s0", "s2", "s4", "s5", "s5b", "s7"}
    have = {s for s in need if "approx_tag(" in open(os.path.join(ROOT, "scenes", s + ".py")).read()}
    res.append(("'Approximate' tag wherever geography is reconstructed", have == need, f"scenes with tag: {sorted(have)}"))
    # minimum text size: hook the font setter and render one frame every 2 s of the film
    sizes = []
    orig = core.font
    def spy(ctx, size, face=core.SANS, bold=False):
        sizes.append(size); return orig(ctx, size, face, bold)
    core.font = spy
    for m in list(build._MODS.values()): pass
    import importlib
    for sid in {s.get("module", s["id"]) for s in script["scenes"]}:
        mod = importlib.import_module(f"scenes.{sid}")
        mod.font = spy
    for sc in script["scenes"]:
        for t in np.arange(0.25, sc["duration"], 2.0):
            build.draw_frame(sc, float(t), 0.25)
    mn = min(sizes)
    res.append(("No text under 28 px (at 1080p)", mn >= 28, f"smallest size drawn: {mn}px across {len(sizes)} text draws"))
    # captions: SRT times == on-screen caption times (same source); narration sync applies only with TTS
    srt = open(os.path.join(ROOT, "out", f"{build.TAG}.srt")).read() if os.path.exists(os.path.join(ROOT, "out", f"{build.TAG}.srt")) else ""
    starts, total = build.scene_starts(script)
    errs = []
    times = re.findall(r"(\d\d):(\d\d):(\d\d),(\d\d\d) -->", srt)
    exp = [starts[sc["id"]] + c["t0"] for sc in script["scenes"] for c in sc["captions"]]
    for (h, m, s, ms), e in zip(times, exp):
        errs.append(abs(int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000 - e))
    narr = os.path.exists(os.path.join(ROOT, "audio", "narration.wav"))
    if not exp:
        res.append(("Captions in sync within ±0.3 s", True, "no captions in this cut: picture plus intertitle cards"))
    else:
      res.append(("Captions in sync within ±0.3 s", len(times) == len(exp) and max(errs or [9]) <= 0.3,
                f"{len(times)} cues; max SRT vs on-screen offset {max(errs or [0]):.3f}s; "
                + ("narration present" if narr else "no voice track: captions are the narration")))
    out = os.path.join(ROOT, "out", f"{build.TAG}_{quality}.mp4")
    dur = float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", out],
                               capture_output=True, text=True).stdout or 0)
    res.append(("Total runtime 5:30–6:30", 330 <= dur <= 390, f"{int(dur // 60)}:{dur % 60:04.1f}"))
    lufs = subprocess.run(["ffmpeg", "-hide_banner", "-i", out, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", lufs)
    res.append(("Mastered to −16 LUFS", bool(m) and abs(float(m[-1]) + 16) <= 1.0, f"integrated {m[-1] if m else '?'} LUFS"))
    v = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=width,height,r_frame_rate,codec_name",
                        "-of", "json", out], capture_output=True, text=True).stdout
    vs = json.loads(v)["streams"][0]
    res.append(("1920×1080, 30 fps, H.264", (vs["width"], vs["height"], vs["r_frame_rate"], vs["codec_name"]) == (1920, 1080, "30/1", "h264"),
                f"{vs['width']}x{vs['height']} {vs['r_frame_rate']} {vs['codec_name']}"))
    lines = ["# QA report", ""]
    for name, ok, note in res:
        lines.append(f"- [{'x' if ok else ' '}] **{name}** — {note}")
        print(("PASS " if ok else "FAIL ") + name + (" — " + note if note else ""))
    open(os.path.join(ROOT, "QA.md"), "w").write("\n".join(lines) + "\n")
