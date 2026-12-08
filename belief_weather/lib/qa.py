"""`build.py qa`: the brief's checklist, measured rather than asserted. Writes QA.md."""
import hashlib, importlib, json, os, re, subprocess
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _probe(path, *args):
    return subprocess.run(["ffprobe", "-v", "error", *args, path], capture_output=True, text=True).stdout


def run(script, quality):
    import build
    from lib import core, data
    res = []
    # 1. tags on every shot: render a frame every 2 s, record which tags were drawn
    sizes, missing = [], []
    orig = core.font
    def spy(ctx, size, face=core.SANS, *a, **k):
        sizes.append(size); return orig(ctx, size, face, *a, **k)
    core.font = spy
    for sc in script["scenes"]:
        importlib.import_module(f"scenes.{sc['id']}").font = spy
    for sc in script["scenes"]:
        for t in np.arange(0.5, sc["duration"] - 0.5, 2.0):
            core._TAGS_DRAWN.clear()
            build.draw_frame(sc, float(t), 0.25)
            if sc["id"] != "end" and not core._TAGS_DRAWN:
                missing.append(f"{sc['id']}@{t:.1f}")
    res.append(("DATA/MODEL + evidence tag on every shot", not missing,
                 f"sampled every 2 s; frames without a tag: {missing[:8] or 'none'} (end card explains the tags instead)"))
    # 2. reproducible DW-NOMINATE / GSS animations: rebuild the derived files, compare hashes
    files = ["voteview_stats.json", "gss_network.json", "gss_trends.json"]
    h0 = {f: hashlib.sha1(open(os.path.join(ROOT, "data", f), "rb").read()).hexdigest() for f in files}
    import pandas as pd
    data.voteview()
    cols = ["year", "cohort", "wtssps", "marsame", "marsame1"] + list(data.NET_ITEMS)   # as in data.run()
    gv = pd.read_parquet(os.path.join(data.RAW, "gss_all.parquet"), columns=cols)
    data.gss_network(gv); data.gss_trends(gv)
    h1 = {f: hashlib.sha1(open(os.path.join(ROOT, "data", f), "rb").read()).hexdigest() for f in files}
    res.append(("DW-NOMINATE and GSS animations reproducible from raw data", h0 == h1,
                "re-derived " + ", ".join(f"{f} {'identical' if h0[f] == h1[f] else 'CHANGED'}" for f in files)))
    # 3. no verify markers
    raw = "".join(open(os.path.join(ROOT, p)).read() for p in ("script/scenes.yaml", "FACTS.md"))
    res.append(("No ⟦verify⟧ left", "⟦verify" not in raw, ""))
    # 4. text size
    res.append(("No text under 28 px", min(sizes) >= 28, f"smallest of {len(sizes)} text draws: {min(sizes)} px"))
    # 5. captions vs voice
    srt_p = os.path.join(ROOT, "out", "belief_weather.srt")
    srt = open(srt_p).read() if os.path.exists(srt_p) else ""
    starts, total = build.scene_starts(script)
    exp = [starts[sc["id"]] + c["t0"] for sc in script["scenes"] for c in sc["captions"]]
    got = [int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000 for h, m, s, ms in re.findall(r"(\d\d):(\d\d):(\d\d),(\d\d\d) -->", srt)]
    err = max((abs(a - b) for a, b in zip(got, exp)), default=9)
    voiced = all(sc.get("timed_by") == "voice" for sc in script["scenes"] if sc["vo"])
    # measure, don't assume: find each cue's actual voice onset in audio/narration.wav
    from scipy.io import wavfile
    on_err = []
    wp = os.path.join(ROOT, "audio", "narration.wav")
    if voiced and os.path.exists(wp):
        sr, x = wavfile.read(wp); x = np.abs(x.astype(np.float32).mean(1) if x.ndim > 1 else x.astype(np.float32))
        hop = int(sr * 0.01); env = np.convolve(x, np.ones(hop) / hop, "same")[::hop]
        thr = 0.02 * env.max()
        for e in exp:
            loud = env > thr        # onset = first silence->speech edge (>= 0.15 s of quiet before it) near the cue
            edges = [i for i in range(max(15, int((e - 0.6) * 100)), int((e + 0.6) * 100))
                     if i < len(loud) and loud[i] and not loud[i - 15:i].any()]
            on_err.append(min((abs(i / 100 - e) for i in edges), default=9.0))
    eng = json.load(open(os.path.join(ROOT, "script", "caption_timing.json"))).get("s0", {}).get("engine", "ElevenLabs") if voiced else ""
    ok = len(got) == len(exp) and err <= 0.3 and voiced and bool(on_err) and max(on_err) <= 0.3
    res.append(("Captions within ±0.3 s of the voice", ok,
                f"{len(got)} cues; SRT vs script {err:.3f}s; caption start vs measured voice onset: max {max(on_err or [9]):.2f}s, "
                f"mean {np.mean(on_err or [9]):.2f}s ({eng})" if voiced else "NO VOICE YET: cues are estimates at 140 wpm"))
    # 6. runtime, loudness, format
    out = os.path.join(ROOT, "out", f"belief_weather_{quality}.mp4")
    dur = float(_probe(out, "-show_entries", "format=duration", "-of", "csv=p=0") or 0)
    res.append(("Runtime 7:30–8:30", 450 <= dur <= 510, f"{int(dur // 60)}:{dur % 60:04.1f}"))
    lufs = subprocess.run(["ffmpeg", "-hide_banner", "-i", out, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", lufs)
    res.append(("Mastered to −16 LUFS", bool(m) and abs(float(m[-1]) + 16) <= 1.0, f"integrated {m[-1] if m else '?'} LUFS"))
    vs = json.loads(_probe(out, "-select_streams", "v", "-show_entries", "stream=width,height,r_frame_rate,codec_name", "-of", "json"))["streams"][0]
    res.append(("1920×1080, 30 fps, H.264", (vs["width"], vs["height"], vs["r_frame_rate"], vs["codec_name"]) == (1920, 1080, "30/1", "h264"),
                f"{vs['width']}×{vs['height']} {vs['r_frame_rate']} {vs['codec_name']}"))
    lines = [f"# QA report ({quality})", ""]
    for name, ok, note in res:
        lines.append(f"- [{'x' if ok else ' '}] **{name}**: {note}")
        print(("PASS " if ok else "FAIL ") + name + (": " + note if note else ""))
    open(os.path.join(ROOT, "QA.md"), "w").write("\n".join(lines) + "\n")
