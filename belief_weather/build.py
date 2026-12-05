#!/usr/bin/env python3
"""Belief Weather build pipeline.

  build.py data                      download + cache sources, derive data/*.json|npz, print provenance
  build.py facts                     check FACTS.md coverage, write SCRIPT_DIFF.md (brief -> patched script)
  build.py sims                      run the agent simulations -> cache/*.npz (render runs this if needed)
  build.py tts --candidates          3 ElevenLabs voices reading the cold open -> audio/candidates/
  build.py tts                       per-scene narration with timestamps (needs ELEVENLABS_VOICE_ID)
  build.py music                     synthesize the score -> music/score.wav
  build.py render --quality low|high [--scenes s1,s2]
  build.py still SCENE T             one frame -> out/still_SCENE_T.png
  build.py contact                   contact sheet -> out/contact_sheet.png
  build.py mux --quality low|high    concat + narration + score -> out/belief_weather_<q>.mp4 + .srt
  build.py qa [--quality high]       QA checklist -> QA.md
"""
import argparse, importlib, json, math, os, subprocess, sys, time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import yaml
import cairo

OUT = os.path.join(ROOT, "out")
QUAL = {"low": dict(scale=0.5, crf=23), "high": dict(scale=1.0, crf=18)}
NAME = "belief_weather"


def load_script():
    script = yaml.safe_load(open(os.path.join(ROOT, "script", "scenes.yaml")))
    tp = os.path.join(ROOT, "script", "caption_timing.json")
    timing = json.load(open(tp)) if os.path.exists(tp) else {}
    sec_per_word = 60.0 / script["wpm"]
    for sc in script["scenes"]:
        if sc["id"] in timing:   # voice exists: captions from ElevenLabs alignment; scene stretches to fit
            sc["captions"] = timing[sc["id"]]["captions"]
            sc["duration"] = max(sc["duration"], timing[sc["id"]]["vo_end"] + 2.5)
            sc["timed_by"] = "voice"
            continue
        t, caps = sc["vo_start"], []
        for li, line in enumerate(sc["vo"]):
            t = max(t, (sc.get("vo_at") or {}).get(li, 0))
            d = len(line.split()) * sec_per_word + 0.25
            caps.append({"t0": round(t, 3), "t1": round(t + d, 3), "text": line})
            t += d + 0.45
        sc["captions"] = caps
        sc["timed_by"] = "estimate"
    return script


def scene_starts(script):
    t, out = 0.0, {}
    for sc in script["scenes"]:
        out[sc["id"]] = t
        t += sc["duration"]
    return out, t


_MODS, _STATE = {}, {}


def scene_mod(sc):
    sid = sc["id"]
    if sid not in _MODS:
        _MODS[sid] = importlib.import_module(f"scenes.{sid}")
        _STATE[sid] = _MODS[sid].setup(sc)
    return _MODS[sid], _STATE[sid]


def draw_frame(sc, t, scale):
    from lib import core
    w, h = int(1920 * scale), int(1080 * scale)
    mod, st = scene_mod(sc)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    core.setup_ctx(ctx, scale)
    mod.frame(ctx, t, sc, st, scale)
    surf.flush()
    return surf


def _render_chunk(args):
    sid, f0, f1, quality, path = args
    script = load_script()
    sc = next(s for s in script["scenes"] if s["id"] == sid)
    q = QUAL[quality]; fps = script["fps"]
    w, h = int(1920 * q["scale"]), int(1080 * q["scale"])
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra", "-s", f"{w}x{h}",
           "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", str(q["crf"]),
           "-pix_fmt", "yuv420p", "-g", "60", path]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for f in range(f0, f1):
        surf = draw_frame(sc, f / fps, q["scale"])
        p.stdin.write(bytes(surf.get_data()))
    p.stdin.close(); p.wait()
    return path


def cmd_sims(a):
    from lib import sims
    sims.build_all()


def cmd_render(a):
    cmd_sims(a)
    script = load_script()
    fps = script["fps"]
    os.makedirs(os.path.join(OUT, "scenes"), exist_ok=True)
    want = a.scenes.split(",") if a.scenes else [s["id"] for s in script["scenes"]]
    jobs, per_scene = [], {}
    for sc in script["scenes"]:
        if sc["id"] not in want: continue
        n = int(round(sc["duration"] * fps))
        k = max(1, math.ceil(n / (fps * 6)))   # ~6 s chunks
        b = [round(i * n / k) for i in range(k + 1)]
        parts = []
        for i in range(k):
            pth = os.path.join(OUT, "scenes", f"{sc['id']}_{a.quality}_{i:03d}.mp4")
            jobs.append((sc["id"], b[i], b[i + 1], a.quality, pth)); parts.append(pth)
        per_scene[sc["id"]] = parts
    t0 = time.time()
    with Pool(a.jobs, maxtasksperchild=4) as pool:
        for i, _ in enumerate(pool.imap_unordered(_render_chunk, jobs)):
            print(f"\r  chunks {i + 1}/{len(jobs)}  {time.time() - t0:.0f}s", end="", flush=True)
    print()
    for sid, parts in per_scene.items():
        lst = os.path.join(OUT, "scenes", f"{sid}_{a.quality}.txt")
        open(lst, "w").write("".join(f"file '{os.path.basename(p)}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                        os.path.join(OUT, "scenes", f"{sid}_{a.quality}.mp4")], check=True)
        for p in parts: os.remove(p)
        os.remove(lst)
    print("  scenes ok:", ",".join(per_scene))


def cmd_still(a):
    script = load_script()
    sc = next(s for s in script["scenes"] if s["id"] == a.scene)
    surf = draw_frame(sc, float(a.t), QUAL[a.quality]["scale"])
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"still_{a.scene}_{a.t}.png")
    surf.write_to_png(p); print(p)


CONTACT = {"s0": [3, 22, 36], "s1": [6, 26, 48], "s2": [14, 33, 62], "s3": [14, 40, 56], "s4": [12, 30, 55],
           "s5": [12, 38, 54], "s6": [10, 34, 48], "s7": [16, 34, 58], "end": [10]}


def cmd_contact(a):
    from PIL import Image, ImageDraw, ImageFont
    script = load_script()
    tiles = []
    for sc in script["scenes"]:
        for t in CONTACT.get(sc["id"], [sc["duration"] / 2]):
            surf = draw_frame(sc, float(t), 0.5)
            p = os.path.join(OUT, f"_c.png"); surf.write_to_png(p)
            tiles.append((f"{sc['id']} @ {t}s · {sc['name']}", Image.open(p).convert("RGB")))
    cols = 3; tw, th = 640, 360
    rows = math.ceil(len(tiles) / cols)
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * 12, rows * (th + 30) + 12), (10, 12, 16))
    d = ImageDraw.Draw(sheet)
    try: f = ImageFont.truetype("/usr/share/fonts/opentype/inter/Inter-Regular.otf", 15)
    except Exception: f = None
    for i, (lab, im) in enumerate(tiles):
        x = 12 + (i % cols) * (tw + 12); y = 12 + (i // cols) * (th + 30)
        sheet.paste(im.resize((tw, th), Image.LANCZOS), (x, y + 24)); d.text((x, y + 4), lab, fill=(242, 209, 107), font=f)
    p = os.path.join(OUT, "contact_sheet.png"); sheet.save(p); print(p)
    os.remove(os.path.join(OUT, "_c.png"))


def srt_time(t):
    ms = int(round(t * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(script, path):
    starts, _ = scene_starts(script)
    n, out = 0, []
    for sc in script["scenes"]:
        for c in sc["captions"]:
            n += 1
            out.append(f"{n}\n{srt_time(starts[sc['id']] + c['t0'])} --> {srt_time(starts[sc['id']] + c['t1'])}\n{c['text']}\n")
    open(path, "w").write("\n".join(out))
    return path


def cmd_mux(a):
    script = load_script()
    lst = os.path.join(OUT, "scenes", f"all_{a.quality}.txt")
    open(lst, "w").write("".join(f"file '{s['id']}_{a.quality}.mp4'\n" for s in script["scenes"]))
    video = os.path.join(OUT, f"_video_{a.quality}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", video], check=True)
    srt = write_srt(script, os.path.join(OUT, f"{NAME}.srt"))
    score = os.path.join(ROOT, "music", "score.wav")
    narr = os.path.join(ROOT, "audio", "narration.wav")
    out = os.path.join(OUT, f"{NAME}_{a.quality}.mp4")
    inputs = ["-i", video, "-i", score]
    if os.path.exists(narr):  # score ducks under the voice (sidechain), then loudness-normalize
        inputs += ["-i", narr]
        fc = ("[1:a]volume=0.8[m];[2:a]asplit[n1][n2];[m][n1]sidechaincompress=threshold=0.03:ratio=5:attack=30:release=500[d];"
              "[d][n2]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[a]")
    else:
        fc = "[1:a]loudnorm=I=-16:TP=-1.5:LRA=11[a]"
    total = scene_starts(script)[1]
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-i", srt, "-filter_complex", fc,
                    "-map", "0:v", "-map", "[a]", "-map", f"{len(inputs) // 2}:s",
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-c:s", "mov_text",
                    "-metadata:s:s:0", "language=eng", "-movflags", "+faststart", "-t", f"{total:.3f}", out], check=True)
    os.remove(video); os.remove(lst)
    print(out)


def cmd_music(a):
    from lib import music
    music.build(load_script())


def cmd_facts(a):
    from lib import facts
    facts.check(load_script())


def cmd_tts(a):
    from lib import tts
    tts.run(load_script(), candidates=a.candidates)


def cmd_qa(a):
    from lib import qa
    qa.run(load_script(), a.quality)


def cmd_data(a):
    from lib import data
    data.run()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("data"); sp.add_parser("facts"); sp.add_parser("sims"); sp.add_parser("music")
    p = sp.add_parser("tts"); p.add_argument("--candidates", action="store_true")
    p = sp.add_parser("render"); p.add_argument("--quality", default="low"); p.add_argument("--scenes"); p.add_argument("--jobs", type=int, default=os.cpu_count())
    p = sp.add_parser("still"); p.add_argument("scene"); p.add_argument("t"); p.add_argument("--quality", default="high")
    sp.add_parser("contact")
    p = sp.add_parser("mux"); p.add_argument("--quality", default="low")
    p = sp.add_parser("qa"); p.add_argument("--quality", default="high")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)
