#!/usr/bin/env python3
"""Dispersal build pipeline.

  build.py data                 download DEM tiles + vectors, bake terrain, clip vectors
  build.py facts                check FACTS.md coverage, write the script diff vs the brief
  build.py tts [--candidates]   ElevenLabs narration (needs ELEVENLABS_API_KEY; optional)
  build.py music                synthesize the score (music/score.wav)
  build.py render --quality low|high [--scenes s1,s2]
  build.py still SCENE T [--quality low|high]   one frame -> out/still_SCENE_T.png
  build.py contact              one frame per scene -> out/contact_sheet.png
  build.py mux --quality low|high   concat scenes + score -> out/dispersal_<q>.mp4, captions .srt
  build.py qa                   QA checklist
"""
import argparse, importlib, json, math, os, re, subprocess, sys, time
from multiprocessing import Pool

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import yaml
import cairo

OUT = os.path.join(ROOT, "out")
# Alternate cuts: DISPERSAL_SCRIPT=<stem> loads script/<stem>.yaml and keeps its renders, score and output apart.
STEM = os.environ.get("DISPERSAL_SCRIPT", "scenes")
TAG = "dispersal" if STEM == "scenes" else STEM
SCENES_OUT = os.path.join(OUT, "scenes" if STEM == "scenes" else f"scenes_{STEM}")
QUAL = {"low": dict(scale=0.5, crf=23), "high": dict(scale=1.0, crf=18)}


def load_script():
    script = yaml.safe_load(open(os.path.join(ROOT, "script", f"{STEM}.yaml")))
    if STEM != "scenes":
        # Entries can reuse a v2 scene module: {id, module, offset, duration, beats (overrides)}.
        base = {sc["id"]: sc for sc in yaml.safe_load(open(os.path.join(ROOT, "script", "scenes.yaml")))["scenes"]}
        for sc in script["scenes"]:
            mod = sc.get("module", sc["id"])
            sc.setdefault("captions", [])
            if mod in base:
                full = dict(base[mod]); full["captions"] = []
                full["beats"] = {**full.get("beats", {}), **sc.get("beats", {})}
                if "full_duration" in sc: full["duration"] = sc["full_duration"]
                sc["full"] = full; sc["beats"] = full["beats"]
        return script
    tp = os.path.join(ROOT, "script", "caption_timing.json")
    if os.path.exists(tp):   # written by `build.py tts`: captions re-timed to the voice
        timing = json.load(open(tp))
        for sc in script["scenes"]:
            if sc["id"] in timing:
                sc["captions"] = timing[sc["id"]]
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
        _MODS[sid] = importlib.import_module(f"scenes.{sc.get('module', sid)}")
        _STATE[sid] = _MODS[sid].setup(sc.get("full", sc))
    return _MODS[sid], _STATE[sid]


def draw_frame(sc, t, scale):
    w, h = int(1920 * scale), int(1080 * scale)
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    ctx = cairo.Context(surf)
    ctx.scale(scale, scale)
    fo = cairo.FontOptions(); fo.set_antialias(cairo.ANTIALIAS_GRAY); fo.set_hint_style(cairo.HINT_STYLE_NONE)
    fo.set_hint_metrics(cairo.HINT_METRICS_OFF); ctx.set_font_options(fo)
    mod, st = scene_mod(sc)
    mod.frame(ctx, t + sc.get("offset", 0), sc.get("full", sc), st, scale)
    surf.flush()
    post(surf, t)
    return surf


_GRAIN = {}
def post(surf, t):
    """Bloom on the bright warm pixels (ember glow), plus fine film grain."""
    import numpy as np
    from scipy import ndimage
    h, w = surf.get_height(), surf.get_width()
    a = np.ndarray((h, surf.get_stride() // 4, 4), np.uint8, buffer=surf.get_data())[:, :w, :3]
    f = a.astype(np.float32)
    k = 4
    small = f[: h // k * k, : w // k * k].reshape(h // k, k, w // k, k, 3).mean((1, 3))
    lum = small.max(-1)
    bright = small * np.clip((lum - 140) / 80, 0, 1)[..., None]
    sig = 7 * w / 1920 * 4 / k
    blur = np.stack([ndimage.gaussian_filter(bright[..., c], sig) for c in range(3)], -1)
    blur2 = np.stack([ndimage.gaussian_filter(bright[..., c], sig * 3.5) for c in range(3)], -1)
    glow = ndimage.zoom(blur * 0.9 + blur2 * 0.7, (h / blur.shape[0], w / blur.shape[1], 1), order=1)
    f[: glow.shape[0], : glow.shape[1]] += glow[:h, :w]
    key = (h, w)
    if key not in _GRAIN:
        rng = np.random.default_rng(0)
        _GRAIN[key] = [rng.normal(0, 2.6, (h, w)).astype(np.float32) for _ in range(6)]
    g = _GRAIN[key][int(t * 30) % 6]
    f += g[..., None]
    a[:] = np.clip(f, 0, 255).astype(np.uint8)
    surf.mark_dirty()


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


def cmd_render(a):
    script = load_script()
    fps = script["fps"]
    os.makedirs(os.path.join(SCENES_OUT), exist_ok=True)
    want = a.scenes.split(",") if a.scenes else [s["id"] for s in script["scenes"]]
    jobs, per_scene = [], {}
    for sc in script["scenes"]:
        if sc["id"] not in want: continue
        n = int(round(sc["duration"] * fps))
        k = max(1, math.ceil(n / (fps * 8)))   # ~8 s chunks
        b = [round(i * n / k) for i in range(k + 1)]
        parts = []
        for i in range(k):
            pth = os.path.join(SCENES_OUT, f"{sc['id']}_{a.quality}_{i:03d}.mp4")
            jobs.append((sc["id"], b[i], b[i + 1], a.quality, pth)); parts.append(pth)
        per_scene[sc["id"]] = parts
    t0 = time.time()
    with Pool(a.jobs) as pool:
        for i, _ in enumerate(pool.imap_unordered(_render_chunk, jobs)):
            print(f"\r  chunks {i + 1}/{len(jobs)}  {time.time() - t0:.0f}s", end="", flush=True)
    print()
    for sid, parts in per_scene.items():
        lst = os.path.join(SCENES_OUT, f"{sid}_{a.quality}.txt")
        open(lst, "w").write("".join(f"file '{os.path.basename(p)}'\n" for p in parts))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                        os.path.join(SCENES_OUT, f"{sid}_{a.quality}.mp4")], check=True)
        for p in parts: os.remove(p)
        os.remove(lst)
        print("  scene", sid, "ok")


def cmd_still(a):
    script = load_script()
    sc = next(s for s in script["scenes"] if s["id"] == a.scene)
    surf = draw_frame(sc, float(a.t), QUAL[a.quality]["scale"])
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"still_{a.scene}_{a.t}.png")
    surf.write_to_png(p); print(p)


def cmd_contact(a):
    from PIL import Image, ImageDraw
    script = load_script()
    picks = {"s0": 15.5, "s1": 14, "s2": 22, "s3": 16, "s4": 33, "s5": 12, "s5b": 23, "s6": 35, "s7": 27, "end": 8}
    if a.times:
        for kv in a.times.split(","):
            k, v = kv.split("="); picks[k] = float(v)
    tiles = []
    for sc in script["scenes"]:
        surf = draw_frame(sc, picks.get(sc["id"], sc["duration"] / 2), 0.5)
        p = os.path.join(OUT, f"_c_{sc['id']}.png"); surf.write_to_png(p)
        tiles.append((sc, Image.open(p).convert("RGB")))
    cols = 2; rows = math.ceil(len(tiles) / cols)
    tw, th = 960, 540
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * 16, rows * (th + 40) + 16), (14, 17, 22))
    d = ImageDraw.Draw(sheet)
    for i, (sc, im) in enumerate(tiles):
        x = 16 + (i % cols) * (tw + 16); y = 16 + (i // cols) * (th + 40)
        sheet.paste(im, (x, y + 30)); d.text((x, y + 6), f"{sc['id']} - {sc['name']}", fill=(255, 138, 61))
    p = os.path.join(OUT, "contact_sheet.png"); sheet.save(p); print(p)
    for sc, _ in tiles: os.remove(os.path.join(OUT, f"_c_{sc['id']}.png"))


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
    lst = os.path.join(SCENES_OUT, f"all_{a.quality}.txt")
    open(lst, "w").write("".join(f"file '{s['id']}_{a.quality}.mp4'\n" for s in script["scenes"]))
    video = os.path.join(OUT, f"_video_{a.quality}.mp4")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", video], check=True)
    srt = write_srt(script, os.path.join(OUT, f"{TAG}.srt"))
    score = os.path.join(ROOT, "music", "score.wav" if STEM == "scenes" else f"score_{STEM}.wav")
    narr = os.path.join(ROOT, "audio", "narration.wav")
    out = os.path.join(OUT, f"{TAG}_{a.quality}.mp4")
    inputs = ["-i", video, "-i", score]
    if os.path.exists(narr):  # music ducks under the narration (sidechain), then loudness-normalize
        inputs += ["-i", narr]
        fc = ("[1:a]volume=1.0[m];[2:a]asplit[n1][n2];[m][n1]sidechaincompress=threshold=0.03:ratio=6:attack=20:release=400[d];"
              "[d][n2]amix=inputs=2:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[a]")
    else:
        fc = "[1:a]loudnorm=I=-16:TP=-1.5:LRA=11[a]"
    has_subs = any(sc["captions"] for sc in script["scenes"])
    subs = ["-i", srt] if has_subs else []
    smap = ["-map", f"{len(inputs) // 2}:s", "-c:s", "mov_text", "-metadata:s:s:0", "language=eng"] if has_subs else []
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, *subs, "-filter_complex", fc,
                    "-map", "0:v", "-map", "[a]", *smap,
                    "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-movflags", "+faststart", "-t", f"{scene_starts(script)[1]:.3f}", out], check=True)
    os.remove(video); os.remove(lst)
    print(out)


def cmd_music(a):
    from lib import music
    if STEM == "scenes": music.build(load_script())
    else: music.build_from_slices(load_script(), STEM)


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
    for s in ("lib/fetch.py", "lib/terrain.py", "lib/vectors.py"):
        subprocess.run([sys.executable, os.path.join(ROOT, s)], check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("data")
    sp.add_parser("facts")
    p = sp.add_parser("tts"); p.add_argument("--candidates", action="store_true")
    sp.add_parser("music")
    p = sp.add_parser("render"); p.add_argument("--quality", default="low"); p.add_argument("--scenes"); p.add_argument("--jobs", type=int, default=os.cpu_count())
    p = sp.add_parser("still"); p.add_argument("scene"); p.add_argument("t"); p.add_argument("--quality", default="high")
    p = sp.add_parser("contact"); p.add_argument("--times")
    p = sp.add_parser("mux"); p.add_argument("--quality", default="low")
    p = sp.add_parser("qa"); p.add_argument("--quality", default="high")
    a = ap.parse_args()
    globals()["cmd_" + a.cmd](a)
