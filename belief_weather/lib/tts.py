"""ElevenLabs narration. The key is read from ELEVENLABS_API_KEY and never written anywhere.

  build.py tts --candidates   3 voices read the cold-open lines -> audio/candidates/<name>_<id>.mp3
                              (override the picks with ELEVENLABS_CANDIDATES=id1,id2,id3)
  build.py tts                one /with-timestamps request per scene (needs ELEVENLABS_VOICE_ID)
                              -> audio/<scene>.mp3 + .json alignment, script/caption_timing.json,
                                 audio/narration.wav on the film timeline

Audio length drives scene timing: each scene lasts at least as long as its voice-over plus 2.5 s
(build.py load_script), and the narration track is placed using those stretched durations.
Responses are cached by text hash, so a re-run only pays for lines that changed.

Free fallback, TTS_ENGINE=kokoro (the default when no ElevenLabs key is set): Kokoro-82M (Apache-2.0,
open weights) run locally through kokoro-onnx. Model files are downloaded to cache/kokoro/ from the
kokoro-onnx GitHub release. Kokoro returns no timestamps, so each caption line is synthesized
separately and placed with a fixed pause: caption times are exact sample offsets.
"""
import base64, hashlib, json, os, subprocess, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://api.elevenlabs.io/v1"
SETTINGS = {"stability": 0.5, "similarity_boost": 0.75, "style": 0.2, "use_speaker_boost": True}
MODEL = "eleven_multilingual_v2"
PREFERRED = ["documentary", "narration", "narrative", "calm", "warm", "mature", "deep", "measured", "informative"]


def _req(path, body=None):
    key = os.environ.get("ELEVENLABS_API_KEY") or sys.exit("ELEVENLABS_API_KEY is not set.")
    r = urllib.request.Request(API + path, data=json.dumps(body).encode() if body else None,
                               headers={"xi-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=180) as f:
        return f.read()


def _score(v):
    lab = " ".join(str(x) for x in (v.get("labels") or {}).values()).lower() + " " + (v.get("description") or "").lower()
    s = sum(2 for w in PREFERRED if w in lab)
    if any(w in lab for w in ("young", "excited", "announcer", "commercial", "child", "meme")): s -= 4
    return s


def _vo_text(sc):
    return " ".join(sc["vo"])


def candidates(script):
    voices = json.loads(_req("/voices"))["voices"]
    want = os.environ.get("ELEVENLABS_CANDIDATES")
    if want:
        ids = want.split(","); picks = [v for v in voices if v["voice_id"] in ids]
    else:   # best-scoring voices, at most one per gender label so the three differ
        picks, seen = [], {}
        for v in sorted(voices, key=_score, reverse=True):
            g = (v.get("labels") or {}).get("gender", "?")
            if seen.get(g, 0) < 2:
                picks.append(v); seen[g] = seen.get(g, 0) + 1
            if len(picks) == 3: break
    text = _vo_text(script["scenes"][0])
    d = os.path.join(ROOT, "audio", "candidates"); os.makedirs(d, exist_ok=True)
    for v in picks:
        audio = _req(f"/text-to-speech/{v['voice_id']}", {"text": text, "model_id": MODEL, "voice_settings": SETTINGS})
        p = os.path.join(d, f"{v['name'].split(' ')[0]}_{v['voice_id']}.mp3")
        open(p, "wb").write(audio); print(p, v.get("labels"))


def _synth(vid, sid, text):
    d = os.path.join(ROOT, "audio"); os.makedirs(d, exist_ok=True)
    h = hashlib.sha1(json.dumps([vid, text, SETTINGS, MODEL]).encode()).hexdigest()[:12]
    mp3, js = os.path.join(d, f"{sid}.mp3"), os.path.join(d, f"{sid}.json")
    if os.path.exists(js) and json.load(open(js)).get("hash") == h:
        return mp3, json.load(open(js))["alignment"]
    r = json.loads(_req(f"/text-to-speech/{vid}/with-timestamps", {"text": text, "model_id": MODEL, "voice_settings": SETTINGS}))
    open(mp3, "wb").write(base64.b64decode(r["audio_base64"]))
    json.dump({"hash": h, "alignment": r["alignment"]}, open(js, "w"))
    return mp3, r["alignment"]


def scenes(script):
    vid = os.environ.get("ELEVENLABS_VOICE_ID") or sys.exit("set ELEVENLABS_VOICE_ID (pick one from --candidates)")
    timing, files = {}, {}
    for sc in script["scenes"]:
        if not sc["vo"]: continue
        text = _vo_text(sc)
        mp3, al = _synth(vid, sc["id"], text)
        st, en = al["character_start_times_seconds"], al["character_end_times_seconds"]
        off, pos, caps = sc["vo_start"], 0, []
        for line in sc["vo"]:
            i0 = text.index(line, pos); i1 = i0 + len(line) - 1; pos = i1
            caps.append({"t0": round(off + st[i0], 3), "t1": round(off + en[i1] + 0.3, 3), "text": line})
        for a, b in zip(caps, caps[1:]):          # no overlapping cues
            a["t1"] = min(a["t1"], b["t0"] - 0.02)
        timing[sc["id"]] = {"captions": caps, "vo_end": round(off + en[-1], 3)}
        files[sc["id"]] = (off, mp3)
        print(f"{sc['id']}: {en[-1]:5.1f}s of voice, scene {sc['duration']}s")
    json.dump(timing, open(os.path.join(ROOT, "script", "caption_timing.json"), "w"), indent=1)
    _assemble(files)


# ---------------------------------------------------------------- Kokoro (free, local)
K_DIR = os.path.join(ROOT, "cache", "kokoro")
K_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
K_CANDIDATES = ["am_michael", "bm_george", "af_heart"]
K_SR, GAP = 24000, 0.45
_K = None


def _kokoro():
    global _K
    if _K is None:
        os.makedirs(K_DIR, exist_ok=True)
        for f in ("kokoro-v1.0.onnx", "voices-v1.0.bin"):
            if not os.path.exists(os.path.join(K_DIR, f)):
                subprocess.run(["curl", "-sSL", "-o", os.path.join(K_DIR, f), K_URL + f], check=True)
        from kokoro_onnx import Kokoro
        _K = Kokoro(os.path.join(K_DIR, "kokoro-v1.0.onnx"), os.path.join(K_DIR, "voices-v1.0.bin"))
    return _K


def _k_say(text, voice, speed):
    import numpy as np
    a, sr = _kokoro().create(text, voice=voice, speed=speed, lang="en-gb" if voice[0] == "b" else "en-us")
    assert sr == K_SR
    a = np.asarray(a, np.float32)
    nz = np.flatnonzero(np.abs(a) > 0.01)              # trim edge silence so timings are tight
    return a[max(0, nz[0] - 240): nz[-1] + 480] if len(nz) else a


K_SPEED = {"am_michael": 0.85, "bm_george": 0.91, "af_heart": 0.79}   # each tuned to ~140 wpm incl. pauses


def _k_speed(voice):
    return float(os.environ.get("KOKORO_SPEED") or K_SPEED.get(voice, 0.9))


def _wav(path, a):
    import numpy as np
    from scipy.io import wavfile
    wavfile.write(path, K_SR, (np.clip(a, -1, 1) * 32767).astype(np.int16))


def k_candidates(script):
    import numpy as np
    d = os.path.join(ROOT, "audio", "candidates"); os.makedirs(d, exist_ok=True)
    lines = script["scenes"][0]["vo"]; words = sum(len(l.split()) for l in lines)
    for v in os.environ.get("KOKORO_CANDIDATES", ",".join(K_CANDIDATES)).split(","):
        parts = []
        for l in lines:
            parts += [_k_say(l, v, _k_speed(v)), np.zeros(int(GAP * K_SR), np.float32)]
        a = np.concatenate(parts); p = os.path.join(d, f"kokoro_{v}.wav"); _wav(p, a)
        print(f"{p}: {len(a) / K_SR:.1f}s, {words / (len(a) / K_SR) * 60:.0f} wpm")


def k_scenes(script):
    import numpy as np
    voice = os.environ.get("KOKORO_VOICE") or sys.exit("set KOKORO_VOICE (pick one from --candidates)")
    d = os.path.join(ROOT, "audio"); os.makedirs(d, exist_ok=True)
    timing, files = {}, {}
    for sc in script["scenes"]:
        if not sc["vo"]: continue
        parts, caps, t = [], [], sc["vo_start"]
        for li, l in enumerate(sc["vo"]):
            hold = (sc.get("vo_at") or {}).get(li, 0) - t          # hold this line back to meet the picture
            if hold > 0:
                parts.append(np.zeros(int(hold * K_SR), np.float32)); t += hold
            a = _k_say(l, voice, _k_speed(voice))
            caps.append({"t0": round(t, 3), "t1": round(t + len(a) / K_SR + 0.3, 3), "text": l})
            parts += [a, np.zeros(int(GAP * K_SR), np.float32)]
            t += len(a) / K_SR + GAP
        for x, y in zip(caps, caps[1:]):
            x["t1"] = min(x["t1"], y["t0"] - 0.02)
        p = os.path.join(d, f"{sc['id']}.wav"); _wav(p, np.concatenate(parts))
        timing[sc["id"]] = {"captions": caps, "vo_end": round(t - GAP, 3), "engine": f"kokoro:{voice}"}
        files[sc["id"]] = (sc["vo_start"], p)
        print(f"{sc['id']}: {t - GAP - sc['vo_start']:5.1f}s of voice, scene {sc['duration']}s")
    json.dump(timing, open(os.path.join(ROOT, "script", "caption_timing.json"), "w"), indent=1)
    _assemble(files)


def _assemble(files):
    import build
    script = build.load_script()                    # durations now stretched to fit the voice
    starts, total = build.scene_starts(script)
    inputs, filt = [], []
    for i, (sid, (off, f)) in enumerate(files.items()):
        ms = int((starts[sid] + off) * 1000)
        inputs += ["-i", f]; filt.append(f"[{i}:a]aresample=48000,adelay={ms}|{ms}[a{i}]")
    filt.append("".join(f"[a{i}]" for i in range(len(files))) + f"amix=inputs={len(files)}:normalize=0[n]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filt), "-map", "[n]",
                    "-ar", "48000", "-ac", "2", "-t", f"{total:.3f}", os.path.join(ROOT, "audio", "narration.wav")], check=True)
    print(f"audio/narration.wav ({total:.1f}s); captions re-timed in script/caption_timing.json")


def run(script, candidates=False):
    eng = os.environ.get("TTS_ENGINE") or ("elevenlabs" if os.environ.get("ELEVENLABS_API_KEY") else "kokoro")
    if eng == "kokoro":
        (k_candidates if candidates else k_scenes)(script)
    else:
        (globals()["candidates"] if candidates else scenes)(script)
