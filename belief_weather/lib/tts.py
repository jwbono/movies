"""ElevenLabs narration. The key is read from ELEVENLABS_API_KEY and never written anywhere.

  build.py tts --candidates   3 voices read the cold-open lines -> audio/candidates/<name>_<id>.mp3
                              (override the picks with ELEVENLABS_CANDIDATES=id1,id2,id3)
  build.py tts                one /with-timestamps request per scene (needs ELEVENLABS_VOICE_ID)
                              -> audio/<scene>.mp3 + .json alignment, script/caption_timing.json,
                                 audio/narration.wav on the film timeline

Audio length drives scene timing: each scene lasts at least as long as its voice-over plus 2.5 s
(build.py load_script), and the narration track is placed using those stretched durations.
Responses are cached by text hash, so a re-run only pays for lines that changed.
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
    import build
    script = build.load_script()                    # durations now stretched to fit the voice
    starts, total = build.scene_starts(script)
    inputs, filt = [], []
    for i, (sid, (off, mp3)) in enumerate(files.items()):
        ms = int((starts[sid] + off) * 1000)
        inputs += ["-i", mp3]; filt.append(f"[{i}:a]aresample=48000,adelay={ms}|{ms}[a{i}]")
    filt.append("".join(f"[a{i}]" for i in range(len(files))) + f"amix=inputs={len(files)}:normalize=0[n]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filt), "-map", "[n]",
                    "-ar", "48000", "-ac", "2", "-t", f"{total:.3f}", os.path.join(ROOT, "audio", "narration.wav")], check=True)
    print(f"audio/narration.wav ({total:.1f}s); captions re-timed in script/caption_timing.json")


def run(script, candidates=False):
    (globals()["candidates"] if candidates else scenes)(script)
