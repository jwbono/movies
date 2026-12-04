"""ElevenLabs narration (optional; the film ships with on-screen narration without it).

  build.py tts --candidates   list /v1/voices, render the cold-open lines in 3 candidate voices
                              -> audio/candidates/<voice>.mp3
  build.py tts                one file per scene via /with-timestamps -> audio/<scene>.mp3,
                              audio/<scene>.json (character timings), audio/narration.wav;
                              writes script/caption_timing.json with re-timed captions

Set ELEVENLABS_API_KEY and, after choosing, ELEVENLABS_VOICE_ID. Scene durations stay fixed;
each scene's narration is placed at its first caption's t0 and captions are re-timed from the
returned character alignment so they track the voice to within a frame.
"""
import base64, json, os, subprocess, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://api.elevenlabs.io/v1"
SETTINGS = {"stability": 0.55, "similarity_boost": 0.75, "style": 0.2, "use_speaker_boost": True}
MODEL = "eleven_multilingual_v2"
PREFERRED = ["field", "documentary", "narration", "calm", "deep", "mature", "old", "raspy", "warm"]


def _req(path, body=None):
    key = os.environ.get("ELEVENLABS_API_KEY")
    if not key:
        sys.exit("ELEVENLABS_API_KEY is not set (and api.elevenlabs.io must be reachable). "
                 "The film renders without narration: captions carry it.")
    r = urllib.request.Request(API + path, data=json.dumps(body).encode() if body else None,
                               headers={"xi-api-key": key, "Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f:
        return f.read()


def _score(v):
    lab = " ".join(str(x) for x in (v.get("labels") or {}).values()).lower() + " " + (v.get("description") or "").lower()
    s = sum(2 for w in PREFERRED if w in lab)
    if "male" in lab: s += 1
    if any(w in lab for w in ("young", "excited", "announcer", "commercial")): s -= 3
    return s


def candidates(script):
    voices = json.loads(_req("/voices"))["voices"]
    picks = sorted(voices, key=_score, reverse=True)[:3]
    text = " ".join(c["text"] for c in script["scenes"][0]["captions"])
    d = os.path.join(ROOT, "audio", "candidates"); os.makedirs(d, exist_ok=True)
    for v in picks:
        audio = _req(f"/text-to-speech/{v['voice_id']}", {"text": text, "model_id": MODEL, "voice_settings": SETTINGS})
        p = os.path.join(d, f"{v['name'].replace(' ', '_')}_{v['voice_id']}.mp3")
        open(p, "wb").write(audio); print(p, v.get("labels"))


def scenes(script):
    vid = os.environ.get("ELEVENLABS_VOICE_ID") or sys.exit("set ELEVENLABS_VOICE_ID (pick one from --candidates)")
    d = os.path.join(ROOT, "audio"); os.makedirs(d, exist_ok=True)
    timing, parts, t_scene = {}, [], 0.0
    for sc in script["scenes"]:
        caps = sc["captions"]
        if caps:
            text = " ".join(c["text"] for c in caps)
            r = json.loads(_req(f"/text-to-speech/{vid}/with-timestamps",
                                {"text": text, "model_id": MODEL, "voice_settings": SETTINGS}))
            mp3 = os.path.join(d, f"{sc['id']}.mp3")
            open(mp3, "wb").write(base64.b64decode(r["audio_base64"]))
            json.dump(r["alignment"], open(os.path.join(d, f"{sc['id']}.json"), "w"))
            al = r["alignment"]; starts = al["character_start_times_seconds"]; ends = al["character_end_times_seconds"]
            off = caps[0]["t0"]; pos = 0; new = []
            for c in caps:
                i0 = text.index(c["text"], pos); i1 = i0 + len(c["text"]) - 1; pos = i1
                new.append({"t0": round(off + starts[i0], 3), "t1": round(off + ends[i1] + 0.6, 3), "text": c["text"]})
            timing[sc["id"]] = new
            parts.append((t_scene + off, mp3))
        t_scene += sc["duration"]
    # assemble a single narration track on the film timeline
    inputs, filt = [], []
    for i, (t, p) in enumerate(parts):
        inputs += ["-i", p]; filt.append(f"[{i}:a]adelay={int(t * 1000)}|{int(t * 1000)}[a{i}]")
    filt.append("".join(f"[a{i}]" for i in range(len(parts))) + f"amix=inputs={len(parts)}:normalize=0[n]")
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", ";".join(filt), "-map", "[n]",
                    "-ar", "48000", "-ac", "2", "-t", str(t_scene), os.path.join(d, "narration.wav")], check=True)
    json.dump(timing, open(os.path.join(ROOT, "script", "caption_timing.json"), "w"), indent=1)
    print("narration.wav written; captions re-timed in script/caption_timing.json")


def run(script, candidates=False):
    (globals()["candidates"] if candidates else scenes)(script)
