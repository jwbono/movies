"""The score, synthesized in numpy. A minor. Cues are placed from the same scene timings the
picture uses (script/scenes.yaml), so music and picture can't drift apart.

  drone   additive 'cello' (A2 + E3), slow vibrato, bow noise
  wind    filtered noise with gusts (Scene 1)
  plucks  Karplus-Strong; Scene 2 one note per 100 miles walked; Scene 4 counterpoint as packs appear
  swell   lush A-major pads (6A), then detuned and thinned as the confounders arrive (6B)
  ping    collar telemetry chirp, every ~2 s while a collared wolf is being tracked (S0, S2, S5b, S7)
  silence under the state-line pulse (S2) and the empty valley (S5)
"""
import os
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def midi(n):
    return 440.0 * 2 ** ((n - 69) / 12)


A2, E3, A3, C4, D4, E4, G4, A4, B4, C5, D5, E5 = 45, 52, 57, 60, 62, 64, 67, 69, 71, 72, 74, 76
MOTIF = [E4, A4, C5, B4, A4, E4, G4, A4, D5, C5, B4, G4, A4, E4]


def env_points(n, pts):
    """Piecewise-linear envelope from (time, value) points."""
    t = np.arange(n) / SR
    ts, vs = zip(*pts)
    return np.interp(t, ts, vs).astype(np.float32)


def smooth_env(e, sec=0.25):
    k = int(sec * SR)
    if k < 2: return e
    b, a = signal.butter(1, 1 / (sec * SR / 2) * 0.5)
    return signal.filtfilt(b, a, e).astype(np.float32)


def additive(n, f0, env, partials=14, vib=0.0028, vib_rate=5.1, detune=0.0, bright=1.1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / SR
    v = 1 + vib * np.sin(2 * np.pi * vib_rate * t + rng.uniform(0, 6.28)) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.13 * t))
    if np.ndim(detune) or detune:
        v = v * 2 ** (np.asarray(detune) / 1200)
    phase = 2 * np.pi * np.cumsum(f0 * v) / SR
    out = np.zeros(n, np.float32)
    for k in range(1, partials + 1):
        if f0 * k > 9000: break
        amp = (1 / k) ** bright * (1.0 + 0.6 * np.exp(-((k - 4) ** 2) / 6))   # cello-ish formant bump
        out += (amp * np.sin(k * phase + rng.uniform(0, 6.28))).astype(np.float32)
    return out * env


def pluck(f, dur=2.8, bright=0.5, seed=0):
    rng = np.random.default_rng(seed)
    n = int(dur * SR); N = max(2, int(SR / f))
    buf = rng.uniform(-1, 1, N)
    b, a = signal.butter(1, bright)
    buf = signal.lfilter(b, a, buf)
    out = np.zeros(n)
    idx = 0
    decay = 0.996
    for i in range(n):
        out[i] = buf[idx]
        nxt = (idx + 1) % N
        buf[idx] = decay * 0.5 * (buf[idx] + buf[nxt])
        idx = nxt
    out *= np.exp(-np.arange(n) / SR * 1.1)
    return out.astype(np.float32)


_PL = {}
def pluck_c(note, seed=0):
    k = (note, seed % 3)
    if k not in _PL:
        _PL[k] = pluck(midi(note), seed=seed)
    return _PL[k]


def place(buf, x, t, gain=1.0):
    i = int(t * SR)
    if i >= len(buf): return
    j = min(len(buf), i + len(x))
    buf[i:j] += gain * x[: j - i]


def chirp():
    """Collar telemetry ping: a short bright sine with a falling pitch and two echoes."""
    n = int(0.9 * SR); t = np.arange(n) / SR
    f = 2650 * (1 - 0.06 * np.clip(t / 0.09, 0, 1))
    x = np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t / 0.035) * (t < 0.12)
    out = x.copy()
    for d, g in ((0.21, 0.35), (0.42, 0.12)):
        k = int(d * SR); out[k:] += g * x[: n - k]
    return out.astype(np.float32)


def wind(n, seed=1):
    rng = np.random.default_rng(seed)
    w = rng.normal(0, 1, n).astype(np.float32)
    b, a = signal.butter(2, [180 / (SR / 2), 900 / (SR / 2)], "band")
    w = signal.lfilter(b, a, w).astype(np.float32)
    t = np.arange(n) / SR
    gust = 0.55 + 0.45 * np.sin(2 * np.pi * 0.07 * t) * np.sin(2 * np.pi * 0.023 * t + 1)
    return w * gust.astype(np.float32)


def reverb(x, sec=3.2, wet=0.32, seed=5):
    rng = np.random.default_rng(seed)
    n = int(sec * SR)
    ir = rng.normal(0, 1, n) * np.exp(-np.arange(n) / SR * (6.9 / sec))
    b, a = signal.butter(1, 4000 / (SR / 2))
    ir = signal.lfilter(b, a, ir); ir /= np.sqrt(np.sum(ir ** 2))
    y = signal.oaconvolve(x, ir)[: len(x)]
    return (1 - wet) * x + wet * y.astype(np.float32)


def build(script):
    import sys
    sys.path.insert(0, ROOT)
    starts, total = {}, 0.0
    scs = {}
    for sc in script["scenes"]:
        starts[sc["id"]] = total; scs[sc["id"]] = sc; total += sc["duration"]
    n = int(total * SR) + SR
    S = lambda sid, key: starts[sid] + scs[sid]["beats"][key]
    s0, s2, s4, s5, s5b, s6, s7 = (starts[k] for k in ("s0", "s2", "s4", "s5", "s5b", "s6", "s7"))
    end = starts["end"]

    # ---------- drone envelope (silences are hard requirements)
    dpts = [(0, 0), (s0 + 2, 0.0), (s0 + 6, 0.3), (S("s0", "cross") - 0.3, 0.3), (S("s0", "cross"), 0.08),
            (S("s0", "title") - 0.5, 0.15), (S("s0", "title") + 1.5, 0.5), (starts["s1"] - 0.5, 0.2), (starts["s1"] + 2, 0.0),
            (S("s2", "leave") - 3, 0), (S("s2", "leave") + 4, 0.55),
            (S("s2", "cross") - 0.4, 0.55), (S("s2", "cross"), 0.0), (S("s2", "pulse_end"), 0.0),
            (S("s2", "pulse_end") + 2.5, 0.5), (starts["s3"], 0.45), (s4, 0.5), (S("s4", "yow_off"), 0.6),
            (S("s4", "yow_off") + 4, 0.35), (s5, 0.45), (S("s5", "empty") - 2.5, 0.4), (S("s5", "empty"), 0.0),
            (s5b - 0.01, 0.0), (s5b + 3, 0.3), (S("s5b", "la") - 0.3, 0.35), (S("s5b", "la"), 0.1),
            (S("s5b", "turn"), 0.1), (S("s5b", "turn") + 3, 0.3), (s6 - 1, 0.2), (s6 + 0.5, 0.0),
            (S("s6", "journal") - 2, 0.0), (S("s6", "journal") + 3, 0.35), (s7, 0.4), (S("s7", "south"), 0.35),
            (end, 0.4), (end + 8, 0.25), (total, 0.0)]
    denv = smooth_env(env_points(n, dpts), 0.2) * 0.22
    music = additive(n, midi(A2), denv * 0.5, seed=1) + additive(n, midi(E3), denv * 0.22, seed=2, vib=0.0032)
    music += additive(n, midi(A3), denv * 0.08, seed=3, partials=8)
    # bow noise
    rng = np.random.default_rng(9)
    bn = rng.normal(0, 1, n).astype(np.float32)
    b, a = signal.butter(2, [300 / (SR / 2), 2500 / (SR / 2)], "band")
    music += signal.lfilter(b, a, bn).astype(np.float32) * denv * 0.01

    # ---------- wind (Scene 1, thinning into Scene 2)
    wenv = smooth_env(env_points(n, [(0, 0), (s0 + 2, 0.18), (starts["s1"], 0.22), (starts["s1"] + 1.5, 0.5), (starts["s2"] - 2, 0.55), (starts["s2"] + 6, 0.12),
                                      (S("s2", "cross"), 0.1), (S("s2", "pulse_end"), 0.1), (starts["s3"], 0.0), (total, 0)]), 0.3)
    music += wind(n) * wenv * 0.6

    # ---------- Scene 2: one plucked note per 100 miles walked
    from scenes import s2 as S2
    st2 = S2.setup(scs["s2"])
    lastm, k = 0, 0
    for f in range(int(scs["s2"]["duration"] * 30)):
        tt = f / 30
        if scs["s2"]["beats"]["cross"] - 0.3 <= tt < scs["s2"]["beats"]["pulse_end"] + 0.5:
            continue   # silence under the state-line pulse
        dist = S2.state(tt, scs["s2"], st2)[4]
        try:
            m = int(dist.replace(",", "").split()[0].rstrip("+"))
        except ValueError:
            continue
        if "+" in dist.split()[0] and m == 1000 and lastm >= 1000:
            continue
        while m >= lastm + 100:
            lastm += 100
            note = MOTIF[k % len(MOTIF)]; k += 1
            place(music, pluck_c(note, k), s2 + tt, 0.55)

    # ---------- Scene 4: counterpoint multiplies as packs light up
    from scenes import s4 as S4
    b4 = scs["s4"]["beats"]
    pack_times = [b4["rogue"] + 0.5, b4["shasta"] + 0.3, b4["lassen"] + 1.6, b4["whaleback"] + 1.6]
    for p in S4.__dict__["WD"].PACKS:
        if p["name"] in ("Shasta", "Lassen", "Whaleback", "Yowlumni"): continue
        for f in range(int(b4["others"] * 30), int(b4["pups"] * 30)):
            if S4.year_at(f / 30) >= p["y0"] - 0.35:
                pack_times.append(f / 30); break
    pack_times.append(b4["yow"] + 3.5)
    pack_times.sort()
    for i, tt in enumerate(pack_times):
        voices = 1 + min(3, i // 3)
        base = MOTIF[i % len(MOTIF)]
        for v in range(voices):
            nt = base + [0, -5, 3, -12][v]
            place(music, pluck_c(nt, i + v), s4 + tt + v * 0.19, 0.45 / (1 + 0.3 * v))
    # a slow descending line under mange, then the lone walker
    for j, nt in enumerate([A4, G4, E4, D4]):
        place(music, pluck_c(nt, 40 + j), s4 + b4["yow_off"] + j * 0.9, 0.35)

    # ---------- Scene 5b: her walk south, the county line, the turn
    b5 = scs["s5b"]["beats"]
    for j, nt in enumerate([E4, D4, C4, B4 - 12, A3, G4 - 12, A3]):
        place(music, pluck_c(nt, 50 + j), s5b + 2.5 + j * 2.7, 0.4)
    for j, nt in enumerate([A3, C4, E4]):
        place(music, pluck_c(nt, 60 + j), s5b + b5["la"] + j * 0.5, 0.5)
    for j, nt in enumerate([E4, G4, A4, D5]):
        place(music, pluck_c(nt, 64 + j), s5b + b5["turn"] + 0.5 + j * 1.3, 0.4)

    # ---------- Scene 6A: the lush major swell; 6B: detuned and thinned
    b6 = scs["s6"]["beats"]
    chords = [(0.0, [A3, 61, E4, A4, 73]), (6.5, [D4 - 12, 62, 66, 69, 74]), (12.5, [E3, 59, 64, 68, 71]), (17.5, [A3, 61, 64, 69, 76])]
    t6 = np.arange(n) / SR - s6
    swell = np.zeros(n, np.float32)
    sw_env = smooth_env(env_points(n, [(s6, 0), (s6 + 2, 0.05), (s6 + b6["chain0"], 0.35), (s6 + b6["chain1"], 0.85),
                                       (s6 + b6["rewind0"], 0.9), (s6 + b6["rewind1"], 0.0), (total, 0)]), 0.15)
    # tape-stop pitch slide during the rewind
    slide = np.where(t6 < b6["rewind0"], 0, -1200 * np.clip((t6 - b6["rewind0"]) / (b6["rewind1"] - b6["rewind0"]), 0, 1) ** 2)
    for ci, (c0, notes) in enumerate(chords):
        c1 = chords[ci + 1][0] if ci + 1 < len(chords) else b6["rewind1"]
        e = smooth_env(env_points(n, [(s6 + c0 - 0.01, 0), (s6 + c0 + 1.2, 1), (s6 + c1, 1), (s6 + c1 + 1.5, 0)]), 0.2)
        i0, i1 = int((s6 + c0 - 0.1) * SR), int((s6 + c1 + 1.6) * SR)
        ee = (e * sw_env)[i0:i1] * 0.07
        for vi, nt in enumerate(notes):
            for dt_ in (-7, 0, 7):
                swell[i0:i1] += additive(i1 - i0, midi(nt), ee, partials=9, bright=1.4, detune=slide[i0:i1] + dt_, seed=ci * 31 + vi * 3 + dt_ + 10, vib=0.002)
    # 6B: the same A-major chord, thinning and drifting out of tune as each confounder lands
    conf_times = [b6["conf0"] + 0.5 + i * 1.4 for i in range(4)] + [b6["hydro"]]
    notes = [A3, 61, E4, A4, 73]
    for vi, nt in enumerate(notes):
        drop = conf_times[min(vi, 4)] + 1.5
        e = smooth_env(env_points(n, [(s6 + b6["rewind1"] + 0.5, 0), (s6 + b6["conf0"] + 1, 0.55), (s6 + drop, 0.5),
                                      (s6 + drop + 2.5, 0.0 if vi < 4 else 0.25), (s6 + b6["aspen0"], 0.0), (total, 0)]), 0.2)
        drift = np.clip((t6 - b6["conf0"]) / (b6["aspen0"] - b6["conf0"]), 0, 1) * (vi - 2) * 22
        i0, i1 = int((s6 + b6["rewind1"]) * SR), int((s6 + b6["aspen0"] + 0.5) * SR)
        swell[i0:i1] += additive(i1 - i0, midi(nt), e[i0:i1] * 0.06, partials=7, bright=1.6, detune=drift[i0:i1], seed=200 + vi, vib=0.004)
    music += swell

    # ---------- Scene 7: the lone motif, unresolved
    b7 = scs["s7"]["beats"]
    for j, nt in enumerate([E4, A4, C5, B4, G4, A4, B4, D5]):
        place(music, pluck_c(nt, 70 + j), s7 + b7["ticks0"] + j * 1.75, 0.42)
    for j, nt in enumerate([E4, A4, C5, B4, D5]):          # ends on D: unresolved
        place(music, pluck_c(nt, 80 + j), s7 + b7["south"] + 2 + j * 2.6, 0.45)
    place(music, pluck_c(A3, 99), end + 0.4, 0.4)

    # ---------- collar pings: tracked wolves only
    ping = chirp()
    windows = [(s0 + 1.5, S("s0", "title") + 2.0, 2.0), (S("s2", "leave"), S("s2", "home") + 1, 2.2),
               (s5b + 0.8, starts["s6"] - 1.0, 2.0), (S("s7", "south"), end - 1.0, 2.6)]
    for t0, t1, per in windows:
        tt = t0
        while tt < t1:
            g = 0.16 * min(1.0, (tt - t0) / 2 + 0.4) * min(1.0, (t1 - tt) / 3 + 0.2)
            place(music, ping, tt, g)
            tt += per
    place(music, ping, S("s0", "cross"), 0.3)          # the ping from California
    place(music, ping, S("s5b", "la"), 0.3)

    # enforce silences exactly (nothing rings through them)
    for t0, t1 in ((S("s2", "cross") + 0.15, S("s2", "pulse_end") - 0.2), (S("s5", "empty") + 0.4, s5b - 0.05)):
        i0, i1 = int(t0 * SR), int(t1 * SR)
        g = np.ones(n, np.float32)
        r = int(0.35 * SR)
        g[i0:i1] = 0
        g[max(0, i0 - r):i0] = np.linspace(1, 0, min(r, i0))
        g[i1:i1 + r] = np.linspace(0, 1, r)
        music *= g
    wet = reverb(music)
    for t0, t1 in ((S("s2", "cross") + 0.15, S("s2", "pulse_end") - 0.2), (S("s5", "empty") + 0.4, s5b - 0.05)):
        i0, i1 = int(t0 * SR), int(t1 * SR)
        fade = np.linspace(1, 0, int(0.8 * SR)).astype(np.float32)
        wet[i0:i0 + len(fade)] *= fade
        wet[i0 + len(fade):i1] = 0
    # stereo: slight decorrelation
    d = int(0.011 * SR)
    L = wet; R = np.concatenate([np.zeros(d, np.float32), wet[:-d]]) * 0.97 + 0.03 * wet
    st = np.stack([L, R], -1)
    st = st[: int(total * SR)]
    st /= np.max(np.abs(st)) + 1e-9
    st *= 0.6
    os.makedirs(os.path.join(ROOT, "music"), exist_ok=True)
    p = os.path.join(ROOT, "music", "score.wav")
    wavfile.write(p, SR, (st * 32767).astype(np.int16))
    print(p, f"{total:.1f}s")


def build_from_slices(script, stem):
    """Score for an alternate cut that reuses v2 scenes: slice the v2 score (music/score.wav) at each
    segment's source scene and offset; intertitle cards sit in silence."""
    import yaml
    base = yaml.safe_load(open(os.path.join(ROOT, "script", "scenes.yaml")))
    starts, t = {}, 0.0
    for sc in base["scenes"]:
        starts[sc["id"]] = t; t += sc["duration"]
    sr, src = wavfile.read(os.path.join(ROOT, "music", "score.wav"))
    src = src.astype(np.float32) / 32767
    parts = []
    for sc in script["scenes"]:
        n = int(round(sc["duration"] * SR))
        mod = sc.get("module", sc["id"])
        if mod not in starts:
            # intertitle: the score drops out, the collar keeps pinging
            seg = np.zeros(n, np.float32)
            ping = chirp()
            per, t0 = sc.get("ping_period", 2.0), sc.get("ping_start", 0.45)
            tt = t0
            while tt < sc["duration"] - 0.3:
                place(seg, ping, tt, sc.get("ping_gain", 0.16))
                tt += per
            seg = reverb(seg, sec=2.6, wet=0.35)
            fo = int(0.25 * SR); seg[n - fo:] *= np.linspace(1, 0, fo)
            d = int(0.011 * SR)
            R = np.concatenate([np.zeros(d, np.float32), seg[:-d]]) * 0.97 + 0.03 * seg
            st_ = np.stack([seg, R], -1); st_ *= sc.get("ping_peak", 0.12) / (np.abs(st_).max() + 1e-9)
            parts.append(st_); continue
        i0 = int(round((starts[mod] + sc.get("offset", 0)) * SR))
        seg = src[i0:i0 + n].copy()
        if len(seg) < n: seg = np.concatenate([seg, np.zeros((n - len(seg), 2), np.float32)])
        fi, fo = int(sc.get("audio_fade_in", 0.04) * SR), int(sc.get("audio_fade_out", 0.6) * SR)
        seg[:fi] *= np.linspace(0, 1, fi)[:, None]
        seg[n - fo:] *= np.linspace(1, 0, fo)[:, None]
        parts.append(seg)
    out = np.concatenate(parts)
    p = os.path.join(ROOT, "music", f"score_{stem}.wav")
    wavfile.write(p, SR, (np.clip(out, -1, 1) * 32767).astype(np.int16))
    print(p, f"{len(out) / SR:.1f}s")
