"""The score, synthesized in numpy (A minor). Cue times come from the same script timings and scene
constants the picture uses, so music and picture can't drift apart.

  drone    additive A2 + E3. Two control curves drive it, taken from the simulations themselves
           where a simulation exists: VARIANCE -> chorus detune + brightness, MEAN -> stereo pan.
             s0: spread and mean of the 50k-agent cloud (cache/s0_pos.npy)
             s1: network energy (cache/s1_ising.json) -> dissonant tritone partial
             s2B: share of dissenters speaking (cache/s2_kuran.npz)
             s4A: DW-NOMINATE dimension-2 spread (data/voteview_stats.json)
  S2       rising cluster during the cascade, resolving in one chord at "Nobody saw it coming"
  S3       periodic pulse (the thermostat's cycle) + a tick per midterm bar
  S4       three voices -> two -> unison as the second dimension collapses
  S6       near-silence
  S7       a fourth, bright voice enters (gold) and is left unresolved
"""
import json, os, sys
import numpy as np
from scipy import signal
from scipy.io import wavfile

SR = 48000
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def midi(n): return 440.0 * 2 ** ((n - 69) / 12)


def curve(n, pts):
    t = np.arange(n, dtype=np.float32) / SR
    ts, vs = zip(*sorted(pts))
    return np.interp(t, ts, vs).astype(np.float32)


def smooth(e, sec):
    b, a = signal.butter(1, 1 / (sec * SR))
    return signal.filtfilt(b, a, e).astype(np.float32)


def additive(n, f0, env, partials=12, bright=1.2, detune=0.0, vib=0.002, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float32) / SR
    v = 1 + vib * np.sin(2 * np.pi * (4.7 + rng.uniform(0, 0.6)) * t + rng.uniform(0, 6.28))
    v = v * 2 ** (np.asarray(detune, np.float32) / 1200)
    f = f0 * v if np.ndim(f0) == 0 else f0 * v
    ph = (2 * np.pi * np.cumsum(f, dtype=np.float64) / SR)
    out = np.zeros(n, np.float32)
    fmax = float(np.max(f0)) if np.ndim(f0) else f0
    for k in range(1, partials + 1):
        if fmax * k > 9000: break
        out += np.float32((1 / k) ** bright) * np.sin(k * ph + rng.uniform(0, 6.28)).astype(np.float32)
    return out * env


def tone(f, dur, att=0.01, rel=None, bright=1.6, partials=8, seed=0):
    n = int(dur * SR); t = np.arange(n) / SR
    env = np.minimum(1, t / att) * np.exp(-t / (rel or dur / 3))
    return additive(n, f, env.astype(np.float32), partials=partials, bright=bright, vib=0.0, seed=seed)


def place(buf, x, t, g=1.0):
    i = int(t * SR)
    if i < 0 or i >= len(buf): return
    j = min(len(buf), i + len(x)); buf[i:j] += g * x[: j - i]


def reverb(x, sec=3.5, wet=0.35, seed=5):
    rng = np.random.default_rng(seed)
    m = int(sec * SR)
    ir = rng.normal(0, 1, m) * np.exp(-np.arange(m) / SR * (6.9 / sec))
    b, a = signal.butter(1, 3500 / (SR / 2)); ir = signal.lfilter(b, a, ir); ir /= np.sqrt(np.sum(ir ** 2))
    return ((1 - wet) * x + wet * signal.oaconvolve(x, ir)[: len(x)]).astype(np.float32)


def controls(starts, scs, n):
    """variance (0..1) and mean (-1..1) of the belief field over the film."""
    var_pts, mean_pts, tension_pts = [(0, 0.3)], [(0, 0.0)], [(0, 0.0)]
    s0 = starts["s0"]
    pos = np.load(os.path.join(ROOT, "cache", "s0_pos.npy"), mmap_mode="r")
    idx = np.arange(0, pos.shape[1], 25)
    v = []
    for f in range(0, pos.shape[0], 3):
        p = np.asarray(pos[f, idx], np.float32)
        v.append((f / 15.0, float(p[:, 0].std()), float(p[:, 0].mean())))
    sd = np.array([x[1] for x in v]); sd = (sd - sd.min()) / (np.ptp(sd) + 1e-9)
    for (tt, _, m), s in zip(v, sd):
        var_pts.append((s0 + tt, 0.2 + 0.7 * s)); mean_pts.append((s0 + tt, np.clip(m / 0.8, -1, 1)))
    ising = json.load(open(os.path.join(ROOT, "cache", "s1_ising.json")))
    E = np.array(ising["energy"]); E = (E - E.min()) / (np.ptp(E) + 1e-9)
    for f in range(0, len(E), 6):
        tension_pts.append((starts["s1"] + f / ising["fps"], float(E[f])))
        var_pts.append((starts["s1"] + f / ising["fps"], 0.3 + 0.4 * float(E[f])))
    tension_pts.append((starts["s2"], 0.0))
    from scenes import s2 as S2
    k = np.load(os.path.join(ROOT, "cache", "s2_kuran.npz"))
    flip, priv = k["flip_step"], k["private"]
    for tt in np.arange(S2.T_B, scs["s2"]["duration"], 0.5):
        st = (tt - S2.T_SPARK) / S2.STEP_S
        share = float(((flip >= 0) & (flip <= st))[priv].mean())
        var_pts.append((starts["s2"] + tt, 0.2 + 0.7 * share)); mean_pts.append((starts["s2"] + tt, -0.5 + share))
    mean_pts.append((starts["s3"], 0.0))
    from scenes import s4 as S4
    stats = {s["congress"]: s for s in json.load(open(os.path.join(ROOT, "data", "voteview_stats.json")))}
    for c in range(S4.C0, S4.C1 + 1):
        tt = S4.T_A0 + (c - S4.C0) / (S4.C1 - S4.C0) * (S4.T_A1 - S4.T_A0)
        var_pts.append((starts["s4"] + tt, float(np.clip((stats[c]["sd2"] - 0.3) / 0.28, 0, 1))))
    var_pts += [(starts["s5"], 0.25), (starts["s6"], 0.15), (starts["s7"], 0.35), (starts["end"], 0.3)]
    return (smooth(curve(n, var_pts), 0.4), smooth(curve(n, mean_pts), 0.6), smooth(curve(n, tension_pts), 0.3))


def build(script):
    sys.path.insert(0, ROOT)
    starts, scs, total = {}, {}, 0.0
    for sc in script["scenes"]:
        starts[sc["id"]] = total; scs[sc["id"]] = sc; total += sc["duration"]
    n = int(total * SR) + SR
    VAR, MEAN, TEN = controls(starts, scs, n)
    S = starts
    # overall drone level: near-silence in s6, fade at the end
    lvl = smooth(curve(n, [(0, 0), (3, 0.8), (S["s6"] - 1, 0.8), (S["s6"] + 2, 0.08), (S["s7"] - 1, 0.08),
                           (S["s7"] + 3, 0.75), (S["end"], 0.6), (total - 2, 0.3), (total, 0)]), 0.3)
    det = 4 + 22 * VAR
    L = np.zeros(n, np.float32); R = np.zeros(n, np.float32)
    for f0, g, sd in ((midi(45), 0.5, 1), (midi(52), 0.25, 2)):
        a = additive(n, f0, lvl * g, detune=+det, seed=sd)
        b = additive(n, f0, lvl * g, detune=-det, seed=sd + 10)
        hi = additive(n, f0 * 2, lvl * g * 0.35 * VAR, partials=10, bright=0.9, seed=sd + 20)
        pl, pr = np.sqrt(0.5 * (1 - 0.6 * MEAN)), np.sqrt(0.5 * (1 + 0.6 * MEAN))
        L += (a + 0.6 * b + hi) * pl; R += (0.6 * a + b + hi) * pr
    # s1: dissonance = network energy (a tritone over the root, D#3)
    tt_ = additive(n, midi(51), lvl * 0.22 * TEN ** 1.5, partials=6, seed=31)
    L += tt_; R += tt_
    mono = np.zeros(n, np.float32)
    # s2: rising cluster during the cascade, resolving in one chord
    from scenes import s2 as S2
    c0, c1 = S["s2"] + S2.T_SPARK - 2.0, S["s2"] + S2.T_NOBODY
    m = int((c1 - c0) * SR); t = np.arange(m) / SR; x = t / t[-1]
    env = (x ** 1.6 * 0.6).astype(np.float32)
    for j, base in enumerate((57, 58, 59, 60, 61)):        # semitone cluster, gliding up a fourth
        f = midi(base) * 2 ** (5 * x ** 2 / 12)
        place(mono, additive(m, f.astype(np.float32), env * 0.16, partials=5, bright=1.4, seed=40 + j), c0)
    for j, nt in enumerate((57, 61, 64, 69, 45)):          # A major: the cascade lands
        place(mono, tone(midi(nt), 7.0, att=0.02, rel=2.8, seed=50 + j), c1, 0.22)
    # s3: pulse with the thermostat's 4.5 s cycle + a tick per bar
    from scenes import s3 as S3
    for k in range(int(S3.T_CLOUD_OFF // 4.5) + 1):
        place(mono, tone(midi(33), 1.4, att=0.03, rel=0.45, partials=4, seed=60), S["s3"] + 1.0 + k * 4.5, 0.6)
    for i in range(23):
        last = i == 22
        place(mono, tone(midi(81 if not last else 80), 0.25, att=0.002, rel=0.05, partials=3, seed=61), S["s3"] + S3.T_BARS0 + i * S3.BAR_DT, 0.25 if not last else 0.35)
    # s4: three voices -> two -> unison, following the Congress timeline
    from scenes import s4 as S4
    a0, a1 = S["s4"] + S4.T_A0, S["s4"] + S4.T_B0 + 4
    m = int((a1 - a0) * SR); x = np.arange(m) / m
    env = (np.minimum(1, x * 8) * np.minimum(1, (1 - x) * 6)).astype(np.float32) * 0.13
    mid = 0.45
    for j, (start, end) in enumerate(((64, 57), (60, 57), (57, 57))):
        k2 = np.clip(x / mid, 0, 1) if j == 0 else np.clip((x - mid * 0.6) / (0.75 - mid * 0.6), 0, 1)
        k2 = k2 * k2 * (3 - 2 * k2)
        f = midi(start) * 2 ** ((end - start) * k2 / 12)
        place(mono, additive(m, f.astype(np.float32), env, partials=7, bright=1.3, vib=0.003, seed=70 + j), a0)
    # s5: slow pad, A minor -> C major (minds changing)
    for j, nt in enumerate((57, 60, 64)):
        place(mono, tone(midi(nt), 20.0, att=4.0, rel=9.0, partials=6, seed=80 + j), S["s5"] + 4, 0.09)
    for j, nt in enumerate((55, 60, 64)):
        place(mono, tone(midi(nt), 20.0, att=4.0, rel=9.0, partials=6, seed=83 + j), S["s5"] + 30, 0.09)
    # s6: near-silence: one high sine, very quiet
    place(mono, tone(midi(88), 30.0, att=6.0, rel=12.0, partials=1, seed=90), S["s6"] + 8, 0.03)
    # s7: the fourth, bright voice (B4 over A): enters with the gold node, never resolves
    from scenes import s7 as S7
    g0 = S["s7"] + S7.T_NODE
    m = int((total - g0) * SR); x = np.arange(m) / SR
    env = (np.minimum(1, x / 3.0) * np.clip((total - g0 - x) / 6.0, 0, 1)).astype(np.float32) * 0.09
    place(mono, additive(m, midi(83), env, partials=9, bright=0.8, vib=0.004, seed=95), g0)
    place(mono, additive(m, midi(76), env * 0.6, partials=6, bright=1.1, seed=96), g0 + 10)
    L += mono; R += mono
    L, R = reverb(L, seed=5), reverb(R, seed=6)
    st = np.stack([L, R], -1)[: int(total * SR)]
    st /= np.max(np.abs(st)) + 1e-9
    st *= 0.7
    os.makedirs(os.path.join(ROOT, "music"), exist_ok=True)
    p = os.path.join(ROOT, "music", "score.wav")
    wavfile.write(p, SR, (st * 32767).astype(np.int16))
    print(p, f"{total:.1f}s")
