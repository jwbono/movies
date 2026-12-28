"""Join the acts into one rough cut (silent, half resolution).

  python -m v2.cut            # render every act in parallel, then join
  python -m v2.cut join       # join existing previews only
Acts hand off visually (each ends on the frame the next begins from); a short crossfade covers the seam.
"""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "v2", "out")
ACTS = [("act1", "act1_preview.mp4"), ("act2", "act2_preview.mp4"), ("act3", "act3_preview.mp4"),
        ("act4", "act4_preview_auto.mp4"), ("act5", "act5_preview.mp4")]
XF = 0.5


def render():
    procs = [subprocess.Popen([sys.executable, "-m", f"v2.{a}", "anim"], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT) for a, _ in ACTS]
    for (a, _), p in zip(ACTS, procs):
        out = p.communicate()[0].decode()
        if p.returncode: raise SystemExit(f"{a} failed:\n{out[-2000:]}")
        print(a, out.strip().splitlines()[-1])


def dur(p):
    return float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                          "-of", "csv=p=0", p]).decode())


def join():
    files = [os.path.join(OUT, f) for _, f in ACTS]
    ds = [dur(f) for f in files]
    args = ["ffmpeg", "-y", "-loglevel", "error"]
    for f in files: args += ["-i", f]
    chain, prev, t = [], "[0:v]", 0.0
    for k in range(1, len(files)):
        t += ds[k - 1] - XF
        lab = f"[v{k}]"
        chain.append(f"{prev}[{k}:v]xfade=transition=fade:duration={XF}:offset={t:.3f}{lab}")
        prev = lab
    p = os.path.join(OUT, "belief_weather_v2_roughcut.mp4")
    args += ["-filter_complex", ";".join(chain), "-map", prev, "-c:v", "libx264", "-crf", "21", "-pix_fmt", "yuv420p", p]
    subprocess.check_call(args)
    print(p, f"{dur(p):.1f}s", "acts:", [round(d, 1) for d in ds])


if __name__ == "__main__":
    if sys.argv[1:2] != ["join"]: render()
    join()
