"""Text-collision QA: re-draws frames with text() instrumented and reports any two visible text boxes
that overlap, plus text that enters the survey panel's zone from the cloud side (or vice versa).

  python -m v2.layout_qa act4      python -m v2.layout_qa act5
"""
import sys, collections
import numpy as np
from v2 import act1, act2, act3, act4, act5
import lib.core as core

BOXES = []
_orig = core.text


def _logged(ctx, s, x, y, size=30, color=core.INK, alpha=1.0, face=core.SANS, anchor="l", bold=False, track=0.0):
    tw = _orig(ctx, s, x, y, size, color, alpha, face, anchor, bold, track)
    if tw and alpha > 0.05:
        x0 = x - (tw / 2 if anchor == "c" else tw if anchor == "r" else 0)
        BOXES.append((x0, y - 0.78 * size, x0 + tw, y + 0.22 * size, s))
    return tw


def overlaps(boxes, pad=4):
    out = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            if a[0] < b[2] - pad and b[0] < a[2] - pad and a[1] < b[3] - pad and b[1] < a[3] - pad:
                out.append((a[4], b[4]))
    return out


def run(mod, times, zones=()):
    mod.text = _logged
    found = collections.OrderedDict()
    for t, draw in times:
        BOXES.clear(); draw(t)
        for pair in overlaps(BOXES):
            found.setdefault(pair, t)
        for (zx0, zx1, name) in zones:      # a text box straddling a zone edge
            for b in BOXES:
                if b[0] < zx0 < b[2] - 4 or b[0] < zx1 < b[2] - 4:
                    found.setdefault((b[4], f"<{name} edge>"), t)
    return found


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "act4":
        meta, s, dust = act4.load()
        def draw(yf):
            _, ctx = act4.surface(0.25); act4.draw(ctx, meta, s, dust, yf, "auto", 0.25)
        def summ(_):
            _, ctx = act4.surface(0.25); act4.summary(ctx, meta)
        times = [(y, draw) for y in act4.timeline(fps=4)]
        found = run(act4, times, zones=[(act4.PANEL_X - 20, 1900, "panel")]); found.update(run(act4, [(9999.0, summ)]))
    elif which == "act2":
        S = act2.simulate(); F = act2.facts(S)
        def draw(t):
            _, ctx = act2.surface(0.25); act2.draw(ctx, t, S, F)
        found = run(act2, [(t, draw) for t in np.arange(0, act2.DUR, 0.25)])
    elif which == "act3":
        R = act3.simulate(); F = act3.facts(R)
        def draw(t):
            _, ctx = act3.surface(0.25); act3.draw(ctx, t, R, F)
        found = run(act3, [(t, draw) for t in np.arange(0, act3.DUR, 0.25)])
    elif which == "act1":
        x, traj = act1.stream()
        def draw(t):
            _, ctx = act1.surface(0.25); act1.draw(ctx, t, x, traj)
        found = run(act1, [(t, draw) for t in np.arange(0, act1.DUR, 0.25)])
    else:
        d = act5.load(); F = act5.facts(d)
        def draw(t):
            _, ctx = act5.surface(0.25); act5.draw(ctx, t, d, F, 0.25)
        found = run(act5, [(t, draw) for t in np.arange(0, act5.DUR, 0.25)])
    for (a, b), t in found.items():
        print(f"{t:8.2f}  {a[:50]!r}  x  {b[:50]!r}")
    print(len(found), "collisions")
