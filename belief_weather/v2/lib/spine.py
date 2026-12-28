"""The visual spine shared by every act.

Rules (see NOTES.md, "visual spine"):
  - one dot = one person; its colour = their belief (blue .. coral), in every act
  - GOLD only for something arriving from outside: news, a nudge, a shock, an event
  - grey bands = the middle 80%; time runs left to right; 'for' is up
  - the ladder (bottom right) says which rung of the climb we're on
"""
import numpy as np
from lib.core import *

RUNGS = [("one mind", "1 person"), ("a network", "260 people"), ("a population", "2,000 people · 60 years"),
         ("the US", "~250M adults · 1952–2024"), ("history", "1789–2025 → 12,500 years")]
LADDER_X1, LADDER_Y = 1856, 1004


def ladder(ctx, pos, alpha=1.0):
    """pos: rung index, fractional while moving between rungs (e.g. 1.4 = sliding from 'a network' to 'a population')."""
    font(ctx, 24, SANS)
    gap = 30
    ws = [text_w(ctx, nm, 24, SANS) for nm, _ in RUNGS]
    x = LADDER_X1 - sum(ws) - gap * (len(ws) - 1)
    xs = []
    for i, (nm, _) in enumerate(RUNGS):
        k = clamp(1 - abs(pos - i))                       # 1 on the current rung
        col = tuple(lerp(np.array(hexc(DIM)[:3]), np.array(hexc(INK)[:3]), 0.25 + 0.75 * k)) + (1.0,)
        text(ctx, nm, x, LADDER_Y, 24, col, alpha, SANS)
        xs.append((x, ws[i])); x += ws[i] + gap
        if i < len(RUNGS) - 1:
            text(ctx, "›", x - gap / 2, LADDER_Y, 24, DIM, alpha, SANS, anchor="c")
    # underline slides with pos; the current rung's scale is written beneath
    i0 = int(np.floor(clamp(pos, 0, len(RUNGS) - 1))); i1 = min(i0 + 1, len(RUNGS) - 1); f = clamp(pos - i0)
    ux = lerp(xs[i0][0], xs[i1][0], f); uw = lerp(xs[i0][1], xs[i1][1], f)
    line(ctx, ux, LADDER_Y + 10, ux + uw, LADDER_Y + 10, INK, 0.8 * alpha, 2)
    near = int(round(clamp(pos, 0, len(RUNGS) - 1)))
    sa = alpha * clamp(1 - 2 * abs(pos - near))
    if sa > 0: text(ctx, RUNGS[near][1], LADDER_X1, LADDER_Y + 40, 22, MUTED, sa, MONO, anchor="r")


def person_col(b, scale=0.6):
    """the one colour rule: belief -> blue .. coral."""
    return diverge1(float(np.clip(b / scale, -1, 1)))


# 40 communities laid out as a grid of tiles: Act II ends on it, Act III begins on it
GRID_COLS, GRID_ROWS = 8, 5
GRID_X0, GRID_Y0, TILE_W, TILE_H, GAP_X, GAP_Y = 150, 250, 172, 100, 30, 30
HOME_TILE = 19                                   # Act II's network lands here (col 3, row 2)


def tile_rect(c):
    col, row = c % GRID_COLS, c // GRID_COLS
    return GRID_X0 + col * (TILE_W + GAP_X), GRID_Y0 + row * (TILE_H + GAP_Y), TILE_W, TILE_H
