"""Scene 7 — The experiment nobody designed. Map + small multiples: one row per drainage, an ember
tick in the year a pack settles there. Staggered arrival; the caveat; the empty southern Sierra."""
from lib.core import *
from lib import wolfdata as WD

Y0, Y1 = 2014, 2027
# illustrative relative prey availability per row (for the caveat jitter); not data
DEER = {"Shasta": 0.5, "Lassen": 0.8, "Whaleback": 0.7, "Harvey": 0.6, "Beyem Seyo": 0.4, "Yowlumni": 0.5,
        "Ice Cave": 0.9, "Diamond": 0.7, "Ashpan": 0.6, "Grizzly": 0.8, "Tunnison": 0.5, "Interstate": 0.4,
        "Whitehorse": 0.6, "Long Valley": 0.5}


def setup(sc):
    rows = sorted(WD.PACKS, key=lambda p: (p["y0"], -p["ll"][1]))
    walk = meander(catmull([(-118.62, 35.75), (-118.35, 36.1), (-118.55, 36.45), (-118.3, 36.75), (-118.45, 37.0)], 40), 0.03, 8)
    return {"rows": rows, "walk": walk, "camA": Cam(-120.2, 38.75, 1.02), "camB": Cam(-118.55, 36.35, 0.36)}


def frame(ctx, t, sc, st, q):
    b = sc["beats"]
    south = smooth(ramp(t, b["south"], b["south"] + 5))
    # map shifts left, then takes over the frame for the southern Sierra
    camA = st["camA"]
    camA_shift = Cam(camA.lon + 3.4 * camA.kmpp / 1.02 * (1 - south), camA.lat, camA.kmpp)
    cam = cam_lerp(camA_shift, st["camB"], south)
    draw_terrain(ctx, cam, ("west", "ncal", "sierra"), 1.0, q)
    draw_water(ctx, cam, 0.5, min_rank=7)
    draw_states(ctx, cam, 0.7)
    rows = st["rows"]
    ra = smooth(ramp(t, b["rows"] - 1.5, b["rows"])) * (1 - south)
    # pack points on the map (approximate), lit when their tick lands
    for i, p in enumerate(rows):
        tt = b["ticks0"] + (b["ticks1"] - b["ticks0"]) * (p["y0"] - 2015) / (2026 - 2015)
        a = smooth(ramp(t, tt, tt + 0.6)) * (1 - 0.8 * south)
        if p["name"] != "Yowlumni":
            a *= 1
        x, y = cam.xy(*p["ll"])
        territory(ctx, x, y, 14 / cam.kmpp, a * 0.9, seed=i, t=t)
        glow_dot(ctx, x, y, 3.8, alpha=a, halo=3)
    # small multiples panel
    if ra > 0.01:
        px0, py0, pw = 980, 222, 700
        rh = 40
        ctx.set_source_rgba(*hexc("#0A0D11", 0.78 * ra)); rounded(ctx, px0 - 300, py0 - 70, pw + 420, rh * len(rows) + 150, 10); ctx.fill()
        for yy in range(2015, 2027, 2):
            x = px0 + (yy - Y0) / (Y1 - Y0) * pw
            ctx.set_source_rgba(*hexc(CONTOUR, ra)); ctx.set_line_width(1)
            ctx.move_to(x, py0 - 20); ctx.line_to(x, py0 + rh * len(rows)); ctx.stroke()
            text(ctx, str(yy), x, py0 - 30, 28, MUTED, ra, MONO, anchor="c")
        cav = smooth(ramp(t, b["caveat"] + 1, b["caveat"] + 3))
        for i, p in enumerate(rows):
            y = py0 + 30 + i * rh
            text(ctx, WD.BASINS[p["name"]], px0 - 24, y + 9, 28, INK, ra * 0.85, SANS_L, anchor="r")
            ctx.set_source_rgba(*hexc(CONTOUR, ra)); ctx.set_line_width(1.4)
            ctx.move_to(px0, y); ctx.line_to(px0 + pw, y); ctx.stroke()
            tt = b["ticks0"] + (b["ticks1"] - b["ticks0"]) * (p["y0"] - 2015) / (2026 - 2015)
            ta = smooth(ramp(t, tt, tt + 0.5)) * ra
            # caveat: ticks lean toward richer prey (illustrative)
            jit = cav * (DEER[p["name"]] - 0.6) * -26 * (1 + 0.3 * math.sin(t * 3 + i))
            x = px0 + (p["y0"] + 0.5 - Y0) / (Y1 - Y0) * pw + jit
            if ta > 0.01:
                ctx.set_source_rgba(*hexc(EMBER, ta)); ctx.set_line_width(4)
                ctx.move_to(x, y - 15); ctx.line_to(x, y + 15); ctx.stroke()
                glow_dot(ctx, x, y, 3, alpha=ta * 0.7, halo=4)
                end = p["y1"]
                xe = px0 + ((end + 1 if end else 2026.8) - Y0) / (Y1 - Y0) * pw
                ctx.set_source_rgba(*hexc(EMBER, 0.35 * ta)); ctx.set_line_width(3)
                ctx.move_to(x, y); ctx.line_to(xe, y); ctx.stroke()
            # deer availability glyph (caveat)
            if cav > 0.01:
                for k in range(int(round(DEER[p["name"]] * 5))):
                    ctx.set_source_rgba(*hexc(BONE, 0.75 * cav * ra)); ctx.arc(px0 + pw + 30 + k * 13, y, 3.6, 0, 6.283); ctx.fill()
        la = smooth(ramp(t, b["ticks1"], b["ticks1"] + 1.2)) * ra
        text(ctx, "staggered arrival", px0 + pw - 10, py0 + rh * len(rows) + 50, 30, EMBER, la, SANS, anchor="r")
        text(ctx, "drainage (approximate)", px0 - 24, py0 - 30, 28, MUTED, ra, SANS_L, anchor="r")
        text(ctx, "prey", px0 + pw + 30, py0 - 30, 28, BONE, cav * ra, SANS_L)
        text(ctx, "prey glyphs and lean: illustrative, not data", px0 - 280, py0 + rh * len(rows) + 50, 28, MUTED, cav * ra, SANS_L)
    # the empty southern Sierra; one dot still walking
    if south > 0.01:
        k = ease(t, b["south"] + 1, sc["duration"])
        head = trail(ctx, cam.xya(st["walk"]), max(k, 0.02), alpha=south, base_alpha=0.35)
        glow_dot(ctx, *head, 7, alpha=south)
        text(ctx, "CA091", head[0] + 18, head[1] - 14, 28, EMBER, south, MONO)
        km = int(120 + 70 * k)
        hud(ctx, [("ID", "CA091"), ("AREA", "S. Sierra"), ("DIST", f"+{km} mi")], south)
        sx, sy = cam.xy(-118.95, 36.0)
        text(ctx, "S O U T H E R N   S I E R R A", sx, sy, 30, MUTED, south * 0.7, SANS_L, anchor="c")
    approx_tag(ctx, 1.0, note="locations, drainages and track approximate")
    vignette(ctx)
    draw_captions(ctx, sc["captions"], t)
    fade_black(ctx, smooth(ramp(t, sc["duration"] - 1.2, sc["duration"])))
