"""Builds the animated ASCII logo for the Hardware Loadout profile page.

    python werkzeug/logo-bewegt.py

Writes profile/logo.svg (desktop) and profile/logo-mobile.svg (phones). Needs Pillow and numpy.
The graphics card on its parachute is a small 3D model, drawn with characters: it sways, and the fans turn.
The terminal look builds on https://github.com/rizk-dev/ascii-profile by UNARO (rizk-dev), MIT, see LICENSE-ascii-profile.txt.
"""
import math
import random
from html import escape
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
NB = "\u00a0"                 # normal spaces collapse inside SVG text
RAMP = ".,-~:;=!*#$@"         # dark to bright
FRAMES, SECONDS = 42, 6.0
SUB = 5                       # sub-pixels per character, so that edges stay calm
ASPECT = 1 / 1.8              # width / height of one character

# materials: number -> css class
DARK, BLUE, GOLD, ORANGE, GREY, RIM = 0, 1, 2, 3, 4, 5   # DARK hides what is behind it
CSS = {BLUE: "B", GOLD: "G", ORANGE: "O", GREY: "F", RIM: "R"}

INFO = [
    ("Website", "hardwareloadout.at"),
    ("YouTube", "@Hardware-Loadout"),
    ("Topic", "graphics cards"),
    ("Tests", "FPS, watts, price"),
    ("Tool", "Frame Loadout"),
    ("License", "GPL-3.0, free"),
]


# ---------- 3D model: every part returns points, normals, material ----------

def part(x, y, z, nx, ny, nz, mat):
    x, y, z, nx, ny, nz, mat = np.broadcast_arrays(x, y, z, nx, ny, nz, mat)
    return np.stack([a.ravel().astype(float) for a in (x, y, z, nx, ny, nz)], 1), mat.ravel().astype(int)


W, H, D = 1.55, 0.56, 0.24    # half size of the card
FAN_X, FAN_R = (-1.0, 0.0, 1.0), 0.47
STEP = 0.012


def card(turn):
    parts = []
    g = lambda a, b: np.arange(a, b + STEP / 2, STEP)
    x, y = np.meshgrid(g(-W, W), g(-H, H))

    # front: golden shroud, blue corner on the right like in the logo, holes for the fans
    r = np.min([np.hypot(x - fx, y) for fx in FAN_X], 0)
    mat = np.where((x > 1.0) & (y > 0.75 * (1.62 - x)) | (x > W - 0.07), BLUE, GOLD)
    mat = np.where((np.abs(y) > H - 0.045) | (np.abs(x) > W - 0.03), RIM, mat)
    keep = r > FAN_R
    parts.append(part(x[keep], y[keep], D, 0, 0, 1, mat[keep]))

    # fans: bright ring, wall of the hole, turning blades, orange hub
    for i, fx in enumerate(FAN_X):
        a = np.arange(0, 2 * np.pi, STEP / FAN_R)
        rr = np.arange(FAN_R - 0.045, FAN_R + 0.012, STEP / 2)
        A, R = np.meshgrid(a, rr)
        parts.append(part(fx + R * np.cos(A), R * np.sin(A), D + 0.012, 0, 0, 1, RIM))
        A, Z = np.meshgrid(a, np.arange(0.02, D, STEP))
        parts.append(part(fx + FAN_R * np.cos(A), FAN_R * np.sin(A), Z, -np.cos(A), -np.sin(A), 0, GREY))
        A, R = np.meshgrid(np.arange(0, 2 * np.pi, STEP / FAN_R / 1.5), np.arange(0.13, FAN_R - 0.05, STEP / 1.5))
        parts.append(part(fx + R * np.cos(A), R * np.sin(A), 0.05, 0, 0, 1, DARK))
        phase = ((A - turn * (1 if i != 1 else -1) + 1.9 * R) * BLADES / (2 * np.pi)) % 1
        blade = phase < 0.58
        tilt = 0.9 * (0.75 - 1.6 * phase[blade])
        AA, RR = A[blade], R[blade]
        parts.append(part(fx + RR * np.cos(AA), RR * np.sin(AA), 0.12 + 0.05 * phase[blade],
                          -np.sin(AA) * tilt, np.cos(AA) * tilt, 0.72, GREY))
        A, R = np.meshgrid(a, np.arange(0, 0.13, STEP / 1.5))
        parts.append(part(fx + R * np.cos(A), R * np.sin(A), 0.19, 0, 0, 1, np.where(R > 0.105, RIM, ORANGE)))

    # top, bottom, sides, back
    x, z = np.meshgrid(g(-W, W), g(-D, D))
    parts.append(part(x, H, z, 0, 1, 0, np.where(np.abs(z) > D - 0.03, RIM, GOLD)))
    parts.append(part(x, -H, z, 0, -1, 0, ORANGE))
    y, z = np.meshgrid(g(-H, H), g(-D, D))
    parts.append(part(W, y, z, 1, 0, 0, BLUE))
    x, y = np.meshgrid(g(-W, W), g(-H, H))
    parts.append(part(x, y, -D, 0, 0, -1, BLUE))
    # slot bracket on the left, with the dark display outputs
    y, z = np.meshgrid(g(-H - 0.12, H + 0.05), g(-D - 0.02, D + 0.02))
    port = (np.abs(z) < 0.12) & ((np.abs(y - 0.2) < 0.13) | (np.abs(y + 0.2) < 0.13))
    parts.append(part(-W - 0.05, y[~port], z[~port], -1, 0, 0, GREY))
    parts.append(part(-W - 0.02, y[port], z[port], -0.25, 0, 0, BLUE))
    y, x = np.meshgrid(g(-H - 0.12, H + 0.05), g(-W - 0.05, -W))
    parts.append(part(x, y, D + 0.02, 0, 0, 1, GREY))
    # golden contacts
    x, y = np.meshgrid(g(-1.05, 0.05), g(-H - 0.13, -H))
    keep = np.abs(x + 0.72) > 0.03
    parts.append(part(x[keep], y[keep], -0.05, 0, 0, 1, GOLD))
    return parts


CHUTE_Y, CHUTE_RX, CHUTE_RY, CHUTE_RZ = 1.30, 1.62, 1.12, 1.05
GORES = 8


def gore_material(az):
    """Blue on the left, gold in the middle, orange on the right; behind it goes on in the same way."""
    k = np.floor(((az + np.pi / GORES) % (2 * np.pi)) / (2 * np.pi / GORES)).astype(int)
    return np.choose(k, [GOLD, ORANGE, ORANGE, GOLD, BLUE, ORANGE, BLUE, BLUE])


def parachute():
    parts = []
    az, el = np.meshgrid(np.arange(-np.pi, np.pi, 0.008), np.arange(0.0, np.pi / 2, 0.008))
    local = ((az + np.pi / GORES) % (2 * np.pi / GORES)) / (2 * np.pi / GORES)   # 0..1 across one gore
    hem = 0.30 * np.sin(np.pi * local) ** 0.8                                     # scalloped lower edge
    keep = (el > hem)
    az, el, local = az[keep], el[keep], local[keep]
    x, y, z = np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)
    seam = np.minimum(local, 1 - local) < 0.045
    mat = np.where(seam, RIM, gore_material(az))
    n = np.stack([x / CHUTE_RX, y / CHUTE_RY, z / CHUTE_RZ], 0)
    n /= np.linalg.norm(n, axis=0)
    parts.append(part(CHUTE_RX * x, CHUTE_Y + CHUTE_RY * y, CHUTE_RZ * z, n[0], n[1], n[2], mat))
    # inside of the canopy
    parts.append(part(0.985 * CHUTE_RX * x, CHUTE_Y + 0.985 * CHUTE_RY * y, 0.985 * CHUTE_RZ * z,
                      -0.35 * n[0], -0.35 * n[1], -0.35 * n[2], np.where(mat == RIM, ORANGE, mat)))
    # cords from the seams to the card
    for k in range(GORES):
        a = (k + 0.5) * 2 * np.pi / GORES
        x0, z0 = CHUTE_RX * np.sin(a), CHUTE_RZ * np.cos(a)
        x1, z1 = np.sign(x0) * (0.55 + 0.45 * abs(np.sin(a))), 0.18 * np.sign(z0)
        t, o = np.meshgrid(np.arange(0, 1, 0.006), np.linspace(-0.018, 0.018, 4))
        parts.append(part(x0 + (x1 - x0) * t + o, CHUTE_Y + (H - CHUTE_Y) * t, z0 + (z1 - z0) * t,
                          0, 0, 1, BLUE if x0 < 0 else ORANGE))
    return parts


BLADES = 6
PIVOT_Y = 2.4                  # the card swings below the top of the parachute
LIGHT = np.array([-0.35, 0.50, 0.80]) / np.linalg.norm([-0.35, 0.50, 0.80])


def render(k, cols, rows):
    """One frame: list of rows, each a list of (character, material)."""
    t = 2 * math.pi * k / FRAMES
    turn = 2 * math.pi * 6 / BLADES * k / FRAMES         # whole blades per loop: no jump at the end
    parts = card(turn) + CHUTE
    P = np.concatenate([p for p, _ in parts])
    M = np.concatenate([m for _, m in parts])
    yaw, roll, tip = 0.55 * math.sin(t), 0.08 * math.sin(t + 0.9), 0.12

    def rot(v, shift):
        x, y, z = v[:, 0], v[:, 1] - shift, v[:, 2]
        x, y = x * math.cos(roll) - y * math.sin(roll), x * math.sin(roll) + y * math.cos(roll)
        x, z = x * math.cos(yaw) + z * math.sin(yaw), z * math.cos(yaw) - x * math.sin(yaw)
        y, z = y * math.cos(tip) - z * math.sin(tip), y * math.sin(tip) + z * math.cos(tip)
        return x, y + shift, z

    x, y, z = rot(P[:, :3], PIVOT_Y)
    nx, ny, nz = rot(P[:, 3:], 0)
    shade = np.clip(nx * LIGHT[0] + ny * LIGHT[1] + nz * LIGHT[2], 0, 1)
    shade = np.where(M == RIM, 0.55 + 0.45 * shade, 0.12 + 0.88 * shade)
    shade = np.where(M == GREY, 0.25 + 0.7 * shade, shade)

    cam = 9.0
    f = cam / (cam - z)
    w, h = cols * SUB, rows * SUB
    unit = w / 3.95                                              # sub-pixels per model unit
    px = np.round(w / 2 + x * f * unit).astype(int)
    py = np.round(h / 2 - (y * f - 0.92) * unit * ASPECT).astype(int)
    ok = (px >= 0) & (px < w) & (py >= 0) & (py < h)
    idx, zz, s, m = (py * w + px)[ok], z[ok], shade[ok], M[ok]
    order = np.argsort(zz, kind="stable")                        # nearest point is written last
    img_s, img_m = np.zeros(w * h), np.zeros(w * h, int)
    img_s[idx[order]] = s[order]
    img_m[idx[order]] = m[order]
    cs = img_s.reshape(rows, SUB, cols, SUB).transpose(0, 2, 1, 3).reshape(rows, cols, -1)
    cm = img_m.reshape(rows, SUB, cols, SUB).transpose(0, 2, 1, 3).reshape(rows, cols, -1)

    out = []
    for r in range(rows):
        line = []
        for c in range(cols):
            hit = cm[r, c] > 0
            n = hit.sum()
            if n < SUB * SUB * 0.22:
                line.append((" ", 0))
                continue
            mat = int(np.bincount(cm[r, c][hit]).argmax())
            v = cs[r, c][cm[r, c] == mat].mean() * min(1, 0.45 + 0.7 * n / SUB / SUB)
            line.append((RAMP[min(11, int(v * 12))], mat))
        out.append(line)
    return out


CHUTE = parachute()


# ---------- lettering from the banner ----------

def lettering(box, cols):
    im = Image.open(ROOT / "profile" / "banner.png").convert("RGB").crop(box)
    a = np.asarray(im).max(2)
    ys, xs = np.where(a > 110)
    im = Image.fromarray(a[ys.min():ys.max() + 1, xs.min():xs.max() + 1])
    rows = max(1, round(cols * im.height / im.width * ASPECT))
    k = 6
    q = np.asarray(im.resize((cols * k, rows * k), Image.LANCZOS), float).reshape(rows, k, cols, k).mean((1, 3)) / 255
    pick = lambda v: " " if v < .14 else random.choice(".:") if v < .35 else random.choice("+=;") if v < .6 else random.choice("01#%$&@8")
    return ["".join(pick(v) for v in line) for line in q]


# ---------- SVG ----------

def run(s, x, y, cw, cls=""):
    """Text on a fixed grid. textLength keeps it in place, whatever monospace font the visitor has."""
    s = s.rstrip()
    lead = len(s) - len(s.lstrip())
    s = s.lstrip()
    if not s:
        return ""
    c = f' class="{cls}"' if cls else ""
    return (f'<text x="{x + lead * cw:.1f}" y="{y:.1f}"{c} textLength="{len(s) * cw:.1f}" '
            f'lengthAdjust="spacingAndGlyphs">{escape(s, quote=False).replace(" ", NB)}</text>')


def art_rows(art):
    """Runs of the same colour, collected per colour so that each frame stays small."""
    by = {}
    for i, line in enumerate(art):
        c = 0
        while c < len(line):
            mat = line[c][1]
            e = c
            while e < len(line) and line[e][1] == mat:
                e += 1
            if mat:
                chars = escape("".join(ch for ch, _ in line[c:e]), quote=False)
                by.setdefault(mat, []).append(f'<text x="{c * 10}" y="{i * 18}" textLength="{(e - c) * 10}">{chars}</text>')
            c = e
    return "".join(f'<g class="{CSS[m]}">{"".join(v)}</g>' for m, v in sorted(by.items()))


def build(out, width, mobile):
    pad, fs = (22, 13.5) if mobile else (34, 15)
    cw, inner, clock, parts = fs * .6, width - 2 * pad, [.2], []

    def show(s, dt=.06):
        clock[0] += dt
        parts.append(f'<g class="r" style="animation-delay:{clock[0]:.2f}s">{s}</g>')

    def command(s, y):
        show(run("$", pad, y, cw, "g p") + f'<g class="t" style="animation-delay:{clock[0] + .25:.2f}s">'
             + run(s, pad + 2 * cw, y, cw, "g w") + "</g>", .15)
        clock[0] += .5

    y = 72
    command("./hardware-loadout", y)
    y += 26
    full = 96 if mobile else 140
    c = inner / full
    parts.append(f'<g style="font-size:{c / .6:.2f}px">')
    for box, cls, share in (((370, 345, 830, 408), "l", 1.0), ((465, 412, 735, 456), "o", 0.80)):
        lines = lettering(box, round(full * share))
        for s in lines:
            show(run(s, pad, y, c, cls), .045)
            y += c / ASPECT
        y += c / ASPECT * 0.9
    parts.append("</g>")
    y += 14
    command("neofetch", y)
    y += 20

    dw, dh = (76, 40) if mobile else (92, 48)
    dc = inner / dw if mobile else 5.0
    dl, dx = dc * 1.8, pad if mobile else pad - 8
    frames = []
    for k in range(FRAMES):
        frames.append(f'<g class="f{" s0" if k == 4 else ""}" style="animation-delay:{k * SECONDS / FRAMES - SECONDS:.3f}s">'
                      + art_rows(render(k, dw, dh)) + "</g>")
    show(f'<g transform="translate({dx} {y + 8}) scale({dc / 10:.4f})" style="font-size:16.67px">{"".join(frames)}</g>')

    step = 25 if mobile else 34
    ix = pad if mobile else pad + dw * dc + 18
    iy = y + dh * dl + 24 if mobile else y + (dh * dl - step * len(INFO)) / 2 + 4
    n = int((width - pad - ix) / cw)
    user, host = "hardware", "loadout"
    show(run(user, ix, iy, cw, "g w") + run("@" + host, ix + len(user) * cw, iy, cw, "g k")
         + f'<path d="M{ix + (len(user) + len(host) + 2) * cw:.0f} {iy - 5:.0f}H{width - pad}" class="s"/>')
    for k, v in INFO:
        iy += step
        dots = n - len(k) - len(v) - 3
        assert dots > 0, k
        show(run(k + ":", ix, iy, cw, "g k") + run("." * dots, ix + (len(k) + 2) * cw, iy, cw, "g m")
             + run(v, width - pad - len(v) * cw, iy, cw, "g w"))
    y = max(iy + step, y + dh * dl) + 14
    show(run("$", pad, y, cw, "g p") + f'<rect x="{pad + 2 * cw:.1f}" y="{y - 12:.1f}" width="{cw:.1f}" height="15" class="c"/>', .2)
    height = round(y + 24)

    css = f"""text{{font-family:Consolas,Menlo,"DejaVu Sans Mono","Liberation Mono",monospace;white-space:pre}}
.g{{font-size:{fs}px}}.w{{fill:#eef1f5}}.k{{fill:#ff9a3d}}.m{{fill:#3a3f49}}.p{{fill:#36c2ff}}.s{{stroke:#3a3f49}}.l{{fill:url(#l)}}.o{{fill:url(#o)}}
.B{{fill:#2f8bff}}.G{{fill:#ffc233}}.O{{fill:#ff7a1a}}.F{{fill:#8b95a5}}.R{{fill:#fff1cf}}
.c{{fill:#ff9a3d;animation:c 1.1s steps(1) infinite}}.r{{opacity:0;animation:r .25s ease-out forwards}}
.t{{clip-path:inset(-5px 100% -5px 0);animation:t .5s steps(12) forwards}}
.f{{visibility:hidden;animation:f {SECONDS}s steps(1) infinite}}
@keyframes r{{to{{opacity:1}}}}@keyframes t{{to{{clip-path:inset(-5px 0 -5px 0)}}}}@keyframes c{{50%{{opacity:0}}}}
@keyframes f{{0%{{visibility:visible}}{100 / FRAMES:.4f}%,100%{{visibility:hidden}}}}
@media(prefers-reduced-motion:reduce){{.r,.t,.f,.c{{animation:none}}.r{{opacity:1}}.t{{clip-path:none}}.s0{{visibility:visible}}}}"""

    def shine(name, base, light):
        return (f'<linearGradient id="{name}" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="{width}" y2="{width // 4}">'
                f'<stop offset=".42" stop-color="{base}"/><stop offset=".5" stop-color="{light}"/><stop offset=".58" stop-color="{base}"/>'
                f'<animateTransform attributeName="gradientTransform" type="translate" values="-{width} 0;{width} 0;{width} 0" '
                f'keyTimes="0;.6;1" dur="6s" repeatCount="indefinite"/></linearGradient>')

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Hardware Loadout: a graphics card swaying on a parachute, drawn with characters">
<style>{css}</style><defs>{shine("l", "#c9d1dc", "#ffffff")}{shine("o", "#ff8a1f", "#ffe0b0")}</defs>
<rect x=".5" y=".5" width="{width - 1}" height="{height - 1}" rx="12" fill="#0b0d11" stroke="#2a2f38"/><path d="M1 40H{width - 1}" stroke="#2a2f38"/>
<circle cx="22" cy="20" r="6" fill="#ff5f57"/><circle cx="42" cy="20" r="6" fill="#febc2e"/><circle cx="62" cy="20" r="6" fill="#28c840"/>
<text x="{width / 2}" y="25" text-anchor="middle" style="font-size:13px;fill:#8a909a">hardware-loadout: ~/gpu</text>
{chr(10).join(parts)}</svg>
"""
    out.write_text(svg, encoding="utf-8", newline="\n")
    print(f"{out.name}: {width} x {height}, {len(svg.encode()) // 1024} KB")


if __name__ == "__main__":
    random.seed(7)  # same input, same picture
    build(ROOT / "profile" / "logo.svg", 900, False)
    build(ROOT / "profile" / "logo-mobile.svg", 440, True)
