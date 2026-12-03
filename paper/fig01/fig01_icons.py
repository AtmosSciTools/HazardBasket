"""Small icons for panel (a) of Fig. 1, as plain geometry shared by the matplotlib and the PowerPoint scripts.
Each icon function returns a list of primitives in figure units (y up), drawn in order:
  ("poly", points, fill, edge, lw)      closed polygon (edge None: no outline)
  ("circle", (cx, cy), r, fill, edge, lw)
  ("line", points, color, lw)           open polyline
Icons are centred on (x, y) and about 2 units high (s = 1)."""
import numpy as np

SUSHI_RICE, SALMON, SOY, CAP, WASABI = "#fbf7ec", "#f28c64", "#5a3a2b", "#c0392b", "#9cc96b"
EDGE = "#8a8a8e"


def _ellipse(cx, cy, rx, ry, a0=0, a1=2 * np.pi, n=60):
    t = np.linspace(a0, a1, n)
    return list(zip(cx + rx * np.cos(t), cy + ry * np.sin(t)))


def _rounded(x0, y0, w, h, r, n=8):
    """rounded rectangle as a polygon"""
    pts = []
    for cx, cy, a in ((x0 + w - r, y0 + r, -np.pi / 2), (x0 + w - r, y0 + h - r, 0),
                      (x0 + r, y0 + h - r, np.pi / 2), (x0 + r, y0 + r, np.pi)):
        pts += _ellipse(cx, cy, r, r, a, a + np.pi / 2, n)
    return pts


def sushi(x, y, s=1.0):
    """nigiri: a rice block with a slice of salmon and two fat stripes"""
    out = [("poly", _rounded(x - 1.0 * s, y - .9 * s, 2.0 * s, 1.0 * s, .45 * s), SUSHI_RICE, EDGE, .5)]
    top = _ellipse(x, y + .0 * s, 1.15 * s, .8 * s, 0, np.pi, 40) + [(x - 1.15 * s, y - .12 * s), (x + 1.15 * s, y - .12 * s)]
    out.append(("poly", top, SALMON, None, 0))
    for dx in (-.45, .15, .7):
        out.append(("line", [(x + (dx - .2) * s, y + .05 * s), (x + (dx + .1) * s, y + .55 * s)], "#fde3d6", 1.0))
    return out


def soy(x, y, s=1.0):
    """a soy-sauce bottle: wide body, tapered neck, red cap"""
    body = [(x - .6 * s, y - 1.0 * s), (x + .6 * s, y - 1.0 * s), (x + .6 * s, y + .2 * s), (x + .25 * s, y + .65 * s),
            (x + .25 * s, y + .85 * s), (x - .25 * s, y + .85 * s), (x - .25 * s, y + .65 * s), (x - .6 * s, y + .2 * s)]
    cap = _rounded(x - .32 * s, y + .82 * s, .64 * s, .38 * s, .1 * s)
    label = _rounded(x - .42 * s, y - .65 * s, .84 * s, .55 * s, .08 * s)
    return [("poly", body, SOY, None, 0), ("poly", cap, CAP, None, 0), ("poly", label, "#f3e9dc", None, 0)]


def wasabi(x, y, s=1.0):
    """a mound of wasabi: a low dome with soft bumps and a pointed peak"""
    t = np.linspace(0, np.pi, 90)
    c = np.cos(t)
    h = .75 * np.sin(t) ** .7 + .06 * np.sin(7 * t) * np.sin(t) + .55 * np.exp(-(c / .16) ** 2)
    dome = list(zip(x + 1.05 * s * c, y - .8 * s + h * s))
    return [("poly", dome, WASABI, None, 0)]


def sun(x, y, col, s=1.0):
    out = [("circle", (x, y), .55 * s, col, None, 0)]
    for a in np.arange(8) * np.pi / 4:
        out.append(("line", [(x + .8 * s * np.cos(a), y + .8 * s * np.sin(a)),
                             (x + 1.12 * s * np.cos(a), y + 1.12 * s * np.sin(a))], col, 1.3))
    return out


def moon(x, y, col, s=1.0):
    """a crescent: the outer circle minus an offset inner circle"""
    R, c2, r2 = .95 * s, np.array([x + .45 * s, y + .3 * s]), .8 * s
    ta = np.linspace(0, 2 * np.pi, 721)[:-1]
    po = np.c_[x + R * np.cos(ta), y + R * np.sin(ta)]
    keep = np.hypot(*(po - c2).T) > r2
    k0 = np.argmax(~keep[:-1] & keep[1:]) + 1                 # first kept point after a removed run
    po, keep = np.roll(po, -k0, 0), np.roll(keep, -k0)
    outer = po[keep]                                           # one contiguous arc, from P1 to P2
    pi_ = np.c_[c2[0] + r2 * np.cos(ta), c2[1] + r2 * np.sin(ta)]
    inside = np.hypot(pi_[:, 0] - x, pi_[:, 1] - y) < R
    j0 = np.argmax(~inside[:-1] & inside[1:]) + 1
    pi_, inside = np.roll(pi_, -j0, 0), np.roll(inside, -j0)
    inner = pi_[inside]
    if np.hypot(*(inner[0] - outer[-1])) > np.hypot(*(inner[-1] - outer[-1])):
        inner = inner[::-1]
    return [("poly", [tuple(p) for p in outer] + [tuple(p) for p in inner], col, None, 0),
            ("circle", (x + .62 * s, y + .62 * s), .11 * s, col, None, 0)]


def drop(x, y, col, s=1.0):
    """a water drop: a circle with a tangent point on top"""
    r, h = .72 * s, 1.75 * s                                   # radius, height of the tip above the centre
    yc = y - .3 * s
    ty = r * r / h; tx = np.sqrt(r * r - ty * ty)
    a0 = np.arctan2(ty, tx)
    arc = _ellipse(x, yc, r, r, a0, np.pi - a0 - 2 * np.pi, 60)  # clockwise from right tangent, under the bottom
    return [("poly", [(x, yc + h)] + arc, col, None, 0)]
