"""Figure 1 as one editable PowerPoint slide, with the same design as fig01_framework.py (matplotlib).
Run from paper_gmd/manuscript/fig01/:  ../../../.venv/bin/python fig01_framework_pptx.py
Writes output/fig01_framework.pptx (7.2 x 4.3 in; the bottom 3 units of the 0-46 frame are cut).

Every element is a native shape or text box, grouped by panel so it can be moved as a block. The hazard strip is real
(Tsukuba cell, 20 days from 27 June 1998); only the small map of Japan is a picture (transparent PNG drawn from
../results/grid/01_cells.csv). The small charts of panel (c) are schematic and carry no results.
Coordinates follow the matplotlib script: x 0-72, y 0-46 (y up), 1 unit = 0.1 inch."""
import io

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn
from pptx.util import Emu, Pt

import fig01_icons as I

FONT, FONT_DEMI = "Avenir Next", "Avenir Next Demi Bold"
INK, MUTED, LINE = "1d1d1f", "8a8a8e", "d2d2d7"
HCOL = {"WARMDAY": "c0392b", "WARMNIGHT": "e08a1e", "COLDNIGHT": "2c6fbb", "HEAVYRAIN": "1f4e79", "WET5": "4aa3df",
        "DRY30": "a07040", "HUMID": "3a9a5b", "DRYAIR": "b0a030"}
HAZ = list(HCOL)
Q = ["e4572e", "2e86de", "17a589"]
QBG = ["fdf1ec", "eef5fc", "e9f7f3"]
GREY = "c7c7cc"

X = pd.read_csv("../results/tsukuba/01_X.csv", index_col=0)
t0 = X.index.get_loc("1998-06-27"); W = X.iloc[t0:t0 + 20][HAZ].values.astype(bool); days = pd.to_datetime(X.index[t0:t0 + 20])
cells = pd.read_csv("../results/grid/01_cells.csv")
# card 3 (real): cells where WARMDAY and HUMID occur together more than in the year-shuffle null (p < 0.05), and the share
# of such cells observed and expected by chance (median of the null), from ../results/grid/03_*
PAIR = "WARMDAY–HUMID"
sig = xr.open_dataset("../results/grid/03_testing.nc").p.sel(pair=PAIR).values < .05
fld = pd.read_csv("../results/grid/03_field_same_day.csv", index_col=0).loc[PAIR]
assert sig.sum() == fld["cells p < 0.05"]
# map frame: main islands (30-45.7 N), true aspect at 38 N; 6.7 units high
MLON, MLAT, MH = (128.5, 146.2), (30.0, 45.7), 6.7
MW = MH * (MLON[1] - MLON[0]) * np.cos(np.radians(38)) / (MLAT[1] - MLAT[0])
SHARE = {"if no link": fld["chance: median"] / len(cells), "observed": fld["cells p < 0.05"] / len(cells)}

prs = Presentation()
prs.slide_width, prs.slide_height = Emu(914400 * 7.2), Emu(914400 * 4.3)
slide = prs.slides.add_slide(prs.slide_layouts[6])
U = 91440                                                   # EMU per unit (0.1 inch)
ex = lambda x: Emu(int(round(x * U)))                       # x in units -> EMU
ey = lambda y: Emu(int(round((46 - y) * U)))                # y (up) in units -> EMU from the top
C = slide.shapes                                            # current container (a group while a panel is drawn)


def rgb(h): return RGBColor.from_string(h)


def _noline(sh): sh.line.fill.background()


def _nostyle(sh):
    """drop the theme style reference (it adds a shadow and default colours); fill and line are set explicitly"""
    st = sh._element.find(qn("p:style"))
    if st is not None: sh._element.remove(st)


def text(x, y, s, size=6.0, color=INK, ha="left", demi=False, bold=False, italic=False, w=30.0):
    """one-line text box whose anchor point (ha, vertical centre) is at (x, y), as matplotlib's text(va='center')"""
    left = {"left": x, "center": x - w / 2, "right": x - w}[ha]
    tb = C.add_textbox(ex(left), ey(y + 1.0), ex(w), ex(2.0))
    tf = tb.text_frame; tf.word_wrap = False; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[ha]
    r = p.add_run(); r.text = s
    f = r.font; f.size = Pt(size); f.color.rgb = rgb(color); f.name = FONT_DEMI if demi else FONT
    f.bold = bold; f.italic = italic
    return tb


def rect(x, y, w, h, fill, shape=MSO_SHAPE.RECTANGLE, radius=None, line=None, lw=0.5):
    sh = C.add_shape(shape, ex(x), ey(y + h), ex(w), ex(h))
    sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    if line: sh.line.color.rgb = rgb(line); sh.line.width = Pt(lw)
    else: _noline(sh)
    if radius is not None: sh.adjustments[0] = min(.5, radius / min(w, h))
    _nostyle(sh)
    return sh


def circle(cx, cy, r, fill, edge="ffffff", lw=0.6):
    sh = rect(cx - r, cy - r, 2 * r, 2 * r, fill, shape=MSO_SHAPE.OVAL, line=edge, lw=lw)
    return sh


def path(pts, color=INK, lw=0.8, arrow=False, closed=False, fill=None):
    """polyline or polygon through points in units; optional arrowhead at the end"""
    fb = C.build_freeform(ex(pts[0][0]), ey(pts[0][1]), scale=1.0)
    fb.add_line_segments([(ex(a), ey(b)) for a, b in pts[1:]], close=closed)
    sh = fb.convert_to_shape()
    if fill: sh.fill.solid(); sh.fill.fore_color.rgb = rgb(fill)
    else: sh.fill.background()
    sh.line.color.rgb = rgb(color); sh.line.width = Pt(lw)
    ln = sh.line._get_or_add_ln()
    ln.set("cap", "rnd")
    etree.SubElement(ln, qn("a:round"))
    if arrow:
        etree.SubElement(ln, qn("a:tailEnd"), type="triangle", w="med", len="med")
    _nostyle(sh)
    return sh


def icon(prims):
    """draw the primitives of fig01_icons as native shapes (colours given as '#rrggbb')"""
    for pr in prims:
        if pr[0] == "poly":
            fill, edge, lw = pr[2][1:], pr[3], pr[4]
            sh = path(pr[1], color=edge[1:] if edge else fill, lw=lw or .25, closed=True, fill=fill)
            if not edge: sh.line.fill.background()
        elif pr[0] == "circle":
            circle(*pr[1], pr[2], pr[3][1:], edge=(pr[4] or pr[3])[1:], lw=pr[5] or .1)
        else:
            path(pr[1], color=pr[2][1:], lw=pr[3])


def group(name):
    global C
    g = slide.shapes.add_group_shape(); g.name = name; C = g.shapes
    return g


def basket(x, y, w, h, col="bdbdc2"):
    path([(x, y + h), (x + w, y + h), (x + w - .12 * w, y), (x + .12 * w, y)], color=col, lw=1.2, closed=True, fill="ffffff")
    t = np.linspace(0, np.pi, 40)
    path(list(zip(x + w / 2 + .38 * w * np.cos(t), y + h + .55 * h * np.sin(t))), color=col, lw=1.2)


# ------------------------------------------------------------------ (a) the analogy
group("(a) analogy")
text(1, 44.2, "(a)", 8.5, bold=True); text(3.4, 44.2, "Hazards are items, days are baskets", 8.5, demi=True, w=26)
basket(2.5, 30.5, 9, 5)
for k_, f_ in enumerate([I.sushi, I.soy, I.wasabi]):
    icon(f_(4.6 + k_ * 2.4, 32.9, .95))
text(7.0, 29.6, "sushi · soy sauce · wasabi", 5.6, MUTED, "center")
text(7.0, 40.2, "a shopping basket", 6.4, MUTED, "center")
path([(12.6, 33.5), (16.6, 33.5)], lw=1, arrow=True)
text(14.6, 35.1, "same maths", 5.6, MUTED, "center", italic=True, w=8)
basket(17.5, 30.5, 9, 5)
for k_, (f_, h) in enumerate([(I.sun, "WARMDAY"), (I.moon, "WARMNIGHT"), (I.drop, "HUMID")]):
    icon(f_(19.5 + k_ * 2.5, 32.9, "#" + HCOL[h], 1.0))
text(22.0, 40.2, "a day (or a 5-day window)", 6.4, MUTED, "center")
text(22.0, 29.6, "hot day · warm night · humid", 5.6, MUTED, "center")
for yy, a_, b_ in ((27.0, "bought together", "occur together  (lift = empirical LMF)"),
                   (25.0, "bought next", "follow  (next-day links)"),
                   (23.0, "recommended next", "ranked for tomorrow  (recall@k)")):
    text(1.5, yy, a_, 6.2, MUTED, w=9)
    path([(10.3, yy), (12.0, yy)], lw=.8, arrow=True)
    text(12.6, yy, b_, 6.2, w=17)

# ------------------------------------------------------------------ (b) from daily data to baskets (real strip)
group("(b) baskets")
text(30, 44.2, "(b)", 8.5, bold=True); text(32.4, 44.2, "From daily data to hazard baskets", 8.5, demi=True, w=26)
x0, y0, cw, ch = 37.6, 28.0, 1.28, 1.62
for r_, h in enumerate(HAZ):
    y_ = y0 + (len(HAZ) - 1 - r_) * ch
    text(x0 - .6, y_ + ch / 2 - .05, h, 5.6, HCOL[h], "right", demi=True, w=8)
    for d_ in range(20):
        rect(x0 + d_ * cw + (d_ // 5) * .45, y_ + .12, cw - .16, ch - .24, HCOL[h] if W[d_, r_] else "f1f1f4")
for b_ in range(4):
    xa = x0 + b_ * (5 * cw + .45); xb = xa + 5 * cw - .16; xm = (xa + xb) / 2
    path([(xa, y0 - .2), (xa, y0 - .8), (xb, y0 - .8), (xb, y0 - .2)], MUTED, .7)
    path([(xm, y0 - .8), (xm, y0 - 1.5)], MUTED, .7)
    on = np.where(W[b_ * 5:(b_ + 1) * 5].any(0))[0]
    wpill = .95 * len(on) + .5
    rect(xm - wpill / 2, y0 - 3.3, wpill, 1.7, "ffffff", MSO_SHAPE.ROUNDED_RECTANGLE, radius=.85, line=LINE, lw=.7)
    for k_, r_ in enumerate(on):
        circle(xm - wpill / 2 + .72 + k_ * .95, y0 - 2.45, .38, HCOL[HAZ[r_]], lw=.3)
text(x0 - .6, y0 - 2.45, "5-day baskets", 5.6, MUTED, "right", w=8)
text(x0, y0 + 8 * ch + 1.0,
     f"20 days at Tsukuba, {days[0]:%-d %b} – {days[-1]:%-d %b %Y}; each hazard is a 1-in-10 day for its calendar date",
     5.6, MUTED, w=34)

# ------------------------------------------------------------------ (c) three questions, three references
group("(c) title")
text(1, 20.3, "(c)", 8.5, bold=True); text(3.4, 20.3, "Three questions, each tested against a reference", 8.5, demi=True, w=45)
cards = [("What occurs together?", "lift, cosine, surprise of a basket", "year-shuffle null"),
         ("What follows what?", "next-day model, odds ratios, rankings", "climatology and persistence"),
         ("Where and when does it hold?", "every grid cell; training vs test years", "chance across the field")]
cw_, gap, ybot, htop = 22.6, 1.2, 4.6, 14.2
ym = ybot + 8.4
for k_, (qq, meas, ref) in enumerate(cards):
    group(f"(c) card {k_ + 1}")
    xc = 1.0 + k_ * (cw_ + gap)
    rect(xc, ybot, cw_, htop, QBG[k_], MSO_SHAPE.ROUNDED_RECTANGLE, radius=1.0)
    circle(xc + 2.0, ybot + htop - 2.0, 1.15, Q[k_], edge=Q[k_], lw=.1)
    text(xc + 2.0, ybot + htop - 2.05, str(k_ + 1), 7.5, "ffffff", "center", bold=True, w=3)
    text(xc + 3.8, ybot + htop - 2.0, qq, 7.6, Q[k_], demi=True, w=18)
    text(xc + 1.2, ybot + 2.9, meas, 5.9, w=20)
    text(xc + 1.2, ybot + 1.3, "reference:", 5.9, MUTED, w=6)
    text(xc + 6.6, ybot + 1.3, ref, 5.9, demi=True, w=15)
    path([(xc + 1.2, ybot + 4.2), (xc + cw_ - 1.2, ybot + 4.2)], "ffffff", 1.2)
    if k_ == 0:                    # two linked hazards; null distribution with the observed value far out
        path([(xc + 3.0, ym - 1.6), (xc + 3.0, ym + 1.2)], INK, 2.2)
        circle(xc + 3.0, ym + 1.2, 1.1, HCOL["WARMDAY"]); circle(xc + 3.0, ym - 1.6, 1.1, HCOL["WARMNIGHT"])
        hx = np.linspace(-2.6, 2.6, 13); hy = np.exp(-hx ** 2 / 1.6)
        for i_, b_ in enumerate(hy):
            rect(xc + 8.0 + i_ * .62, ym - 2.4, .5, max(4.2 * b_, .05), GREY)
        path([(xc + 19.6, ym - 2.4), (xc + 19.6, ym + 2.2)], Q[0], 1.8)
        text(xc + 11.7, ym - 3.2, "year-shuffled", 5.4, MUTED, "center", w=8)
        text(xc + 19.6, ym - 3.2, "observed", 5.4, Q[0], "center", w=6)
    elif k_ == 1:                  # WARMDAY today -> WARMNIGHT tomorrow; skill of nested models
        circle(xc + 2.8, ym, 1.1, HCOL["WARMDAY"]); circle(xc + 8.0, ym, 1.1, HCOL["WARMNIGHT"])
        t = np.linspace(0, 1, 20)
        path(list(zip(xc + 4.0 + 2.8 * t, ym + .2 + 1.3 * np.sin(np.pi * t) * (1 - .25 * t))), INK, 1.4, arrow=True)
        text(xc + 2.8, ym - 2.2, "today", 5.4, MUTED, "center", w=6); text(xc + 8.0, ym - 2.2, "tomorrow", 5.4, MUTED, "center", w=6)
        for i_, (lab, hh, c_) in enumerate([("month", 1.6, GREY), ("own past", 3.0, GREY), ("all", 3.3, Q[1])]):
            rect(xc + 11.6 + i_ * 3.4, ym - 2.4, 2.4, hh, c_)
            text(xc + 12.8 + i_ * 3.4, ym - 3.2, lab, 5.2, Q[1] if i_ == 2 else MUTED, "center", w=4)
        text(xc + 16.2, ym + 2.6, "next-day skill", 5.2, MUTED, "center", w=8)
    else:                          # map of Japan; chance vs observed share of cells
        fig = plt.figure(figsize=(MW / 10, MH / 10)); a = fig.add_axes([0, 0, 1, 1]); a.axis("off")
        a.set_xlim(*MLON); a.set_ylim(*MLAT)
        a.scatter(cells.lon[~sig], cells.lat[~sig], s=.5, color="#" + GREY, lw=0, marker="s")
        a.scatter(cells.lon[sig], cells.lat[sig], s=.5, color="#" + Q[2], lw=0, marker="s")
        buf = io.BytesIO(); fig.savefig(buf, dpi=600, transparent=True); plt.close(fig); buf.seek(0)
        pic = C.add_picture(buf, ex(xc + 1.4), ey(ybot + 4.5 + MH), ex(MW), ex(MH)); pic.name = "map of Japan (cells)"
        text(xc + 5.8, ybot + 7.0, PAIR, 5.4, Q[2], demi=True, w=8)
        for j_, (lab, c_) in enumerate([("p < 0.05", Q[2]), ("not significant", GREY)]):    # map legend
            rect(xc + 5.8, ybot + 5.55 - j_ * .9 - .22, .44, .44, c_)
            text(xc + 6.5, ybot + 5.55 - j_ * .9, lab, 5.0, MUTED, w=6)
        for i_, (lab, c_) in enumerate([("if no link", "6e6e73"), ("observed", Q[2])]):
            hh = 4.0 * SHARE[lab] / SHARE["observed"]
            rect(xc + 12.8 + i_ * 4.0, ym - 2.4, 2.6, hh, c_)
            text(xc + 14.1 + i_ * 4.0, ym - 3.2, lab, 5.4, Q[2] if i_ else "6e6e73", "center", w=6)
            text(xc + 14.1 + i_ * 4.0, ym - 2.4 + (hh - .7 if i_ else hh + .6), f"{100 * SHARE[lab]:.0f} %", 5.2,
                 "ffffff" if i_ else "6e6e73", "center", demi=bool(i_), w=4)
        text(xc + 16.1, ym + 2.3, "share of cells with p < 0.05", 5.2, MUTED, "center", w=12)

prs.save("output/fig01_framework.pptx")
print("wrote output/fig01_framework.pptx")
