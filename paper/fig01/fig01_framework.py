"""Figure 1 of the HazardBasket paper: the idea (hazards are items, days are baskets) and the three questions, each
with the reference a result is compared with. Run from paper_gmd/manuscript/fig01/:  ../../../.venv/bin/python fig01_framework.py
Writes output/fig01_framework.png (300 dpi) and .pdf.

The hazard strip is real (Tsukuba ERA5-Land cell, 20 days from 27 June 1998, ../results/tsukuba/01_X.csv)
and the map uses the land cells of ../results/grid/01_cells.csv; the small charts of panel (c) are schematic
and carry no results."""
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Polygon

import fig01_icons as I

plt.rcParams.update({"font.family": "Avenir Next", "font.size": 7, "axes.linewidth": 0})
INK, MUTED, LINE = "#1d1d1f", "#8a8a8e", "#d2d2d7"
HCOL = {"WARMDAY": "#c0392b", "WARMNIGHT": "#e08a1e", "COLDNIGHT": "#2c6fbb", "HEAVYRAIN": "#1f4e79", "WET5": "#4aa3df",
        "DRY30": "#a07040", "HUMID": "#3a9a5b", "DRYAIR": "#b0a030"}
HAZ = list(HCOL)
Q = ["#e4572e", "#2e86de", "#17a589"]                      # the three questions
QBG = ["#fdf1ec", "#eef5fc", "#e9f7f3"]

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

fig = plt.figure(figsize=(7.2, 4.3))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 72); ax.set_ylim(3, 46); ax.axis("off")


def txt(x, y, s, **k):
    k.setdefault("color", INK); k.setdefault("va", "center"); ax.text(x, y, s, **k)


def icon(prims):
    """draw the primitives of fig01_icons"""
    for pr in prims:
        if pr[0] == "poly":
            ax.add_patch(Polygon(pr[1], closed=True, fc=pr[2], ec=pr[3] or "none", lw=pr[4], zorder=3))
        elif pr[0] == "circle":
            ax.add_patch(Circle(pr[1], pr[2], fc=pr[3], ec=pr[4] or "none", lw=pr[5], zorder=3))
        else:
            ax.plot(*zip(*pr[1]), color=pr[2], lw=pr[3], solid_capstyle="round", zorder=3)


def basket(x, y, w, h, col="#bdbdc2"):
    """a shopping-basket outline: trapezoid body and a handle"""
    ax.add_patch(Polygon([[x, y + h], [x + w, y + h], [x + w - .12 * w, y], [x + .12 * w, y]], closed=True, fc="white",
                         ec=col, lw=1.2, joinstyle="round", zorder=2))
    t = np.linspace(0, np.pi, 40)
    ax.plot(x + w / 2 + .38 * w * np.cos(t), y + h + .55 * h * np.sin(t), color=col, lw=1.2, solid_capstyle="round", zorder=2)


# ------------------------------------------------------------------ (a) the analogy
txt(1, 44.2, "(a)", weight="bold", fontsize=8.5); txt(3.4, 44.2, "Hazards are items, days are baskets", weight="demibold", fontsize=8.5)
basket(2.5, 30.5, 9, 5)
for k_, f_ in enumerate([I.sushi, I.soy, I.wasabi]):
    icon(f_(4.6 + k_ * 2.4, 32.9, .95))
txt(7.0, 29.6, "sushi · soy sauce · wasabi", ha="center", fontsize=5.6, color=MUTED)
txt(7.0, 40.2, "a shopping basket", ha="center", fontsize=6.4, color=MUTED)
ax.add_patch(FancyArrowPatch((12.6, 33.5), (16.6, 33.5), arrowstyle="-|>", mutation_scale=9, color=INK, lw=1))
txt(14.6, 35.1, "same maths", ha="center", fontsize=5.6, color=MUTED, style="italic")
basket(17.5, 30.5, 9, 5)
for k_, (f_, h) in enumerate([(I.sun, "WARMDAY"), (I.moon, "WARMNIGHT"), (I.drop, "HUMID")]):
    icon(f_(19.5 + k_ * 2.5, 32.9, HCOL[h], 1.0))
txt(22.0, 40.2, "a day (or a 5-day window)", ha="center", fontsize=6.4, color=MUTED)
txt(22.0, 29.6, "hot day · warm night · humid", ha="center", fontsize=5.6, color=MUTED)
for yy, a_, b_ in ((27.0, "bought together", "occur together  (lift = empirical LMF)"),
                   (25.0, "bought next", "follow  (next-day links)"),
                   (23.0, "recommended next", "ranked for tomorrow  (recall@k)")):
    txt(1.5, yy, a_, fontsize=6.2, color=MUTED)
    ax.add_patch(FancyArrowPatch((10.3, yy), (12.0, yy), arrowstyle="-|>", mutation_scale=7, color=INK, lw=.8))
    txt(12.6, yy, b_, fontsize=6.2)

# ------------------------------------------------------------------ (b) from daily data to baskets (real strip)
txt(30, 44.2, "(b)", weight="bold", fontsize=8.5); txt(32.4, 44.2, "From daily data to hazard baskets", weight="demibold", fontsize=8.5)
x0, y0, cw, ch = 37.6, 28.0, 1.28, 1.62
for r_, h in enumerate(HAZ):
    y_ = y0 + (len(HAZ) - 1 - r_) * ch
    txt(x0 - .6, y_ + ch / 2 - .05, h, ha="right", fontsize=5.6, color=HCOL[h], weight="demibold")
    for d_ in range(20):
        ax.add_patch(Rectangle((x0 + d_ * cw + (d_ // 5) * .45, y_ + .12), cw - .16, ch - .24,
                               fc=HCOL[h] if W[d_, r_] else "#f1f1f4", ec="none", zorder=2))
for b_ in range(4):                                   # basket brackets and the resulting baskets
    xa = x0 + b_ * (5 * cw + .45); xb = xa + 5 * cw - .16
    ax.plot([xa, xa, xb, xb], [y0 - .2, y0 - .8, y0 - .8, y0 - .2], color=MUTED, lw=.7)
    ax.plot([(xa + xb) / 2] * 2, [y0 - .8, y0 - 1.5], color=MUTED, lw=.7)
    on = np.where(W[b_ * 5:(b_ + 1) * 5].any(0))[0]
    wpill = .95 * len(on) + .5
    ax.add_patch(FancyBboxPatch(((xa + xb) / 2 - wpill / 2, y0 - 3.3), wpill, 1.7, boxstyle="round,pad=0.05,rounding_size=0.8",
                                fc="white", ec=LINE, lw=.7, zorder=2))
    for k_, r_ in enumerate(on):
        ax.add_patch(Circle(((xa + xb) / 2 - wpill / 2 + .72 + k_ * .95, y0 - 2.45), .38, fc=HCOL[HAZ[r_]], ec="white", lw=.3, zorder=3))
txt(x0 - .6, y0 - 2.45, "5-day baskets", ha="right", fontsize=5.6, color=MUTED)
txt(x0, y0 + 8 * ch + 1.0, f"20 days at Tsukuba, {days[0]:%-d %b} – {days[-1]:%-d %b %Y}; each hazard is a 1-in-10 day for its calendar date",
    fontsize=5.6, color=MUTED)

# ------------------------------------------------------------------ (c) three questions, three references
txt(1, 20.3, "(c)", weight="bold", fontsize=8.5); txt(3.4, 20.3, "Three questions, each tested against a reference", weight="demibold", fontsize=8.5)
cards = [("What occurs together?", "lift, cosine, surprise of a basket", "year-shuffle null", "keeps each hazard's season and spells"),
         ("What follows what?", "next-day model, odds ratios, rankings", "climatology and persistence", "in unseen years"),
         ("Where and when does it hold?", "every grid cell; training vs test years", "chance across the field", "field significance")]
cw_, gap, ybot, htop = 22.6, 1.2, 4.6, 14.2
for k_, (qq, meas, ref, ref2) in enumerate(cards):
    xc = 1.0 + k_ * (cw_ + gap)
    ax.add_patch(FancyBboxPatch((xc, ybot), cw_, htop, boxstyle="round,pad=0,rounding_size=1.0", fc=QBG[k_], ec="none"))
    ax.add_patch(Circle((xc + 2.0, ybot + htop - 2.0), 1.15, fc=Q[k_], ec="none"))
    txt(xc + 2.0, ybot + htop - 2.05, str(k_ + 1), ha="center", color="white", weight="bold", fontsize=7.5)
    txt(xc + 3.8, ybot + htop - 2.0, qq, color=Q[k_], weight="demibold", fontsize=7.6)
    txt(xc + 1.2, ybot + 2.9, meas, fontsize=5.9, color=INK)
    txt(xc + 1.2, ybot + 1.3, "reference: ", fontsize=5.9, color=MUTED)
    txt(xc + 6.6, ybot + 1.3, ref, fontsize=5.9, color=INK, weight="demibold")
    ax.plot([xc + 1.2, xc + cw_ - 1.2], [ybot + 4.2, ybot + 4.2], color="white", lw=1.2)
# card 1: two hazards linked, and a null distribution with the observed value far out
xc, ym = 1.0, ybot + 8.4
ax.add_patch(Circle((xc + 3.0, ym + 1.2), 1.1, fc=HCOL["WARMDAY"], ec="white", lw=.6, zorder=3))
ax.add_patch(Circle((xc + 3.0, ym - 1.6), 1.1, fc=HCOL["WARMNIGHT"], ec="white", lw=.6, zorder=3))
ax.plot([xc + 3.0, xc + 3.0], [ym - 1.6, ym + 1.2], color=INK, lw=2.2, zorder=2)
hx = np.linspace(-2.6, 2.6, 13); hy = np.exp(-hx ** 2 / 1.6)
for i_, (a_, b_) in enumerate(zip(hx, hy)):
    ax.add_patch(Rectangle((xc + 8.0 + i_ * .62, ym - 2.4), .5, 4.2 * b_, fc="#c7c7cc", ec="none"))
ax.plot([xc + 19.6, xc + 19.6], [ym - 2.4, ym + 2.2], color=Q[0], lw=1.8)
txt(xc + 11.7, ym - 3.2, "year-shuffled", ha="center", fontsize=5.4, color=MUTED)
txt(xc + 19.6, ym - 3.2, "observed", ha="center", fontsize=5.4, color=Q[0])
# card 2: WARMDAY today -> WARMNIGHT tomorrow, and skill of nested models
xc = 1.0 + cw_ + gap
ax.add_patch(Circle((xc + 2.8, ym), 1.1, fc=HCOL["WARMDAY"], ec="white", lw=.6, zorder=3))
ax.add_patch(Circle((xc + 8.0, ym), 1.1, fc=HCOL["WARMNIGHT"], ec="white", lw=.6, zorder=3))
ax.add_patch(FancyArrowPatch((xc + 4.0, ym + .2), (xc + 6.8, ym + .2), connectionstyle="arc3,rad=-.45", arrowstyle="-|>",
                             mutation_scale=9, color=INK, lw=1.4))
txt(xc + 2.8, ym - 2.2, "today", ha="center", fontsize=5.4, color=MUTED); txt(xc + 8.0, ym - 2.2, "tomorrow", ha="center", fontsize=5.4, color=MUTED)
for i_, (lab, hh, c_) in enumerate([("month", 1.6, "#c7c7cc"), ("own past", 3.0, "#c7c7cc"), ("all", 3.3, Q[1])]):
    ax.add_patch(Rectangle((xc + 11.6 + i_ * 3.4, ym - 2.4), 2.4, hh, fc=c_, ec="none"))
    txt(xc + 12.8 + i_ * 3.4, ym - 3.2, lab, ha="center", fontsize=5.2, color=Q[1] if i_ == 2 else MUTED)
txt(xc + 16.2, ym + 2.6, "next-day skill", ha="center", fontsize=5.2, color=MUTED)
# card 3: Japan, cells where WARMDAY and HUMID are coupled (real), and the share of such cells against the null
xc = 1.0 + 2 * (cw_ + gap)
inmap = cells.lat.values >= MLAT[0]
sx = (cells.lon.values - MLON[0]) / (MLON[1] - MLON[0]) * MW + xc + 1.4
sy = (cells.lat.values - MLAT[0]) / (MLAT[1] - MLAT[0]) * MH + ybot + 4.5
ax.scatter(sx[~sig & inmap], sy[~sig & inmap], s=.5, color="#c7c7cc", lw=0, marker="s")
ax.scatter(sx[sig & inmap], sy[sig & inmap], s=.5, color=Q[2], lw=0, marker="s")
txt(xc + 5.8, ybot + 7.0, PAIR, fontsize=5.4, color=Q[2], weight="demibold")
for j_, (lab, c_) in enumerate([("p < 0.05", Q[2]), ("not significant", "#c7c7cc")]):     # map legend
    ax.add_patch(Rectangle((xc + 5.8, ybot + 5.55 - j_ * .9 - .22), .44, .44, fc=c_, ec="none"))
    txt(xc + 6.5, ybot + 5.55 - j_ * .9, lab, fontsize=5.0, color=MUTED)
for i_, (lab, c_) in enumerate([("if no link", "#6e6e73"), ("observed", Q[2])]):
    hh = 4.0 * SHARE[lab] / SHARE["observed"]
    ax.add_patch(Rectangle((xc + 12.8 + i_ * 4.0, ym - 2.4), 2.6, hh, fc=c_, ec="none"))
    txt(xc + 14.1 + i_ * 4.0, ym - 3.2, lab, ha="center", fontsize=5.4, color=Q[2] if i_ else "#6e6e73")
    txt(xc + 14.1 + i_ * 4.0, ym - 2.4 + (hh - .7 if i_ else hh + .6), f"{100 * SHARE[lab]:.0f} %", ha="center",
        fontsize=5.2, color="white" if i_ else "#6e6e73", weight="demibold" if i_ else "normal")
txt(xc + 16.1, ym + 2.3, "share of cells with p < 0.05", ha="center", fontsize=5.2, color=MUTED)

for ext in ("png", "pdf"):
    fig.savefig(f"output/fig01_framework.{ext}", dpi=300, facecolor="white")
print("wrote output/fig01_framework.png / .pdf")
