"""Draw assets/hazardbasket_poster.png, the figure at the top of the README: an A4-portrait poster with the hazard
network of one station in the centre (compound links on the same day, lagged links within three days) and the
steps that lead to it and follow from it below. Made from the tables written by tests/end_to_end_tsukuba.ipynb
(tests/output/). Run from the repository root after the notebook:

    python assets/make_poster.py

The PNG is kept in the repository as a fixed image; running the notebook on other data does not change it.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "output"
sys.path.insert(0, str(ROOT))
import figstyle as fs  # noqa: E402

fs.use()
INK, INK2, MUTED, LINE = "#1d1d1b", "#55544f", "#8a8984", "#c9c8c3"
CARD = "#f6f5f1"
RED, BLUE, NAVY, GREY = "#c0392b", "#2c6fbb", "#14365f", "#6b6a66"
HCOL = {"WET5": "#2a9d8f", "WARMDAY": "#c0392b", "WARMNIGHT": "#e08a1e", "COLDNIGHT": "#2c6fbb", "DRY30": "#a07040",
        "DRYAIR": "#b0a030", "HUMID": "#3a9a5b", "HEAVYRAIN": "#1f4e79", "INTENSE1H": "#4aa3df", "GUST": "#7b4fa0",
        "LOWSUN": "#777777"}
SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#c6dbef", "#4a8fc8", "#0d3b6e"])
DIV = LinearSegmentedColormap.from_list("div", ["#2c6fbb", "#9cc2ee", "#f4f3ef", "#f2a48e", "#c0392b"])

read = lambda f, **k: pd.read_csv(OUT / f, **k)
persist = read("02_persistence.csv", index_col=0)
monthly = read("02_monthly_frequency.csv", index_col=0)
size = read("03_basket_size.csv", index_col=0)
L0 = read("04_lift_same_day.csv", index_col=0)
triples = read("04_triples.csv")
pairs, lagged, order = read("05_pairs.csv"), read("05_lagged_pairs.csv"), read("05_order.csv")
ranking = read("06_ranking.csv", index_col=0)
surprise = read("06_surprise.csv", index_col=0, parse_dates=True)
auc = read("07_auc.csv", index_col=0)
recall = read("08_recall_at_k.csv", index_col=0)
odds = read("07_odds_ratio.csv", index_col=0)
names = list(persist.index); n = len(names); pos = {h: k for k, h in enumerate(names)}
sig = pairs[pairs["class"] == "more"]; lsig = lagged[lagged["class"] == "more"]
ORD = set(zip(order.loc[order.ordered, "first"], order.loc[order.ordered, "second"]))

W, H = 12, 19.85                               # A4 portrait, a little longer
fig = plt.figure(figsize=(W, H), facecolor="white")
fy = lambda inches: inches / H                 # vertical sizes in inches -> figure fraction


def card(x0, y0, w, h, letter, head, sub=""):
    """A panel on white: a thin rule above, the letter, a bold headline and a grey key message."""
    fig.add_artist(Line2D([x0, x0 + w], [y0 + h, y0 + h], transform=fig.transFigure, color=LINE, lw=.8))
    fig.text(x0, y0 + h - fy(.16), letter, fontsize=12, fontweight="bold", color=BLUE, va="top")
    fig.text(x0 + .022, y0 + h - fy(.16), head, fontsize=11.5, fontweight="bold", color=INK, va="top")
    if sub:
        fig.text(x0 + .022, y0 + h - fy(.40), sub, fontsize=8.4, color=INK2, va="top")


def color_ticks(labels):
    for t in labels:
        t.set_color(HCOL.get(t.get_text(), INK2)); t.set_fontweight("bold")


def clean(ax):
    ax.set_facecolor("none")
    for s in ("left", "bottom"):
        ax.spines[s].set_color(LINE)
    ax.tick_params(labelsize=7.6, colors=INK2)


# ================================================================== header
fig.text(.04, 1 - fy(.35), "HazardBasket", fontsize=34, fontweight="bold", color=INK, va="top")
fig.text(.335, 1 - fy(.43), "Quang-Van Doan", fontsize=13, fontweight="bold", color=NAVY, va="top")
fig.text(.335, 1 - fy(.68), "Atmospheric Informatics Laboratory · CCS, University of Tsukuba", fontsize=10,
         color=INK2, va="top")
fig.text(.04, 1 - fy(.95), "Which weather hazards strike together, and which follow one another?",
         fontsize=15.5, color=INK, va="top")
fig.text(.04, 1 - fy(1.27), "Daily hazards are items, days are baskets: market-basket analysis finds the patterns, "
         "years shuffled at random test them.", fontsize=10.5, color=INK2, va="top")
LAND = np.load(Path(__file__).with_name("japan_land.npz"))           # ERA5-Land land mask of the Japan box
axj = fig.add_axes([.81, 1 - fy(2.1), .15, fy(1.85)])
axj.contourf(LAND["lon"], LAND["lat"], LAND["land"].astype(float), levels=[.5, 1.5], colors=["#d9d8d3"])
axj.scatter([140.125], [36.057], s=60, color=RED, edgecolor="white", lw=1, zorder=3)
axj.annotate("Tsukuba", (140.125, 36.057), xytext=(-8, 6), textcoords="offset points", ha="right", fontsize=9,
             fontweight="bold", color=RED)
axj.set_xlim(128.5, 146); axj.set_ylim(30, 45.6); axj.set_aspect(1 / np.cos(np.deg2rad(38))); axj.axis("off")
steps = ["daily data", "hazards", "baskets", "lift", "year-shuffle test", "networks", "surprise", "next hazards"]
fig.text(.04, 1 - fy(1.72), "   →   ".join(steps), fontsize=11, color=NAVY, va="top")

# ================================================================== the centre: two rings, compound and lagged
top_ring = 1 - fy(2.25); h_ring = fy(5.55)
ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n; XY = np.c_[np.cos(ang), np.sin(ang)]


def ring(x0, title, sub):
    ax = fig.add_axes([x0, top_ring - h_ring, .46, h_ring]); ax.axis("off")
    for k, h_ in enumerate(names):
        c = HCOL[h_]; x, y = XY[k]
        ax.add_patch(Circle((x, y), .075 + .013 * np.sqrt(persist.base_rate[h_]), fc=c, ec="white", lw=1.8, zorder=5))
        ax.text(x, y, f"{persist.base_rate[h_]:.0f}%", ha="center", va="center", fontsize=6.8, color="white",
                fontweight="bold", zorder=6)
        lx, ly = XY[k] * 1.27
        ax.text(lx + .17 * np.sign(round(x, 2)), ly, h_, ha="center", va="center", fontsize=8.6, color=c,
                fontweight="bold", zorder=6)
    ax.set_xlim(-1.75, 1.75); ax.set_ylim(-1.5, 1.85); ax.set_aspect("equal"); ax.set_anchor("N")
    ax.text(0, 1.85, title, ha="center", va="top", fontsize=15, fontweight="bold", color=INK)
    ax.text(0, 1.66, sub, ha="center", va="top", fontsize=9.2, color=INK2)
    return ax


ax = ring(.03, "Compound", f"{len(sig)} pairs strike on the same day more often than chance")
for _, r in sig.sort_values("lift").iterrows():
    ax.plot(*XY[[pos[r.i], pos[r.j]]].T, color=GREY, lw=.7 + 2.0 * np.log2(min(r.lift, 16)), alpha=.42, zorder=2,
            solid_capstyle="round")
ax.legend([Line2D([], [], color=GREY, lw=.7 + 2.0, alpha=.5), Line2D([], [], color=GREY, lw=.7 + 2.0 * 3, alpha=.5)],
          ["2 × as often", "8 × as often"], loc="lower center", bbox_to_anchor=(.5, -.01), ncol=2, fontsize=8.6,
          frameon=False, handlelength=3)

ax = ring(.51, "Lagged association", f"{len(lsig)} links: hazard i today, hazard j within 3 days")
for _, r in lsig.iterrows():
    o = (r.i, r.j) in ORD
    ax.add_patch(FancyArrowPatch(XY[pos[r.i]], XY[pos[r.j]], connectionstyle="arc3,rad=.22",
                                 arrowstyle="-|>,head_length=7,head_width=4", lw=.7 + 1.5 * np.log2(r.lift),
                                 color=RED if o else "#a9a8a3", alpha=.9, zorder=3 if o else 2, shrinkA=13, shrinkB=16))
ax.legend([Line2D([], [], color=RED, lw=2.2), Line2D([], [], color="#a9a8a3", lw=2.2)],
          ["i comes before j (order tested)", "order not significant"], loc="lower center", bbox_to_anchor=(.5, -.01),
          ncol=2, fontsize=8.6, frameon=False, handlelength=3)
fig.text(.5, top_ring - h_ring + fy(.02), "Tsukuba, Japan, 1991–2020  ·  node: % of days with the hazard",
         ha="center", va="top", fontsize=8.8, color=MUTED)

# ================================================================== the panels below, in the order of the workflow
L, Rr, G = .04, .96, .03
w3 = (Rr - L - 2 * G) / 3
col = lambda k: L + k * (w3 + G)
row_h = fy(2.6)
GAP = fy(.32)


def matrix(ax, M, rows, cols, cmap, vmin, vmax, fmt, light, log=False):
    V = np.log2(np.clip(M, 2.0 ** vmin, 2.0 ** vmax)) if log else M
    im = ax.imshow(V, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for r in range(M.shape[0]):
        for c in range(M.shape[1]):
            if np.isfinite(M[r, c]):
                ax.text(c, r, fmt(M[r, c]), ha="center", va="center", fontsize=5.2,
                        color="white" if light(V[r, c]) else INK)
    ax.set_yticks(range(len(rows)), rows, fontsize=6.3)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", rotation_mode="anchor", fontsize=6.1)
    ax.set_facecolor("none"); ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]
    color_ticks(ax.get_yticklabels()); color_ticks(ax.get_xticklabels())
    return im


# --- row 1: the data, the hazards, the baskets
y1 = top_ring - h_ring - fy(.4) - row_h
card(col(0), y1, w3, row_h, "a", "Hazards through the year", "% of days with the hazard, by month")
ax = fig.add_axes([col(0) + .068, y1 + fy(.3), w3 - .07, row_h - fy(.95)])
M = monthly.T.values
ax.imshow(M, aspect="auto", cmap=SEQ, vmin=0, vmax=24)
for r in range(n):
    for c in range(12):
        ax.text(c, r, f"{M[r, c]:.0f}", ha="center", va="center", fontsize=5.2, color="white" if M[r, c] > 13 else INK)
ax.set_yticks(range(n), names, fontsize=6.3); ax.set_xticks(range(12), list("JFMAMJJASOND"), fontsize=7)
ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]; color_ticks(ax.get_yticklabels())

card(col(1), y1, w3, row_h, "b", "Persistence", "chance of the hazard tomorrow if today, against any day")
ax = fig.add_axes([col(1) + .07, y1 + fy(.45), w3 - .08, row_h - fy(1.1)]); clean(ax)
P = persist.loc[names]; yy = np.arange(n)
ax.hlines(yy, P.base_rate, P.tomorrow_given_today, color=[HCOL[h] for h in names], lw=2.2, alpha=.55)
ax.scatter(P.base_rate, yy, s=16, color="#bdbcb7", zorder=3, label="any day")
ax.scatter(P.tomorrow_given_today, yy, s=30, color=[HCOL[h] for h in names], zorder=4, label="after a hazard day")
ax.set_yticks(yy, names, fontsize=6.3); color_ticks(ax.get_yticklabels()); ax.invert_yaxis()
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("% of days", fontsize=7.5, color=INK2); ax.legend(fontsize=6.6, frameon=False, loc="lower right")

card(col(2), y1, w3, row_h, "c", "Baskets", "hazards per day and per 5-day basket")
ax = fig.add_axes([col(2) + .035, y1 + fy(.45), w3 - .04, row_h - fy(1.1)]); clean(ax)
k_ = size.index.values
ax.bar(k_ - .2, size.days, .4, color="#bdbcb7", label="day")
ax.bar(k_ + .2, size.baskets_5day, .4, color=BLUE, label="5-day basket")
ax.set_xlim(-.7, 8.7); ax.set_xlabel("hazards in the basket", fontsize=7.5, color=INK2)
ax.set_ylabel("% of baskets", fontsize=7.5, color=INK2); ax.legend(fontsize=6.8, frameon=False)

# --- row 2: together, tested, the strongest
y2 = y1 - GAP - row_h
card(col(0), y2, w3, row_h, "d", "Lift", "times more often together than if independent")
ax = fig.add_axes([col(0) + .068, y2 + fy(.62), w3 - .1, row_h - fy(1.25)])
Lt = L0.values[1:, :-1]; Lt = np.where(np.tril(np.ones((n - 1, n - 1), bool)), Lt, np.nan)
im = matrix(ax, Lt, names[1:], names[:-1], DIV, -3, 3, lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}",
            lambda v: abs(v) > 2.1, log=True)
cax = fig.add_axes([col(0) + w3 - .022, y2 + fy(.8), .006, row_h - fy(1.5)])
cb = fig.colorbar(im, cax=cax, ticks=[-3, 0, 3]); cb.outline.set_visible(False)
cb.ax.set_yticklabels(["≤⅛", "1", "≥8"], fontsize=6.3); cb.ax.tick_params(length=0)

card(col(1), y2, w3, row_h, "e", "Tested, not just counted", "observed lift (red), shuffled years (grey)")
ax = fig.add_axes([col(1) + .105, y2 + fy(.45), w3 - .11, row_h - fy(1.1)]); clean(ax)
T = pairs.sort_values("lift", ascending=False).head(10).reset_index(drop=True)
for k, r in T.iterrows():
    ax.plot([max(r.year_shuffle_lo, .3), r.year_shuffle_hi], [k, k], color="#cfcec9", lw=4.5, solid_capstyle="round")
    ax.scatter(r.lift, k, s=24, color=RED, edgecolor="white", lw=.6, zorder=3)
ax.axvline(1, color=INK2, lw=.6, ls=":")
ax.set_xscale("log"); ax.set_xlim(.4, 70); ax.set_xticks([1, 10], ["1", "10"]); ax.minorticks_off()
ax.set_yticks(range(len(T)), T.i + " + " + T.j, fontsize=5.9); ax.invert_yaxis()
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("lift (log scale)", fontsize=7.5, color=INK2)

card(col(2), y2, w3, row_h, "f", "Strongest triples", "three hazards on the same day: lift")
ax = fig.add_axes([col(2) + .13, y2 + fy(.45), w3 - .14, row_h - fy(1.1)]); clean(ax)
Tr = triples.head(8).iloc[::-1]
ax.barh(range(len(Tr)), Tr.lift, color=RED, alpha=.8, height=.62)
for k, (_, r) in enumerate(Tr.iterrows()):
    ax.text(r.lift, k, f" {r.n_days} d", va="center", fontsize=5.8, color=INK2)
ax.set_yticks(range(len(Tr)), [t.replace("+", " + ") for t in Tr.triple], fontsize=5.4)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("lift", fontsize=7.5, color=INK2); ax.set_xlim(0, Tr.lift.max() * 1.22)

# --- row 3: unusual combinations, the whole width (a time line)
y3 = y2 - GAP - fy(2.15)
card(L, y3, Rr - L, fy(2.15), "g", "Unusual combinations",
     "surprise of 5-day baskets with ≥ 3 hazards; red: beyond the training 90th percentile, in years the method has not seen")
axs = fig.add_axes([L + .045, y3 + fy(.3), Rr - L - .05, fy(2.15) - fy(.85)]); clean(axs)
thr = surprise.threshold.iloc[0]; flag = surprise[surprise.unusual]
axs.axvspan(pd.Timestamp("2011-01-01"), surprise.index.max() + pd.Timedelta(days=60), color="#eaf1fa", zorder=0)
axs.scatter(surprise.index, surprise.surprise, s=6, color="#bdbcb7", lw=0, zorder=1)
axs.axhline(thr, color=RED, lw=.9, zorder=2)
axs.scatter(flag.index, flag.surprise, s=24, color=RED, edgecolor="white", lw=.5, zorder=3)
for (d, r), dy in zip(flag.sort_values("surprise", ascending=False).head(2).iterrows(), (-12, 10)):
    axs.annotate(r.hazards.replace("+", " + "), (d, r.surprise), xytext=(-10, dy), textcoords="offset points",
                 fontsize=7.6, ha="right", va="center", color=RED, fontweight="bold")
ymin, ymax = surprise.surprise.min() - .06, surprise.surprise.max() + .12
axs.set_ylim(ymin, ymax)
axs.text(pd.Timestamp("2010-06-01"), ymax - .03, "training years", ha="right", va="top", fontsize=8, color=MUTED)
axs.text(pd.Timestamp("2011-06-01"), ymax - .03, "test years", ha="left", va="top", fontsize=8, color=BLUE,
         fontweight="bold")
axs.set_ylabel("surprise", fontsize=8, color=INK2)
axs.set_xlim(surprise.index.min() - pd.Timedelta(days=90), surprise.index.max() + pd.Timedelta(days=60))

# --- row 4: anticipation
y4 = y3 - GAP - row_h
card(col(0), y4, w3, row_h, "h", "Tomorrow, given today", "odds ratio of j tomorrow when i today")
ax = fig.add_axes([col(0) + .068, y4 + fy(.62), w3 - .1, row_h - fy(1.25)])
OR = odds.loc[names, names].values
im = matrix(ax, OR, names, names, DIV, -3, 3, lambda v: f"{v:.1f}" if v < 10 else f"{v:.0f}",
            lambda v: abs(v) > 2.1, log=True)
ax.set_ylabel("today", fontsize=7, color=INK2); ax.set_xlabel("tomorrow", fontsize=7, color=INK2, labelpad=1)
cax = fig.add_axes([col(0) + w3 - .022, y4 + fy(.8), .006, row_h - fy(1.5)])
cb = fig.colorbar(im, cax=cax, ticks=[-3, 0, 3]); cb.outline.set_visible(False)
cb.ax.set_yticklabels(["≤⅛", "1", "≥8"], fontsize=6.3); cb.ax.tick_params(length=0)

card(col(1), y4, w3, row_h, "i", "Next-day model", "ROC-AUC in the test years, all hazards today")
ax = fig.add_axes([col(1) + .07, y4 + fy(.45), w3 - .08, row_h - fy(1.1)]); clean(ax)
A = auc.loc[names].sort_values("full"); yy = np.arange(n)
ax.barh(yy, A.full - .5, left=.5, color=[HCOL[h] for h in A.index], alpha=.85, height=.62)
ax.scatter(A.persistence, yy, marker="|", s=90, color=INK, lw=1.4, zorder=3, label="persistence only")
ax.set_yticks(yy, A.index, fontsize=6.3); color_ticks(ax.get_yticklabels())
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_xlim(.5, 1)
ax.set_xlabel("ROC-AUC", fontsize=7.5, color=INK2); ax.legend(fontsize=6.6, frameon=False, loc="lower right")

card(col(2), y4, w3, row_h, "j", "What comes next?", "recall@k of the next 4 days' hazards")
ax = fig.add_axes([col(2) + .04, y4 + fy(.45), w3 - .045, row_h - fy(1.1)]); clean(ax)
RCOL = {"random": "#c9c8c3", "climatology": "#1b9e77", "popularity": GREY, "arm": BLUE, "arm_lag": NAVY}
RN = {"random": "random", "climatology": "climatology", "popularity": "popularity", "arm": "ARM", "arm_lag": "ARM-lag"}
for m, c in RCOL.items():
    strong = m.startswith("arm")
    ax.plot(recall.index, recall[m], marker="o", ms=3 if strong else 2.5, color=c, lw=2 if strong else 1.1,
            ls="--" if m in ("random", "climatology") else "-", label=RN[m], zorder=3 if strong else 2)
ax.set_xlabel("k (length of the warning list)", fontsize=7.5, color=INK2); ax.set_ylim(0, 1)
ax.legend(fontsize=6.4, frameon=False, loc="lower right")

# ================================================================== footer
fig.text(L, fy(.18), "Data: Japan Meteorological Agency, Tsukuba (Tateno); training 1991–2010, test 2011–2020. "
         "Map: ERA5-Land land mask. Made by tests/end_to_end_tsukuba.ipynb.", fontsize=8, color=MUTED, va="bottom")
fig.text(Rr, fy(.18), "github.com/AtmosSciTools/HazardBasket", fontsize=9.5, color=NAVY, fontweight="bold",
         ha="right", va="bottom")

out = ROOT / "assets" / "hazardbasket_poster.png"
out = Path(sys.argv[2]) if len(sys.argv) > 2 else out            # e.g. a print copy at a higher resolution
fig.savefig(out, dpi=int(sys.argv[3]) if len(sys.argv) > 3 else 170, facecolor="white")
print("wrote", out, f"(bottom of the last row at {y4:.3f})")
