"""Draw the two figures of the README, assets/hazardbasket_overview.png (four panels) and
assets/hazardbasket_workflow.png (every step), both from the tables written by
tests/end_to_end_tsukuba.ipynb (tests/output/). Run from the repository root after the notebook:

    python assets/make_overview.py

The PNG is kept in the repository as a fixed image; running the notebook on other data does not change it.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "tests" / "output"
sys.path.insert(0, str(ROOT))
import figstyle as fs  # noqa: E402

fs.use()
INK, INK2, MUTED = "#1d1d1b", "#55544f", "#8a8984"
CARD = "#f6f5f1"
RED, BLUE, NAVY = "#c0392b", "#2c6fbb", "#14365f"
HCOL = {"WET5": "#2a9d8f", "WARMDAY": "#c0392b", "WARMNIGHT": "#e08a1e", "COLDNIGHT": "#2c6fbb", "DRY30": "#a07040", "DRYAIR": "#b0a030",
        "HUMID": "#3a9a5b", "HEAVYRAIN": "#1f4e79", "INTENSE1H": "#4aa3df", "GUST": "#7b4fa0", "LOWSUN": "#777777"}

read = lambda f, **k: pd.read_csv(OUT / f, **k)
persist = read("02_persistence.csv", index_col=0)
pairs, lagged, order = read("05_pairs.csv"), read("05_lagged_pairs.csv"), read("05_order.csv")
surprise = read("06_surprise.csv", index_col=0, parse_dates=True)
names = list(persist.index); n = len(names); pos = {h: k for k, h in enumerate(names)}

fig = plt.figure(figsize=(16, 7.8), facecolor="white")


def card(x0, y0, w, h, head, sub):
    """A rounded panel card with a bold headline and a grey key message."""
    fig.add_artist(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.01", transform=fig.transFigure,
                                  fc=CARD, ec="none", zorder=-10))
    fig.text(x0 + .014, y0 + h - .02, head, fontsize=15, fontweight="bold", color=INK, va="top")
    fig.text(x0 + .014, y0 + h - .056, sub, fontsize=10, color=INK2, va="top")
    return x0, y0, w, h


# ------------------------------------------------------------------ header
fig.text(.012, .988, "HazardBasket", fontsize=30, fontweight="bold", color=INK, va="top")
fig.text(.205, .976, "Which weather hazards strike together, and which follow one another?",
         fontsize=15, color=INK, va="top")
fig.text(.205, .942, "Hazards are items, days are baskets: market-basket analysis finds the patterns, a year-shuffle "
         "reference tests them.", fontsize=11, color=INK2, va="top")
steps = ["daily data", "hazards", "baskets", "lift", "year-shuffle test", "networks", "surprise", "anticipation"]
hx = fig.add_axes([.012, .835, .976, .055]); hx.axis("off"); hx.set_xlim(0, 1); hx.set_ylim(0, 1)
cw = 1 / len(steps)
for k, s in enumerate(steps):
    x = k * cw
    hx.add_patch(FancyBboxPatch((x + .004, .06), cw - .024, .88, boxstyle="round,pad=0,rounding_size=0.3",
                                mutation_aspect=1 / 20, fc="#eaf1fa", ec="none"))
    hx.scatter([x + .021], [.5], s=210, color=BLUE, zorder=3)
    hx.text(x + .021, .5, str(k + 1), ha="center", va="center", fontsize=9, color="white", fontweight="bold", zorder=4)
    hx.text(x + .038, .5, s, ha="left", va="center", fontsize=10.5, color=NAVY)
    if k:
        hx.annotate("", xy=(x + .004, .5), xytext=(x - .019, .5), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.2))

# ------------------------------------------------------------------ networks
ang = np.pi / 2 - 2 * np.pi * np.arange(n) / n; XY = np.c_[np.cos(ang), np.sin(ang)]
wid = lambda l_: .9 + 2.0 * np.log2(l_)
ORD = set(zip(order.loc[order.ordered, "first"], order.loc[order.ordered, "second"]))
sig = pairs[pairs["class"] == "more"]; lsig = lagged[lagged["class"] == "more"]


def network_axes(x0, y0, w, h):
    ax = fig.add_axes([x0 + .006, y0 + .07, w - .012, h - .16]); ax.axis("off"); ax.set_anchor("C")
    ax.scatter(*XY.T, s=330 + 50 * persist.base_rate.values, c=[HCOL[h_] for h_ in names], edgecolor="white", lw=1.8, zorder=4)
    for k, h_ in enumerate(names):
        ax.text(*(XY[k] * 1.2 + [.26 * np.sign(round(XY[k, 0], 2)), 0]), h_, ha="center", va="center", fontsize=9,
                color=HCOL[h_], fontweight="bold", zorder=5)
    ax.set_xlim(-1.66, 1.66); ax.set_ylim(-1.28, 1.24); ax.set_aspect("equal")
    return ax


x0, y0, w, h = card(.012, .05, .30, .765, "Compound", f"{len(sig)} pairs strike on the same day more often than chance")
ax = network_axes(x0, y0, w, h)
for _, r in sig.sort_values("lift").iterrows():
    ax.plot(*XY[[pos[r.i], pos[r.j]]].T, color="#6b6a66", lw=wid(min(r.lift, 16)), alpha=.5, zorder=2, solid_capstyle="round")
ax.legend([Line2D([], [], color="#6b6a66", lw=wid(2), alpha=.55), Line2D([], [], color="#6b6a66", lw=wid(8), alpha=.55)],
          ["2 × as often", "8 × as often"], loc="lower center", bbox_to_anchor=(.5, -.12), ncol=2, fontsize=9, handlelength=2.4)

x0, y0, w, h = card(.322, .05, .30, .765, "Cascade", f"{len(lsig)} links: hazard i today, hazard j within 3 days")
ax = network_axes(x0, y0, w, h)
for _, r in lsig.iterrows():
    ax.add_patch(FancyArrowPatch(XY[pos[r.i]], XY[pos[r.j]], connectionstyle="arc3,rad=.2",
                                 arrowstyle="-|>,head_length=8,head_width=4.5", lw=wid(r.lift),
                                 color=RED if (r.i, r.j) in ORD else "#8a8984", alpha=.9, zorder=2, shrinkA=13, shrinkB=15))
ax.legend([Line2D([], [], color=RED, lw=2.5), Line2D([], [], color="#8a8984", lw=2.5)],
          ["i comes before j (order tested)", "order not significant"], loc="lower center", bbox_to_anchor=(.5, -.12),
          ncol=2, fontsize=9, handlelength=2.4)

# ------------------------------------------------------------------ the test
x0, y0, w, h = card(.632, .445, .356, .37, "Tested, not just counted",
                    "observed lift (red) against years shuffled at random (grey)")
ax = fig.add_axes([x0 + .118, y0 + .055, w - .135, h - .135]); ax.set_facecolor("none")
T = pairs.sort_values("lift", ascending=False).head(8).reset_index(drop=True)
for k, r in T.iterrows():
    ax.plot([max(r.year_shuffle_lo, .3), r.year_shuffle_hi], [k, k], color="#cfcec9", lw=7, solid_capstyle="round", zorder=1)
    ax.plot([1, r.lift], [k, k], color=RED, lw=1, alpha=.45, zorder=2)
    ax.scatter(r.lift, k, s=60, color=RED, edgecolor="white", lw=1, zorder=3)
ax.axvline(1, color=INK2, lw=.7, ls=":")
ax.text(1.06, -.95, "independent", fontsize=8, color=MUTED, va="center")
ax.set_xscale("log"); ax.set_xlim(.4, 70); ax.set_xticks([.5, 1, 2, 5, 10, 50], ["0.5", "1", "2", "5", "10", "50"], fontsize=9)
ax.minorticks_off(); ax.set_yticks(range(len(T)), T.i + " + " + T.j, fontsize=8.6); ax.set_ylim(len(T) - .5, -1.3)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.spines["bottom"].set_color("#c9c8c3")
ax.set_xlabel("times more often than independent (lift)", fontsize=9, color=INK2)

# ------------------------------------------------------------------ surprise
x0, y0, w, h = card(.632, .05, .356, .38, "Unusual combinations",
                    "5-day baskets whose hazards rarely meet, flagged in unseen years")
ax = fig.add_axes([x0 + .045, y0 + .05, w - .06, h - .13]); ax.set_facecolor("none")
thr = surprise.threshold.iloc[0]; flag = surprise[surprise.unusual]
ax.axvspan(pd.Timestamp("2011-01-01"), surprise.index.max() + pd.Timedelta(days=60), color="#eaf1fa", zorder=0)
ax.scatter(surprise.index, surprise.surprise, s=6, color="#bdbcb7", lw=0, zorder=1)
ax.axhline(thr, color=RED, lw=1, zorder=2)
ax.scatter(flag.index, flag.surprise, s=26, color=RED, edgecolor="white", lw=.6, zorder=3)
top = flag.sort_values("surprise", ascending=False).iloc[0]
ax.annotate(top.hazards.replace("+", " + "), (flag.surprise.idxmax(), top.surprise), xytext=(-12, -14),
            textcoords="offset points", fontsize=8.8, ha="right", va="center", color=RED, fontweight="bold")
ymin = surprise.surprise.min() - .06
ymax = surprise.surprise.max() + .12; ax.set_ylim(ymin, ymax)
ax.text(pd.Timestamp("2010-06-01"), ymax - .03, "training years", ha="right", va="top", fontsize=8.5, color=MUTED)
ax.text(pd.Timestamp("2011-06-01"), ymax - .03, "test years", ha="left", va="top", fontsize=8.5, color=BLUE, fontweight="bold")
ax.set_ylabel("surprise", fontsize=9, color=INK2); ax.tick_params(labelsize=8.5)
for s in ("left", "bottom"):
    ax.spines[s].set_color("#c9c8c3")
ax.set_xlim(surprise.index.min() - pd.Timedelta(days=90), surprise.index.max() + pd.Timedelta(days=60))

# ------------------------------------------------------------------ footer
fig.text(.012, .012, "One station, Tsukuba (Japan), 1991–2020; data: Japan Meteorological Agency. "
         "Made by tests/end_to_end_tsukuba.ipynb.", fontsize=8.5, color=MUTED, va="bottom")
fig.text(.988, .012, "github.com/AtmosSciTools/HazardBasket", fontsize=9.5, color=NAVY, fontweight="bold", ha="right", va="bottom")

out = ROOT / "assets" / "hazardbasket_overview.png"
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", out.relative_to(ROOT))


# ================================================================== the second figure: every step on one page
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

SEQ = LinearSegmentedColormap.from_list("seq", ["#ffffff", "#c6dbef", "#4a8fc8", "#0d3b6e"])
DIV = LinearSegmentedColormap.from_list("div", ["#2c6fbb", "#9cc2ee", "#f4f3ef", "#f2a48e", "#c0392b"])
monthly = read("02_monthly_frequency.csv", index_col=0)
L0 = read("04_lift_same_day.csv", index_col=0)
auc = read("07_auc.csv", index_col=0)
recall = read("08_recall_at_k.csv", index_col=0)
interval = read("08_recall3_interval.csv", index_col=0)

fig = plt.figure(figsize=(16, 9.6), facecolor="white")


def card2(x0, y0, w, h, letter, head, sub):
    fig.add_artist(FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure,
                                  fc=CARD, ec="none", zorder=-10))
    fig.text(x0 + .011, y0 + h - .014, letter, fontsize=12, fontweight="bold", color=BLUE, va="top")
    fig.text(x0 + .026, y0 + h - .014, head, fontsize=11.5, fontweight="bold", color=INK, va="top")
    fig.text(x0 + .026, y0 + h - .038, sub, fontsize=8.3, color=INK2, va="top")
    return x0, y0, w, h


def color_ticks(labels):
    for t in labels:
        t.set_color(HCOL.get(t.get_text(), INK2)); t.set_fontweight("bold")


fig.text(.012, .99, "HazardBasket", fontsize=24, fontweight="bold", color=INK, va="top")
fig.text(.165, .982, "every step of the workflow on one station: Tsukuba, Japan, 1991–2020", fontsize=13, color=INK2, va="top")
steps2 = [("daily data", ""), ("hazards", "a"), ("baskets", ""), ("lift", "b"), ("shuffle test", "e"),
          ("networks", "c, d"), ("surprise", "f"), ("next hazards", "g"), ("evaluation", "g")]
hx = fig.add_axes([.012, .885, .976, .05]); hx.axis("off"); hx.set_xlim(0, 1); hx.set_ylim(0, 1)
cw = 1 / len(steps2)
for k, (s, p) in enumerate(steps2):
    x = k * cw
    hx.add_patch(FancyBboxPatch((x + .003, .06), cw - .02, .88, boxstyle="round,pad=0,rounding_size=0.3",
                                mutation_aspect=1 / 20, fc="#eaf1fa", ec="none"))
    hx.scatter([x + .018], [.5], s=170, color=BLUE, zorder=3)
    hx.text(x + .018, .5, str(k + 1), ha="center", va="center", fontsize=8.5, color="white", fontweight="bold", zorder=4)
    hx.text(x + .032, .5, s, ha="left", va="center", fontsize=9.6, color=NAVY)
    if p:
        hx.text(x + cw - .022, .5, p, ha="right", va="center", fontsize=8.5, color=MUTED, style="italic")
    if k:
        hx.annotate("", xy=(x + .003, .5), xytext=(x - .016, .5), arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.1))

G, X0, TOT = .01, .012, .976
w4 = (TOT - 3 * G) / 4
R1, R2 = (.455, .415), (.04, .405)

# (a) hazards by month
x0, y0, w, h = card2(X0, R1[0], w4, R1[1], "a", "Hazards", "% of days with the hazard, by month (training years)")
ax = fig.add_axes([x0 + .072, y0 + .03, w - .085, h - .1])
M = monthly.T.values
ax.imshow(M, aspect="auto", cmap=SEQ, vmin=0, vmax=24)
for r in range(n):
    for c in range(12):
        ax.text(c, r, f"{M[r, c]:.0f}", ha="center", va="center", fontsize=6, color="white" if M[r, c] > 13 else INK)
ax.set_yticks(range(n), names, fontsize=7); ax.set_xticks(range(12), list("JFMAMJJASOND"), fontsize=7.5)
ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]; color_ticks(ax.get_yticklabels())

# (b) same-day lift, lower triangle without the empty row and column
x0, y0, w, h = card2(X0 + (w4 + G), R1[0], w4, R1[1], "b", "Lift", "times more often together than if independent")
ax = fig.add_axes([x0 + .07, y0 + .085, w - .115, h - .15])
Lt = L0.values[1:, :-1]; mask = np.tril(np.ones((n - 1, n - 1), bool))
im = ax.imshow(np.log2(np.clip(np.where(mask, Lt, np.nan), 1 / 8, 8)), cmap=DIV, vmin=-3, vmax=3)
for r in range(n - 1):
    for c in range(n - 1):
        if mask[r, c]:
            v = Lt[r, c]
            ax.text(c, r, f"{v:.1f}" if v < 10 else f"{v:.0f}", ha="center", va="center", fontsize=5.4,
                    color="white" if abs(np.log2(np.clip(v, 1 / 8, 8))) > 2.1 else INK)
ax.set_yticks(range(n - 1), names[1:], fontsize=6.8); ax.set_xticks(range(n - 1), names[:-1], rotation=90, fontsize=6.8)
ax.tick_params(length=0); [s_.set_visible(False) for s_ in ax.spines.values()]
color_ticks(ax.get_yticklabels()); color_ticks(ax.get_xticklabels())
cax = fig.add_axes([x0 + w - .028, y0 + .12, .007, h - .23])
cb = fig.colorbar(im, cax=cax, ticks=[-3, -2, -1, 0, 1, 2, 3]); cb.outline.set_visible(False)
cb.ax.set_yticklabels(["≤⅛", "¼", "½", "1", "2", "4", "≥8"], fontsize=7); cb.ax.tick_params(length=0)


def small_network(x0, y0, w, h):
    ax = fig.add_axes([x0 + .005, y0 + .045, w - .01, h - .1]); ax.axis("off"); ax.set_anchor("C")
    ax.scatter(*XY.T, s=150 + 24 * persist.base_rate.values, c=[HCOL[h_] for h_ in names], edgecolor="white", lw=1.2, zorder=4)
    for k, h_ in enumerate(names):
        ax.text(*(XY[k] * 1.22 + [.27 * np.sign(round(XY[k, 0], 2)), 0]), h_, ha="center", va="center", fontsize=6.8,
                color=HCOL[h_], fontweight="bold", zorder=5)
    ax.set_xlim(-1.72, 1.72); ax.set_ylim(-1.3, 1.26); ax.set_aspect("equal")
    return ax


x0, y0, w, h = card2(X0 + 2 * (w4 + G), R1[0], w4, R1[1], "c", "Compound", f"{len(sig)} same-day pairs beyond the reference")
ax = small_network(x0, y0, w, h)
for _, r in sig.sort_values("lift").iterrows():
    ax.plot(*XY[[pos[r.i], pos[r.j]]].T, color="#6b6a66", lw=.6 + 1.4 * np.log2(min(r.lift, 16)), alpha=.5, zorder=2,
            solid_capstyle="round")
x0, y0, w, h = card2(X0 + 3 * (w4 + G), R1[0], w4, R1[1], "d", "Cascade",
                     f"{len(lsig)} links i → j within 3 days; red: order significant")
ax = small_network(x0, y0, w, h)
for _, r in lsig.iterrows():
    ax.add_patch(FancyArrowPatch(XY[pos[r.i]], XY[pos[r.j]], connectionstyle="arc3,rad=.2",
                                 arrowstyle="-|>,head_length=5,head_width=3", lw=.6 + 1.4 * np.log2(r.lift),
                                 color=RED if (r.i, r.j) in ORD else "#8a8984", alpha=.9, zorder=2, shrinkA=9, shrinkB=11))

# (e) the test
x0, y0, w, h = card2(X0, R2[0], w4, R2[1], "e", "Tested, not just counted", "observed lift (red) against shuffled years (grey)")
ax = fig.add_axes([x0 + .108, y0 + .05, w - .122, h - .115]); ax.set_facecolor("none")
T = pairs.sort_values("lift", ascending=False).head(12).reset_index(drop=True)
for k, r in T.iterrows():
    ax.plot([max(r.year_shuffle_lo, .3), r.year_shuffle_hi], [k, k], color="#cfcec9", lw=5, solid_capstyle="round", zorder=1)
    ax.plot([1, r.lift], [k, k], color=RED, lw=.8, alpha=.45, zorder=2)
    ax.scatter(r.lift, k, s=30, color=RED, edgecolor="white", lw=.8, zorder=3)
ax.axvline(1, color=INK2, lw=.6, ls=":")
ax.set_xscale("log"); ax.set_xlim(.4, 70); ax.set_xticks([.5, 1, 2, 5, 10, 50], ["0.5", "1", "2", "5", "10", "50"], fontsize=7.5)
ax.minorticks_off(); ax.set_yticks(range(len(T)), T.i + " + " + T.j, fontsize=6.7); ax.invert_yaxis()
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_xlabel("lift (log scale)", fontsize=8, color=INK2)

# (f) surprise
wf = TOT - 2 * (w4 + G)
x0, y0, w, h = card2(X0 + w4 + G, R2[0], wf, R2[1], "f", "Unusual combinations",
                     "surprise of 5-day baskets with ≥ 3 hazards; red: beyond the training 90th percentile, in the test years")
ax = fig.add_axes([x0 + .045, y0 + .05, w - .06, h - .115]); ax.set_facecolor("none")
thr = surprise.threshold.iloc[0]; flag = surprise[surprise.unusual]
ax.axvspan(pd.Timestamp("2011-01-01"), surprise.index.max() + pd.Timedelta(days=60), color="#eaf1fa", zorder=0)
ax.scatter(surprise.index, surprise.surprise, s=5, color="#bdbcb7", lw=0, zorder=1)
ax.axhline(thr, color=RED, lw=.9, zorder=2)
ax.scatter(flag.index, flag.surprise, s=20, color=RED, edgecolor="white", lw=.5, zorder=3)
for (d, r), dy in zip(flag.sort_values("surprise", ascending=False).head(2).iterrows(), (-12, 10)):
    ax.annotate(r.hazards.replace("+", " + "), (d, r.surprise), xytext=(-10, dy), textcoords="offset points", fontsize=7.4,
                ha="right", va="center", color=RED, fontweight="bold")
ymin, ymax = surprise.surprise.min() - .06, surprise.surprise.max() + .12
ax.set_ylim(ymin, ymax)
ax.text(pd.Timestamp("2010-06-01"), ymax - .03, "training years", ha="right", va="top", fontsize=7.8, color=MUTED)
ax.text(pd.Timestamp("2011-06-01"), ymax - .03, "test years", ha="left", va="top", fontsize=7.8, color=BLUE, fontweight="bold")
ax.set_ylabel("surprise", fontsize=8, color=INK2); ax.tick_params(labelsize=7.5)
ax.set_xlim(surprise.index.min() - pd.Timedelta(days=90), surprise.index.max() + pd.Timedelta(days=60))

# (g) anticipation
x0, y0, w, h = card2(X0 + w4 + G + wf + G, R2[0], w4, R2[1], "g", "Anticipation",
                     "share of the next 4 days' hazards in a top-k list")
ax = fig.add_axes([x0 + .045, y0 + .05, w - .058, h - .115]); ax.set_facecolor("none")
RCOL = {"random": "#c9c8c3", "climatology": "#1b9e77", "popularity": "#6b6a66", "arm": BLUE, "arm_lag": NAVY}
NAME = {"random": "random", "climatology": "climatology", "popularity": "popularity", "arm": "ARM", "arm_lag": "ARM-lag"}
for m, c in RCOL.items():
    strong = m.startswith("arm")
    ax.plot(recall.index, recall[m], marker="o", ms=4 if strong else 3, color=c, lw=2.2 if strong else 1.2,
            ls="--" if m in ("random", "climatology") else "-", label=NAME[m], zorder=3 if strong else 2)
ax.set_xlabel("k (length of the warning list)", fontsize=8, color=INK2); ax.set_ylabel("recall@k, test years", fontsize=8, color=INK2)
ax.tick_params(labelsize=7.5); ax.set_ylim(0, 1); ax.legend(fontsize=7.2, loc="lower right")
ax.text(.04, .96, f"next-day model:\nmedian AUC {auc['full'].median():.2f}", transform=ax.transAxes, fontsize=7.6,
        va="top", color=INK2)

fig.text(.012, .012, "Data: Japan Meteorological Agency, Tsukuba (Tateno); training years 1991–2010, test years 2011–2020. "
         "Made by tests/end_to_end_tsukuba.ipynb.", fontsize=8, color=MUTED, va="bottom")
fig.text(.988, .012, "github.com/AtmosSciTools/HazardBasket", fontsize=9, color=NAVY, fontweight="bold", ha="right", va="bottom")
out = ROOT / "assets" / "hazardbasket_workflow.png"
fig.savefig(out, dpi=200, facecolor="white")
print("wrote", out.relative_to(ROOT))
