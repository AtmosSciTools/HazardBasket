"""Shared figure style for the HazardBasket v1.0 GMD paper (imported by every notebook).

White background, 8-9 pt text, one categorical order (validated for colour-vision deficiency),
one diverging and one sequential map. Identity is never colour-only: lines carry markers and
direct labels.
"""
import os
import struct

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

INK, INK2, MUTED, GRID, PANEL = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#f4f3f0"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")

# methods (fixed order: the recommender family vs baselines)
METHOD_COL = {"arm": ORANGE, "cf": BLUE, "popularity": MUTED, "random": "#c9c8c3",
              "climatology": "#c9c8c3", "persistence": MUTED, "full": BLUE}
METHOD_LAB = {"arm": "ARM (confidence)", "cf": "item-CF (cosine)", "popularity": "popularity",
              "random": "random", "climatology": "climatology", "persistence": "persistence",
              "full": "full sequential"}
# stations, north to south
STATIONS = ["sapporo", "tsukuba", "fukuoka", "naha"]
STATION_LAB = {"sapporo": "Sapporo", "tsukuba": "Tsukuba", "fukuoka": "Fukuoka", "naha": "Naha"}
STATION_COL = {"sapporo": BLUE, "tsukuba": ORANGE, "fukuoka": AQUA, "naha": YELLOW}
STATION_MRK = {"sapporo": "o", "tsukuba": "s", "fukuoka": "^", "naha": "D"}
# hazard families
GROUP_COL = {"heat": RED, "dry": YELLOW, "cold": BLUE, "storm": AQUA}
HAZ8 = ["WARMDAY", "WARMNIGHT", "COLDNIGHT", "HEAVYRAIN", "WET5", "DRY30", "HUMID", "DRYAIR"]
HAZ_GROUP = {"WARMDAY": "heat", "WARMNIGHT": "heat", "COLDNIGHT": "cold", "HEAVYRAIN": "storm", "WET5": "storm",
             "HUMID": "storm", "DRY30": "dry", "DRYAIR": "dry", "LOWSUN": "storm", "INTENSE1H": "storm", "GUST": "storm"}
HAZ_SHORT = {"WARMDAY": "WARMDAY", "WARMNIGHT": "WARMNT", "COLDNIGHT": "COLDNIGHT", "HEAVYRAIN": "HVYRAIN", "WET5": "WET5",
             "DRY30": "DRY30", "HUMID": "HUMID", "DRYAIR": "DRYAIR", "LOWSUN": "LOWSUN", "INTENSE1H": "INT1H", "GUST": "GUST"}
# the twelve locations of the paper (west to east within regions) and the three showcases
LOCS = ["houston", "saopaulo", "madrid", "london", "nairobi", "dubai", "delhi", "singapore", "hanoi", "beijing",
        "tsukuba", "sydney"]                                   # west to east
LOC_LAB = {"tsukuba": "Tsukuba", "beijing": "Beijing", "hanoi": "Hanoi", "singapore": "Singapore", "delhi": "Delhi",
           "dubai": "Dubai", "nairobi": "Nairobi", "madrid": "Madrid", "london": "London", "houston": "Houston",
           "saopaulo": "São Paulo", "sydney": "Sydney"}
SHOW = ["tsukuba", "madrid", "singapore"]
SHOW_COL = {"tsukuba": BLUE, "madrid": ORANGE, "singapore": AQUA}
CLIMATE_COL = {"A": AQUA, "B": YELLOW, "C": BLUE, "D": VIOLET}
CLIMATE_LAB = {"A": "tropical (A)", "B": "arid (B)", "C": "temperate (C)", "D": "continental (D)"}

DIV = LinearSegmentedColormap.from_list("cr_div", [BLUE, "#f1f0ed", RED])
SEQ = LinearSegmentedColormap.from_list("cr_seq", ["#fdf0e8", "#f6b896", "#e7724f", "#b8322f", "#6e1a19"])
SEQ_BLUE = LinearSegmentedColormap.from_list("cr_seqb", ["#eef4fb", "#9cc2ee", BLUE, "#174a87"])
for _cm in (DIV, SEQ, SEQ_BLUE):
    if _cm.name not in mpl.colormaps:
        mpl.colormaps.register(_cm)


def use():
    mpl.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8, "axes.titlesize": 9, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": "#bdbcb7", "axes.linewidth": .6, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": False, "grid.color": GRID, "grid.linewidth": .6,
        "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
        "image.cmap": "cr_seq", "pdf.fonttype": 42,
    })


def panel_label(ax, s, x=-0.02, y=1.02):
    """(a), (b), ... in the GMD style, top-left outside the axes."""
    ax.text(x, y, f"({s})", transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def save(fig, path):
    fig.savefig(path)
    if path.endswith(".png"):
        fig.savefig(path[:-4] + ".pdf")
    try:                                   # show inline when running in a notebook
        from IPython.display import display
        display(fig)
    except ImportError:
        pass
    plt.close(fig)


# ---------------- maps without cartopy: Natural Earth shapefiles + Equal Earth projection ----------------
NE_DIR = os.path.expanduser("~/.local/share/cartopy/shapefiles/natural_earth/physical")


def read_shapes(path):
    """Polygon or polyline parts (lists of (n, 2) lon/lat arrays) from an ESRI .shp file."""
    with open(path, "rb") as f:
        buf = f.read()
    parts_out, pos = [], 100
    while pos + 8 <= len(buf):
        clen = struct.unpack(">i", buf[pos + 4:pos + 8])[0] * 2
        rec = buf[pos + 8:pos + 8 + clen]; pos += 8 + clen
        stype = struct.unpack("<i", rec[:4])[0]
        if stype not in (3, 5):
            continue
        nparts, npts = struct.unpack("<2i", rec[36:44])
        idx = list(struct.unpack(f"<{nparts}i", rec[44:44 + 4 * nparts])) + [npts]
        pts = np.frombuffer(rec[44 + 4 * nparts:44 + 4 * nparts + 16 * npts], "<f8").reshape(npts, 2)
        parts_out += [pts[a:b] for a, b in zip(idx[:-1], idx[1:])]
    return parts_out


def equal_earth(lon, lat):
    """Equal Earth projection (Savric et al., 2018), lon/lat in degrees -> x, y (unit sphere)."""
    A1, A2, A3, A4 = 1.340264, -0.081106, 0.000893, 0.003796
    lam, phi = np.deg2rad(np.asarray(lon, float)), np.deg2rad(np.asarray(lat, float))
    th = np.arcsin(np.sqrt(3) / 2 * np.sin(phi))
    x = 2 * np.sqrt(3) * lam * np.cos(th) / (3 * (9 * A4 * th ** 8 + 7 * A3 * th ** 6 + 3 * A2 * th ** 2 + A1))
    y = A4 * th ** 9 + A3 * th ** 7 + A2 * th ** 3 + A1 * th
    return x, y
