"""Build the gallery (assets/gallery/): a thumbnail of every figure of the end-to-end notebook and of the paper, and
the page assets/gallery/README.md that shows them in a grid, like the matplotlib gallery. Run from the repository
root after tests/end_to_end_tsukuba.ipynb (and, for the paper's figures, paper/run_all.sh):

    python assets/make_gallery.py

The thumbnails are kept in the repository; running the notebook on other data does not change them.
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
GAL = ROOT / "assets" / "gallery"
W, H = 520, 340                      # every thumbnail is fitted into this box, so that the grid lines up

NOTEBOOK = ROOT / "tests" / "output" / "figures"
STEPS = [("1_data.png", "Daily data and a calendar-day threshold"),
         ("2_hazards.png", "Hazards: monthly frequency and persistence"),
         ("3_baskets.png", "Baskets: pairs together, hazards per basket"),
         ("4_lift.png", "Lift on the same day and within 3 days"),
         ("5_year_shuffle_test.png", "Observed lift against shuffled years"),
         ("5b_hazard_networks.png", "Compound and cascade networks"),
         ("6_surprise.png", "Unusual combinations (surprise)"),
         ("7_next_day_model.png", "Next-day model: AUC and odds ratios"),
         ("8_evaluation.png", "Ranking the next hazards: recall@k")]
PAPER = ROOT / "paper" / "figures"
FIGS = [("Fig01.png", "Fig. 1", "The framework: hazards as items, days as baskets"),
        ("Fig02.png", "Fig. 2", "Synthetic climates: the year-shuffle reference finds planted links"),
        ("Fig03.png", "Fig. 3", "Hazards and baskets at Tsukuba"),
        ("Fig04.png", "Fig. 4", "Lift against the year-shuffled reference"),
        ("Fig05.png", "Fig. 5", "Compound and cascade networks at Tsukuba"),
        ("Fig06.png", "Fig. 6", "Same-day associations across Japan"),
        ("Fig07.png", "Fig. 7", "Next-day odds ratios across Japan"),
        ("Fig08.png", "Fig. 8", "Next-day networks at ten cities"),
        ("Fig09.png", "Fig. 9", "Anticipation at Tsukuba"),
        ("Fig10.png", "Fig. 10", "Gain in anticipation across Japan"),
        ("Fig11.png", "Fig. 11", "Unusual 5-day combinations across Japan"),
        ("FigC01.png", "Fig. C1", "Field significance of same-day associations"),
        ("FigC02.png", "Fig. C2", "Same-day networks at ten cities"),
        ("FigC05.png", "Fig. C3", "Surprise across Japan"),
        ("FigC06.png", "Fig. C4", "Triple combinations across Japan"),
        ("FigC07.png", "Fig. C5", "Sensitivity to user choices"),
        ("FigC08.png", "Fig. C6", "Effect of the basket width"),
        ("FigC09.png", "Fig. C7", "Days or 5-day baskets across Japan")]


def thumb(src: Path, name: str) -> str:
    im = Image.open(src).convert("RGB")
    bw, bh = int(W * 1.5), int(H * 1.5)                    # 1.5x for sharp display on high-resolution screens
    fit, fill = min(bw / im.width, bh / im.height), max(bw / im.width, bh / im.height)
    s = min(fill, fit * 1.8)                               # fill the box, but crop at most part of a tall or wide figure
    im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    x0 = max(0, (im.width - bw) // 2); y0 = 0 if im.height > bh * 1.3 else max(0, (im.height - bh) // 2)
    im = im.crop((x0, y0, x0 + min(bw, im.width), y0 + min(bh, im.height)))     # tall figures: keep the top
    box = Image.new("RGB", (bw, bh), "white")
    box.paste(im, ((bw - im.width) // 2, (bh - im.height) // 2))
    box.save(GAL / name, optimize=True)
    return name


def grid(cells, ncol=3):
    rows = ["| " + " | ".join([" "] * ncol) + " |", "|" + "---|" * ncol]
    for i in range(0, len(cells), ncol):
        row = cells[i:i + ncol] + [" "] * (ncol - len(cells[i:i + ncol]))
        rows.append("| " + " | ".join(row) + " |")
    return "\n".join(rows)


GAL.mkdir(parents=True, exist_ok=True)
nb_cells = []
for k, (f, cap) in enumerate(STEPS, 1):
    if (NOTEBOOK / f).exists():
        t = thumb(NOTEBOOK / f, "nb_" + f)
        nb_cells.append(f'<a href="../../tests/end_to_end_tsukuba.ipynb"><img src="{t}" width="100%"></a><br>'
                        f'<b>Step {f.split("_")[0]}</b> · {cap}')
paper_cells = []
for f, no, cap in FIGS:
    if (PAPER / f).exists():
        t = thumb(PAPER / f, "paper_" + f)
        paper_cells.append(f'<a href="../../paper/figures/{f}"><img src="{t}" width="100%"></a><br><b>{no}</b> · {cap}')

page = f"""# Gallery

Every figure that HazardBasket makes, as in the matplotlib gallery. Click a picture to open the notebook or the full
figure. Thumbnails are made by `assets/make_gallery.py`.

## One station from start to end

The steps of [`tests/end_to_end_tsukuba.ipynb`](../../tests/end_to_end_tsukuba.ipynb): one weather station
(Tsukuba, Japan, 1991–2020), sample data included, about 10 s.

{grid(nb_cells)}

## The paper

The figures of the GMD paper, made by the notebooks of [`paper/`](../../paper/) from ERA5-Land over Japan
(1981–2020) and the ten-city station checks.

{grid(paper_cells)}
"""
(GAL / "README.md").write_text(page)
print(f"wrote assets/gallery/: {len(nb_cells)} notebook and {len(paper_cells)} paper thumbnails, README.md")
