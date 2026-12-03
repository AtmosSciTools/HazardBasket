# HazardBasket examples: one notebook per workflow step

Short notebooks, one per workflow step, on data small enough to run in about a minute in total. Each notebook is
self-contained: the first cell imports the package, sets the folders and defines one small function,
`side_by_side`, that shows a value as it *should be* next to what the package *gives*.

Each notebook has two halves:

* **On real data**: one section per algorithm, run on Tsukuba (JMA station,
  2011–2020; train 2011–2017, test 2018–2020) or on the Kanto part of the ERA5-Land grid (393 cells, 2011–2020).
  Each section starts with a table of **Input / Process / Output / Files**. The code prints the input and the output
  and writes both to `output/` as CSV files, which you can open in a spreadsheet. It ends with one value recomputed
  by hand from those files and set next to the package value.
* **By hand and by the package**: every function of the step on hand-sized data. The markdown works the value out;
  each comparison in the code is one line, `table.append((quantity, should be, package gives))`. The table appears
  under the cell, and the notebook stops if a value differs.

| Notebook | Workflow step | Algorithms | Main CSV outputs |
|---|---|---|---|
| `01_hazards` | 2–3 read data, define hazards | 1 threshold, 2 trailing sums | `01_step2_daily`, `a01_threshold_*`, `a02_rolling_sum`, `01_step3_*` |
| `02_baskets` | 4 baskets | 3 fixed windows, 4 declustering | `a03_windows`, `a04_episodes` |
| `03_cooccurrence` | 5 co-occurrence | 5 lift, 6 year-shuffle null, 7 BH, 8 cosine and map | `a05_*`, `a06_*`, `a07_pair_table`, `a08_*` |
| `04_anticipation` | 6 anticipate | 9 recommender, 10 next-day model, 11 odds ratios, 12 surprise | `a09_*`, `a10_*`, `a11_odds_ratios`, `a12_surprise` |
| `05_across_locations` | 7 across locations (Kanto) | 13 regimes, cold start, regional cascades | `a13_*` |
| `06_evaluation` | 8 evaluate | 9 recall@k, 14 year-block bootstrap | `a09_recall_per_day`, `a14_bootstrap` |
| `07_data_readers` | 1–2 readers | – | `07_kanto_variables` |

All 227 comparisons agree. Figures go to `figures/`.

## Run

The examples use ten years (2011–2020) cut from the inputs of the paper: the JMA daily table of Tateno (Tsukuba)
and the ERA5-Land fields over Japan. Download these once as described in the top-level README (section *Data*), then
cut the toy data (24 MB, written to `examples/data/`), from the repository root:

```bash
python examples/make_toy_data.py
```

Then open the notebooks with the kernel *hazardbasket* (working directory `examples/`). Each notebook stops if a
package value differs from the value worked out by hand. The automatic tests of the package are in `tests/`; they need
no data.

`walkthrough_examples.py` collects the hand-sized examples as one script (`python examples/walkthrough_examples.py`).

## Where the time goes

The slowest single step on the toy data is building the gridded hazards for Kanto, a few seconds: 365 thresholds in
each of 393 cells. A year-shuffle null test at a station takes about 0.03 s with 100 surrogates and 0.3 s with 1000.
The null model becomes the bottleneck only in simulation studies that repeat it hundreds of times, such as the
synthetic verification of the paper (`paper/4_synthetic.ipynb`, about 23 min).
