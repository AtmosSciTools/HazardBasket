# Reproducing the GMD paper

These notebooks produce every number, table and figure of the paper "HazardBasket v1.0" and its appendices, and
nothing else. Each notebook is a sequence of blocks; a block computes one step and writes its results to `results/`
(`results/station/`, `results/grid/`, `results/tsukuba/`, `results/synthetic/`). Only the figures of the paper are
drawn; `figures/` holds them under their number in the paper (Fig01.png ... FigC09.png).

Run from this folder, in this order (`./run_all.sh` does it):

| # | Notebook | What it computes | Run time (Apple M1, 8 cores) |
|---|---|---|---|
| 1 | `1_station_checks.ipynb` | every formula by hand at the JMA station Tateno, against the package (Appendix A5); the reference for the grid code | ~2 min |
| 2 | `2_grid.ipynb` | the hazards at the 3769 land cells of Japan and every statistic of the paper at every cell (Sects. 6.2–6.5, Appendices B5, B, C) | ~1.5 h, plus ~3 h for the odds-ratio intervals unless `results/grid/cache/10_or/` is present |
| 3 | `3_tsukuba.ipynb` | the worked example, the Tsukuba cell (Sect. 6, Tables 3, C1–C3), and the sensitivity to the user choices (Appendix C7) | ~15 min |
| 4 | `4_synthetic.ipynb` | the synthetic verification (Sect. 4, Appendix A6) and the run times (Table A3) | ~23 min |
| 5 | `5_figures.ipynb` | the maps drawn from saved results, Fig. 1, and the collection of all figures in `figures/` | ~2 min |

`common.py` holds the study design (years, thresholds, surrogates, horizon), the reading and writing of `results/`,
the functions that run the package on many grid cells at once, and the map style. `fig01/` draws Fig. 1. Inputs are
read from `../data/` (not distributed; see the top-level README for the downloads).

## Where each result comes from

| Paper item | Notebook, block |
|---|---|
| Fig. 1 | 5, Fig. 1 (`fig01/fig01_framework.py`) |
| Fig. 2, Sect. 4; Fig. A1, Appendix A6; Table A3 | 4 |
| Figs. 3–5, Sect. 6.1; Fig. C8 | 3, block 09 |
| Sects. 6.2–6.3 at Tsukuba; Tables C1, C2 | 3, blocks 03, 04, 05_02 |
| Fig. 6, Fig. 10 | 2 (blocks 02, 03, 05, 14), drawn in 5 (block 15) |
| Fig. 7, Figs. C3, C5, C6 | 2 (blocks 10, 11, 12), drawn in 5 (block 12) |
| Fig. 8, Fig. C2, Table B2 | 2 (block 13), drawn in 5 (block 13) |
| Fig. 9, Sect. 6.4 at Tsukuba | 3, blocks 05_01, 05_02, 06, 07 |
| Fig. 11, Sect. 6.5 | 2, blocks 11, 16 |
| Fig. C1 | 2 (block 03), drawn in 5 (block 06) |
| Fig. C4 | 2 (block 08), drawn in 5 (block 09) |
| Fig. C7, Table C3, Appendix C7 | 3, block 08 |
| Fig. C9 | 2, block 17 |
| Appendix A5 | 1 (and the check cells of 2) |
| Appendix B5, Table B3 | 2, block 14 |
| Table B1 | 2, block 01 |
| Appendix C8 (item-CF) | 3, block 05_01 |

The block numbers (01 … 17) are the step numbers of the earlier development notebooks, kept so that the results of
both can be compared file by file (`tools/compare_with_workbench.py`).

## Rules kept by every notebook

- Discovery and every descriptive statistic use the training years 1981–2010; the test decade 2011–2020 is used only
  to evaluate forecasts.
- A block stops (`compare`) if a value differs from what an independent calculation gives.
- Every number quoted in the paper is printed by a block and written to `results/`.
