#!/bin/sh
# Reproduce every number and figure of the paper (paper/README.md). Run from paper/. About 2 h on 8 cores, plus
# about 3 h for the odds-ratio intervals of block 08 of 2_grid unless results/grid/cache/08_or/ is present.
set -e
run() { echo "$(date +%H:%M:%S) START $1"; jupyter nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.kernel_name=hazardbasket --ExecutePreprocessor.timeout=-1 "$1" >/dev/null 2>&1 \
        && echo "$(date +%H:%M:%S) OK    $1" || { echo "$(date +%H:%M:%S) FAIL  $1"; exit 1; }; }
run 1_station_checks.ipynb
run 2_grid.ipynb
run 3_tsukuba.ipynb
run 4_synthetic.ipynb
run 5_figures.ipynb
run 6_paper_numbers.ipynb
