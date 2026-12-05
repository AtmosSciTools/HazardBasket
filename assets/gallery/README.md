# Gallery

Every figure that HazardBasket makes, as in the matplotlib gallery. Click a picture to open the notebook or the full
figure. Thumbnails are made by `assets/make_gallery.py`.

## One station from start to end

The steps of [`tests/end_to_end_tsukuba.ipynb`](../../tests/end_to_end_tsukuba.ipynb): one weather station
(Tsukuba, Japan, 1991–2020), sample data included, about 10 s.

|   |   |   |
|---|---|---|
| <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_1_data.png" width="100%"></a><br><b>Step 1</b> · Daily data and a calendar-day threshold | <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_2_hazards.png" width="100%"></a><br><b>Step 2</b> · Hazards: monthly frequency and persistence | <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_3_baskets.png" width="100%"></a><br><b>Step 3</b> · Baskets: pairs together, hazards per basket |
| <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_4_lift.png" width="100%"></a><br><b>Step 4</b> · Lift on the same day and within 3 days | <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_5_year_shuffle_test.png" width="100%"></a><br><b>Step 5</b> · Observed lift against shuffled years | <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_5b_hazard_networks.png" width="100%"></a><br><b>Step 5b</b> · Compound and cascade networks |
| <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_6_surprise.png" width="100%"></a><br><b>Step 6</b> · Unusual combinations (surprise) | <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_7_next_day_model.png" width="100%"></a><br><b>Step 7</b> · Next-day model: AUC and odds ratios | <a href="../../tests/end_to_end_tsukuba.ipynb"><img src="nb_8_evaluation.png" width="100%"></a><br><b>Step 8</b> · Ranking the next hazards: recall@k |

## The paper

The figures of the GMD paper, made by the notebooks of [`paper/`](../../paper/) from ERA5-Land over Japan
(1981–2020) and the ten-city station checks.

|   |   |   |
|---|---|---|
| <a href="../../paper/figures/Fig01.png"><img src="paper_Fig01.png" width="100%"></a><br><b>Fig. 1</b> · The framework: hazards as items, days as baskets | <a href="../../paper/figures/Fig02.png"><img src="paper_Fig02.png" width="100%"></a><br><b>Fig. 2</b> · Synthetic climates: the year-shuffle reference finds planted links | <a href="../../paper/figures/Fig03.png"><img src="paper_Fig03.png" width="100%"></a><br><b>Fig. 3</b> · Hazards and baskets at Tsukuba |
| <a href="../../paper/figures/Fig04.png"><img src="paper_Fig04.png" width="100%"></a><br><b>Fig. 4</b> · Lift against the year-shuffled reference | <a href="../../paper/figures/Fig05.png"><img src="paper_Fig05.png" width="100%"></a><br><b>Fig. 5</b> · Compound and cascade networks at Tsukuba | <a href="../../paper/figures/Fig06.png"><img src="paper_Fig06.png" width="100%"></a><br><b>Fig. 6</b> · Same-day associations across Japan |
| <a href="../../paper/figures/Fig07.png"><img src="paper_Fig07.png" width="100%"></a><br><b>Fig. 7</b> · Next-day odds ratios across Japan | <a href="../../paper/figures/Fig08.png"><img src="paper_Fig08.png" width="100%"></a><br><b>Fig. 8</b> · Next-day networks at ten cities | <a href="../../paper/figures/Fig09.png"><img src="paper_Fig09.png" width="100%"></a><br><b>Fig. 9</b> · Anticipation at Tsukuba |
| <a href="../../paper/figures/Fig10.png"><img src="paper_Fig10.png" width="100%"></a><br><b>Fig. 10</b> · Gain in anticipation across Japan | <a href="../../paper/figures/Fig11.png"><img src="paper_Fig11.png" width="100%"></a><br><b>Fig. 11</b> · Unusual 5-day combinations across Japan | <a href="../../paper/figures/FigC01.png"><img src="paper_FigC01.png" width="100%"></a><br><b>Fig. C1</b> · Field significance of same-day associations |
| <a href="../../paper/figures/FigC02.png"><img src="paper_FigC02.png" width="100%"></a><br><b>Fig. C2</b> · Same-day networks at ten cities | <a href="../../paper/figures/FigC05.png"><img src="paper_FigC05.png" width="100%"></a><br><b>Fig. C3</b> · Surprise across Japan | <a href="../../paper/figures/FigC06.png"><img src="paper_FigC06.png" width="100%"></a><br><b>Fig. C4</b> · Triple combinations across Japan |
| <a href="../../paper/figures/FigC07.png"><img src="paper_FigC07.png" width="100%"></a><br><b>Fig. C5</b> · Sensitivity to user choices | <a href="../../paper/figures/FigC08.png"><img src="paper_FigC08.png" width="100%"></a><br><b>Fig. C6</b> · Effect of the basket width | <a href="../../paper/figures/FigC09.png"><img src="paper_FigC09.png" width="100%"></a><br><b>Fig. C7</b> · Days or 5-day baskets across Japan |
