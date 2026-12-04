# Sample data for the tests

`tsukuba_daily_1991-2020.csv`: daily observations of the JMA station Tsukuba (Tateno, station 47646), 1 January 1991
to 31 December 2020, 29 February removed. A plain CSV that `pd.read_csv(f, index_col="date", parse_dates=True)` reads
directly. Columns: `pr` daily precipitation (mm), `pr1h` maximum hourly precipitation (mm), `tmean`, `tmax`, `tmin`
temperature (°C), `rh`, `rhmin` mean and minimum relative humidity (%), `ws`, `wsmax` wind speed (m s⁻¹), `gust`
maximum gust (m s⁻¹), `sun` sunshine duration (h). JMA writes '--' when a phenomenon is absent (no rain, no sunshine);
these days are 0 here.

Source: Japan Meteorological Agency (https://www.data.jma.go.jp/stats/etrn/), used under the JMA website terms of use.
