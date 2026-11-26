# Progress

## Phase 1 — Data collection

- Implemented `src/config.py` and `src/fetch_data.py`.
- Fetched Open-Meteo archive data with 33 annual site requests, 3 retries and 1-second pacing.
- All sites contain 4,018 rows with continuous dates from 2015-01-01 through 2025-12-31.
- Missing dates: 0 per site.
- NaN percentage: 0.000% for every hourly/daily variable at every site.
- Problems: none.

## Phase 4 — Baselines

- Implemented train-only seasonal means and same-day persistence.
- Test-period persistence MAE/RMSE:
  Abomey-Calavi 0.029408/0.039463,
  Parakou 0.028722/0.044597,
  Kandi 0.022553/0.034382.
- Test-period seasonal-mean MAE/RMSE:
  Abomey-Calavi 0.064282/0.075297,
  Parakou 0.055560/0.074881,
  Kandi 0.058665/0.086383.
- Problems: none.

## Phase 2 — Exploration

- Executed `notebooks/01_exploration.ipynb` successfully.
- Saved four 150-DPI PNG figures:
  `soil_moisture_timeseries.png`, `monthly_rainfall_climatology.png`,
  `monthly_soil_moisture_climatology.png`, and `example_2023_rain_soil.png`.
- Rainfall climatology is consistent with the project hypothesis:
  Abomey-Calavi has main rainfall peaks in June and October, indicating two rainy seasons;
  Kandi has one main peak in August.
- Problems: none; coordinate/data pattern passed the Done when criterion.

## Phase 3 — Features and split

- Implemented `src/features.py` with 16 ordered inputs:
  seven surface-moisture lags, deep-moisture value, 3-day and 7-day rainfall sums,
  ET0 value and 7-day sum, temperature, humidity, and day-of-year sine/cosine.
- Target is `sm0_7(t+3)`; lag, rolling, and target operations preserve time order.
- Split sizes by site: train 2,916 rows, validation 365, test 728.
- StandardScaler was fit on training rows only and saved per site.
- Saved processed split CSVs and the ordered `feature_list.json`.
- Problems: none.

