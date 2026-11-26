# Progress

## Phase 1 — Data collection

- Implemented `src/config.py` and `src/fetch_data.py`.
- Fetched Open-Meteo archive data with 33 annual site requests, 3 retries and 1-second pacing.
- All sites contain 4,018 rows with continuous dates from 2015-01-01 through 2025-12-31.
- Missing dates: 0 per site.
- NaN percentage: 0.000% for every hourly/daily variable at every site.
- Problems: none.

## Phase 8 — README and reproducibility

- Added the English showcase `README.md` with data, method, measured results,
  limitations, reproduction instructions, and placeholders for the author's
  "What I learned" text and hardware video.
- Added `src/run_all.py` to run fetch, features, baselines, training, evaluation,
  quantization, and ESP32 export in sequence.
- Problems: hardware timing and live video remain manual user tasks.
- Verification: `python -m src.run_all` completed successfully end-to-end.

## Phase 7 — ESP32 firmware export

- Added `src/export_for_esp32.py`.
- Generated `firmware/esp32_inference/model_data.h` containing the 3,288-byte int8 model.
- Generated `firmware/esp32_inference/test_data.h` with 10 consecutive already-scaled
  Abomey-Calavi test inputs, Python int8-reference predictions, actual values,
  input/output quantization parameters, and a 20th-percentile training threshold.
- Alert threshold: 0.182133 m³/m³.
- Added the Arduino inference sketch and flashing instructions.
- Problems: hardware matching and inference timing require manual ESP32 testing.

## Phase 6 — LiteRT/TFLite compression

- Converted the Abomey-Calavi MLP to float32 and full-int8 TFLite.
- Float32 TFLite test MAE: 0.030995.
- Int8 TFLite test MAE: 0.031836.
- Int8 degradation versus float32: 2.716%.
- Model sizes: float32 3.480 KB, int8 3.211 KB.
- Done when criteria passed: int8 is below 10 KB and only 2.716% worse than float32.
- Problems: none.

## Phase 5 — Models and evaluation

- Trained Linear Regression, Random Forest (validation-tuned max_depth), and Keras MLP
  for Abomey-Calavi, Parakou, and Kandi.
- Test MAE:
  Abomey-Calavi linear 0.028999, random forest 0.032410, MLP 0.030995;
  Parakou linear 0.029252, random forest 0.030714, MLP 0.034239;
  Kandi linear 0.025310, random forest 0.035118, MLP 0.025977.
- Cross-site South→North MAE with the Abomey-Calavi scaler:
  linear 0.039342, random forest 0.026463, MLP 0.047628.
- The linear model was selected for South→North reporting by lowest Abomey-Calavi validation MAE.
- The 10% improvement target was not reached in Abomey-Calavi: the best learned
  test MAE was 0.028999 versus persistence MAE 0.029408, an improvement of about 1.39%.
- The small improvement is consistent with slowly changing soil moisture and persistence's strong 3-day baseline.
- Saved `results/results_table.csv`, `results/results_table.md`,
  `results/per_site_results.csv`, and `figures/forecast_vs_actual_2025.png`.
- Problems: TensorFlow native DLL loading was blocked on native Windows; model
  training and evaluation were completed in a Python 3.11 WSL `.venv`.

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

