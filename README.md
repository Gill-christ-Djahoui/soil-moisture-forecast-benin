# Soil Moisture Forecasting for Benin on an ESP32

Forecast topsoil moisture 3 days ahead in humid, central, and semi-arid zones of
Benin with a model small enough for ESP32 deployment.

## Why

Knowing whether greenhouse or field soil will become dry soon can support low-cost
irrigation decisions. This project tests whether a few-kilobyte model can use public
weather and reanalysis variables for short-term soil-moisture forecasting.

**Research question:** Can a model of a few kilobytes forecast soil moisture 3 days
ahead, and does a model trained in the humid south still work in the semi-arid north?

## Data

Open-Meteo archive API, 2015-01-01 through 2025-12-31:

- Abomey-Calavi (6.45, 2.35), humid south
- Parakou (9.34, 2.63), centre
- Kandi (11.13, 2.94), semi-arid north

Each site has 4,018 daily rows, continuous dates, and 0% missing values for the
downloaded variables. Variables include topsoil and deeper soil moisture,
precipitation, 2 m temperature, relative humidity, and FAO reference evapotranspiration.

## Method

The target is `sm0_7(t+3)`. Inputs contain seven lagged topsoil-moisture values,
deeper moisture, 3-day and 7-day rainfall, ET0, temperature, humidity, and day-of-year
sine/cosine. Training uses 2015–2022, validation 2023, and testing 2024–2025.
Scalers are fit on training data only.

Models: persistence, seasonal mean, linear regression, Random Forest, and a Keras
Dense(16)-Dense(8)-Dense(1) MLP. The South MLP was converted to float32 and full-int8
TFLite with a 200-row representative dataset.

## Results

| Model | MAE south (Abomey-Calavi) | MAE north (Kandi) | South→North MAE | Size (KB) |
|---|---:|---:|---:|---:|
| Persistence | 0.029408 | 0.022553 | | 0 |
| Seasonal mean | 0.064282 | 0.058665 | | 0 |
| Linear regression | 0.028999 | 0.025310 | 0.039342 | 0.676 |
| Random Forest | 0.032410 | 0.035118 | 0.026463 | 273.188 |
| MLP float32 | 0.030995 | 0.025977 | 0.047628 | 3.480 |
| MLP int8 | 0.031836 | | | 3.211 |

The int8 MLP is 3.211 KB and 2.716% worse than float32 TFLite. The linear model
was the lowest-validation-MAE South model. The 10% improvement target against
persistence was not reached: linear MAE was 0.028999 compared with persistence
0.029408, about 1.39% improvement.

![Forecast versus actual](figures/forecast_vs_actual_2025.png)

![Monthly rainfall climatology](figures/monthly_rainfall_climatology.png)

## What I learned

> TODO: Add the author's interpretation of the results and lessons from this feasibility study.

## Limitations and next steps

- ERA5/ERA5-Land reanalysis data use approximately 10–25 km grids and are not field measurements.
- Surface moisture reacts quickly to rain, and rainfall is difficult to forecast accurately.
- Only three sites are studied, so this is a feasibility study rather than a product.
- Next step: collect real sensor data from an ESP32 greenhouse and fine-tune or retrain the model.

## How to reproduce

```bash
python3.11 -m venv .venv
# On Linux/WSL:
source .venv/bin/activate
# On Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m src.run_all
```

Generated artifacts include processed CSVs, models, result tables, and figures.
The ESP32 headers are written to `firmware/esp32_inference/`.

## Hardware demo

> TODO: Add the ESP32 hardware video link here.
