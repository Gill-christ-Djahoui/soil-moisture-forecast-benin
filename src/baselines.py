import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import PROCESSED_DIR, RAW_DIR, RESULTS_DIR, SITES


def report_baselines(raw, site_key):
    test = pd.read_csv(
        PROCESSED_DIR / f"{site_key}_test.csv", parse_dates=["date"]
    )
    train_dates = raw[
        (raw["site"] == site_key)
        & (raw["date"] >= "2015-01-01")
        & (raw["date"] <= "2022-12-31")
    ].copy()
    seasonal = train_dates.assign(doy=train_dates["date"].dt.dayofyear)
    seasonal = seasonal.groupby("doy")["soil_moisture_0_to_7cm"].mean()

    at_t = raw[raw["site"] == site_key].set_index("date")
    test["persistence"] = test["date"].map(
        at_t["soil_moisture_0_to_7cm"]
    )
    test["seasonal_mean"] = test["date"].dt.dayofyear.map(seasonal)
    test["seasonal_mean"] = test["seasonal_mean"].fillna(
        train_dates["soil_moisture_0_to_7cm"].mean()
    )
    return test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=RAW_DIR / "benin_daily_2015_2025.csv")
    args = parser.parse_args()

    raw = pd.read_csv(args.input, parse_dates=["date"])
    rows = []
    predictions = []
    for site_key, site in SITES.items():
        test = report_baselines(raw, site_key)
        for model_name in ("persistence", "seasonal_mean"):
            mae = mean_absolute_error(test["target"], test[model_name])
            rmse = np.sqrt(mean_squared_error(test["target"], test[model_name]))
            rows.append({
                "Site": site["name"],
                "Model": "Persistence" if model_name == "persistence" else "Seasonal mean",
                "MAE": mae,
                "RMSE": rmse,
            })
            print(f"{site_key} {model_name}: MAE={mae:.6f}, RMSE={rmse:.6f}")
        test["site"] = site_key
        predictions.append(test[["site", "date", "target", "persistence", "seasonal_mean"]])

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS_DIR / "baselines.csv", index=False)
    pd.concat(predictions).to_csv(
        RESULTS_DIR / "baseline_predictions.csv", index=False
    )


if __name__ == "__main__":
    main()
