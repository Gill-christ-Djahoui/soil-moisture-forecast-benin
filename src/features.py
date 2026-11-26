import argparse
import json

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import HORIZON, PROCESSED_DIR, RAW_DIR, SITES


def build_features(frame):
    frame = frame.sort_values("date").copy()
    frame["doy"] = frame["date"].dt.dayofyear
    frame["doy_sin"] = __import__("numpy").sin(2 * __import__("numpy").pi * frame["doy"] / 365.25)
    frame["doy_cos"] = __import__("numpy").cos(2 * __import__("numpy").pi * frame["doy"] / 365.25)

    feature_names = []
    for lag in range(7):
        name = f"sm0_7_lag_{lag}"
        frame[name] = frame["soil_moisture_0_to_7cm"].shift(lag)
        feature_names.append(name)

    frame["sm7_28_at_t"] = frame["soil_moisture_7_to_28cm"]
    frame["rain_sum_3"] = frame["precipitation"].rolling(3, min_periods=3).sum()
    frame["rain_sum_7"] = frame["precipitation"].rolling(7, min_periods=7).sum()
    frame["et0_at_t"] = frame["et0_fao_evapotranspiration"]
    frame["et0_sum_7"] = frame["et0_fao_evapotranspiration"].rolling(7, min_periods=7).sum()
    frame["temperature_at_t"] = frame["temperature_2m"]
    frame["humidity_at_t"] = frame["relative_humidity_2m"]
    frame["doy_sin"] = frame["doy_sin"]
    frame["doy_cos"] = frame["doy_cos"]
    feature_names += [
        "sm7_28_at_t", "rain_sum_3", "rain_sum_7", "et0_at_t",
        "et0_sum_7", "temperature_at_t", "humidity_at_t", "doy_sin", "doy_cos",
    ]
    frame["target"] = frame["soil_moisture_0_to_7cm"].shift(-HORIZON)
    frame = frame.dropna(subset=feature_names + ["target"]).copy()
    return frame, feature_names


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=RAW_DIR / "benin_daily_2015_2025.csv")
    args = parser.parse_args()

    raw = pd.read_csv(args.input, parse_dates=["date"])
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    feature_list = None

    for site_key in SITES:
        frame = raw[raw["site"] == site_key].copy()
        frame, feature_names = build_features(frame)
        feature_list = feature_names

        train = frame[(frame["date"] >= "2015-01-01") & (frame["date"] <= "2022-12-31")]
        val = frame[(frame["date"] >= "2023-01-01") & (frame["date"] <= "2023-12-31")]
        test = frame[(frame["date"] >= "2024-01-01") & (frame["date"] <= "2025-12-31")]

        scaler = StandardScaler()
        train_scaled = scaler.fit_transform(train[feature_names])
        val_scaled = scaler.transform(val[feature_names])
        test_scaled = scaler.transform(test[feature_names])
        joblib.dump(scaler, PROCESSED_DIR / f"{site_key}_scaler.joblib")

        for split_name, indices, scaled in [
            ("train", train.index, train_scaled),
            ("val", val.index, val_scaled),
            ("test", test.index, test_scaled),
        ]:
            split = frame.loc[indices, ["date", "target"]].copy()
            split[feature_names] = scaled
            split.to_csv(PROCESSED_DIR / f"{site_key}_{split_name}.csv", index=False)

        print(
            f"{site_key}: train={len(train)}, val={len(val)}, test={len(test)}, "
            f"features={len(feature_names)}"
        )

    (PROCESSED_DIR / "feature_list.json").write_text(
        json.dumps(feature_list, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
