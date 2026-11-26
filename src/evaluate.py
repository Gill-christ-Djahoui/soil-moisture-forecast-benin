import argparse
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error

from src.config import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, SITES


def load_features(site_key, split):
    frame = pd.read_csv(PROCESSED_DIR / f"{site_key}_{split}.csv", parse_dates=["date"])
    names = json.loads((PROCESSED_DIR / "feature_list.json").read_text())
    return frame, frame[names].to_numpy(dtype=np.float32)


def metrics(actual, predicted):
    return (
        mean_absolute_error(actual, predicted),
        np.sqrt(mean_squared_error(actual, predicted)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    per_site_rows = []
    baseline = pd.read_csv(RESULTS_DIR / "baselines.csv")
    model_predictions = {}

    for site_key, site in SITES.items():
        test, x_test = load_features(site_key, "test")
        actual = test["target"].to_numpy()
        linear = joblib.load(MODELS_DIR / f"{site_key}_linear.joblib")
        rf = joblib.load(MODELS_DIR / f"{site_key}_random_forest.joblib")
        mlp = tf.keras.models.load_model(MODELS_DIR / f"{site_key}_mlp.keras")

        predictions = {
            "Linear regression": linear.predict(x_test),
            "Random Forest": rf.predict(x_test),
            "MLP float32": mlp.predict(x_test, verbose=0).reshape(-1),
        }
        baseline_row = baseline[baseline["Site"] == site["name"]]
        persistence_mae = float(
            baseline_row.loc[baseline_row["Model"] == "Persistence", "MAE"].iloc[0]
        )

        for model_name, pred in predictions.items():
            mae, rmse = metrics(actual, pred)
            per_site_rows.append({
                "Site": site["name"],
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
            })
            print(f"{site_key} {model_name}: MAE={mae:.6f}, RMSE={rmse:.6f}")
        model_predictions[site_key] = predictions

    south_test, x_south_test = load_features("abomey_calavi", "test")
    south_actual = south_test["target"].to_numpy()
    south_linear = joblib.load(MODELS_DIR / "abomey_calavi_linear.joblib")
    south_rf = joblib.load(MODELS_DIR / "abomey_calavi_random_forest.joblib")
    south_mlp = tf.keras.models.load_model(MODELS_DIR / "abomey_calavi_mlp.keras")

    south_models = {
        "Linear regression": south_linear,
        "Random Forest": south_rf,
        "MLP float32": south_mlp,
    }
    # Tune-free choice: lowest validation MAE among learned south models.
    val, x_val = load_features("abomey_calavi", "val")
    y_val = val["target"].to_numpy()
    val_maes = {}
    for name, model in south_models.items():
        pred = model.predict(x_val)
        if hasattr(pred, "reshape"):
            pred = np.asarray(pred).reshape(-1)
        val_maes[name] = mean_absolute_error(y_val, pred)
    best_name = min(val_maes, key=val_maes.get)
    print(
        f"Best south model by validation MAE: "
        f"{best_name} ({val_maes[best_name]:.6f})"
    )

    kandi_test, x_kandi_test = load_features("kandi", "test")
    # Replace Kandi-scaled inputs with the honest Abomey-Calavi scaler.
    raw = pd.read_csv(RAW_DIR / "benin_daily_2015_2025.csv", parse_dates=["date"])
    south_scaler = joblib.load(PROCESSED_DIR / "abomey_calavi_scaler.joblib")
    names = json.loads((PROCESSED_DIR / "feature_list.json").read_text())
    # Reuse the exact Kandi test dates and build raw features for cross-site scaling.
    import src.features as features
    kandi_raw = raw[raw["site"] == "kandi"].copy()
    kandi_feature_frame, _ = features.build_features(kandi_raw)
    kandi_feature_frame = kandi_feature_frame[
        (kandi_feature_frame["date"] >= "2024-01-01")
        & (kandi_feature_frame["date"] <= "2025-12-31")
    ]
    x_cross = south_scaler.transform(kandi_feature_frame[names].to_numpy())
    y_cross = kandi_feature_frame["target"].to_numpy()
    cross_model = south_models[best_name]
    cross_pred = cross_model.predict(x_cross)
    if hasattr(cross_pred, "reshape"):
        cross_pred = np.asarray(cross_pred).reshape(-1)
    cross_maes = {}
    for name, model in south_models.items():
        pred = model.predict(x_cross)
        pred = np.asarray(pred).reshape(-1)
        cross_maes[name] = mean_absolute_error(y_cross, pred)
        print(f"South to North MAE ({name}): {cross_maes[name]:.6f}")

    results_dir = RESULTS_DIR
    results_dir.mkdir(parents=True, exist_ok=True)
    per_site = pd.DataFrame(per_site_rows)
    per_site.to_csv(results_dir / "per_site_results.csv", index=False)

    per_site_pivot = per_site.pivot(index="Model", columns="Site", values="MAE")
    persistence = baseline[baseline["Model"] == "Persistence"].set_index("Site")["MAE"]
    seasonal = baseline[baseline["Model"] == "Seasonal mean"].set_index("Site")["MAE"]

    def size_kb(path):
        return path.stat().st_size / 1024 if path.exists() else 0.0

    summary = [
        ["Persistence", persistence["Abomey-Calavi"], persistence["Kandi"], "", 0.0],
        ["Seasonal mean",
         seasonal["Abomey-Calavi"], seasonal["Kandi"], "", 0.0],
        ["Linear regression",
         per_site_pivot.loc["Linear regression", "Abomey-Calavi"],
         per_site_pivot.loc["Linear regression", "Kandi"],
         cross_maes["Linear regression"], size_kb(MODELS_DIR / "abomey_calavi_linear.joblib")],
        ["Random Forest",
         per_site_pivot.loc["Random Forest", "Abomey-Calavi"],
         per_site_pivot.loc["Random Forest", "Kandi"],
         cross_maes["Random Forest"], size_kb(MODELS_DIR / "abomey_calavi_random_forest.joblib")],
        ["MLP float32",
         per_site_pivot.loc["MLP float32", "Abomey-Calavi"],
         per_site_pivot.loc["MLP float32", "Kandi"],
         cross_maes["MLP float32"], size_kb(MODELS_DIR / "abomey_calavi_mlp.keras")],
        ["MLP int8", "", "", "", ""],
    ]
    summary_columns = [
        "Model", "MAE south (Abomey-Calavi)", "MAE north (Kandi)",
        "South→North MAE", "Size (KB)",
    ]
    table = pd.DataFrame(summary, columns=summary_columns)
    table.to_csv(results_dir / "results_table.csv", index=False)
    table.to_markdown(results_dir / "results_table.md", index=False)

    south_test_2025 = south_test[
        (south_test["date"] >= "2025-04-01")
        & (south_test["date"] <= "2025-10-31")
    ]
    south_dates = south_test_2025["date"]
    actual_2025 = south_test_2025["target"].to_numpy()
    persistence_frame = pd.read_csv(results_dir / "baseline_predictions.csv", parse_dates=["date"])
    persistence_2025 = persistence_frame[
        (persistence_frame["site"] == "abomey_calavi")
        & (persistence_frame["date"] >= "2025-04-01")
        & (persistence_frame["date"] <= "2025-10-31")
    ]["persistence"].to_numpy()

    best_model = south_models[best_name]
    test_mask = (
        (south_test["date"] >= "2025-04-01")
        & (south_test["date"] <= "2025-10-31")
    )
    best_pred = best_model.predict(x_south_test[test_mask])
    best_pred = np.asarray(best_pred).reshape(-1)
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(south_dates, actual_2025, label="Actual", linewidth=2)
    ax.plot(south_dates, best_pred, label=f"Best model ({best_name})", linewidth=1.5)
    ax.plot(south_dates, persistence_2025, label="Persistence", linewidth=1.2)
    ax.set_title("Abomey-Calavi 2025 rainy season: actual vs forecasts")
    ax.set_xlabel("Date")
    ax.set_ylabel("Topsoil moisture (m³/m³)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "forecast_vs_actual_2025.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
