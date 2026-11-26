import argparse
import random

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from tensorflow.keras.callbacks import EarlyStopping

from src.config import MODELS_DIR, PROCESSED_DIR, SEED, SITES


np.random.seed(SEED)
random.seed(SEED)
tf.keras.utils.set_random_seed(SEED)


def load_split(site_key, split):
    frame = pd.read_csv(PROCESSED_DIR / f"{site_key}_{split}.csv")
    feature_names = joblib.load(PROCESSED_DIR / "feature_list.json") if False else None
    import json
    names = json.loads((PROCESSED_DIR / "feature_list.json").read_text())
    x = frame[names].to_numpy(dtype=np.float32)
    y = frame["target"].to_numpy(dtype=np.float32)
    return frame, x, y


def train_one_site(site_key):
    train_frame, x_train, y_train = load_split(site_key, "train")
    val_frame, x_val, y_val = load_split(site_key, "val")

    linear = LinearRegression()
    linear.fit(x_train, y_train)
    joblib.dump(linear, MODELS_DIR / f"{site_key}_linear.joblib")

    best_rf = None
    best_depth = None
    best_mae = float("inf")
    for depth in (3, 5, 8, None):
        rf = RandomForestRegressor(
            n_estimators=200, max_depth=depth, random_state=SEED, n_jobs=-1
        )
        rf.fit(x_train, y_train)
        mae = mean_absolute_error(y_val, rf.predict(x_val))
        if mae < best_mae:
            best_mae = mae
            best_rf = rf
            best_depth = depth
    joblib.dump(best_rf, MODELS_DIR / f"{site_key}_random_forest.joblib")

    mlp = tf.keras.Sequential([
        tf.keras.layers.Dense(16, activation="relu", input_shape=(x_train.shape[1],)),
        tf.keras.layers.Dense(8, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    mlp.compile(optimizer=tf.keras.optimizers.Adam(), loss="mse")
    early_stop = EarlyStopping(
        monitor="val_loss", patience=20, restore_best_weights=True
    )
    mlp.fit(
        x_train, y_train,
        validation_data=(x_val, y_val),
        epochs=300,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0,
        shuffle=False,
    )
    mlp.save(MODELS_DIR / f"{site_key}_mlp.keras")

    print(
        f"{site_key}: RF max_depth={best_depth}, val MAE={best_mae:.6f}, "
        f"MLP epochs={len(early_stop.history) if hasattr(early_stop, 'history') else 'early-stopped'}"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for site_key in SITES:
        train_one_site(site_key)


if __name__ == "__main__":
    main()
