import argparse
import json

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import mean_absolute_error

from src.config import MODELS_DIR, PROCESSED_DIR, RESULTS_DIR


def load_split(site_key, split):
    frame = pd.read_csv(PROCESSED_DIR / f"{site_key}_{split}.csv")
    names = json.loads((PROCESSED_DIR / "feature_list.json").read_text())
    return frame, frame[names].to_numpy(dtype=np.float32)


def representative_dataset(x_train, count=200):
    sample = x_train[:count]

    def generate():
        for row in sample:
            yield [row.reshape(1, -1)]

    return generate


def tflite_mae(model_path, x_test, y_test):
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]

    predictions = []
    for row in x_test:
        value = row.reshape(1, -1)
        if input_details["dtype"] == np.int8:
            scale, zero_point = input_details["quantization"]
            value = np.clip(
                np.round(value / scale + zero_point),
                -128,
                127,
            ).astype(np.int8)
        interpreter.set_tensor(input_details["index"], value)
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"])
        if output_details["dtype"] == np.int8:
            scale, zero_point = output_details["quantization"]
            output = (output.astype(np.float32) - zero_point) * scale
        predictions.append(float(output.reshape(-1)[0]))
    return mean_absolute_error(y_test, predictions)


def update_table(float_tflite, int8_tflite, float_mae, int8_mae):
    table_path = RESULTS_DIR / "results_table.csv"
    table = pd.read_csv(table_path)
    table.loc[table["Model"] == "MLP float32", "Size (KB)"] = (
        float_tflite.stat().st_size / 1024
    )
    table.loc[table["Model"] == "MLP int8", "Size (KB)"] = (
        int8_tflite.stat().st_size / 1024
    )
    table.loc[table["Model"] == "MLP int8", "MAE south (Abomey-Calavi)"] = int8_mae
    table = table.fillna("")
    table.to_csv(table_path, index=False)
    table.to_markdown(RESULTS_DIR / "results_table.md", index=False)

    (RESULTS_DIR / "quantization_results.txt").write_text(
        f"Float32 TFLite MAE: {float_mae:.6f}\n"
        f"Int8 TFLite MAE: {int8_mae:.6f}\n"
        f"Float32 TFLite size: {float_tflite.stat().st_size / 1024:.3f} KB\n"
        f"Int8 TFLite size: {int8_tflite.stat().st_size / 1024:.3f} KB\n",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    keras_model = tf.keras.models.load_model(
        MODELS_DIR / "abomey_calavi_mlp.keras"
    )
    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    float_model = converter.convert()
    float_path = MODELS_DIR / "soil_mlp_float32.tflite"
    float_path.write_bytes(float_model)

    train_frame, x_train = load_split("abomey_calavi", "train")
    test_frame, x_test = load_split("abomey_calavi", "test")
    y_test = test_frame["target"].to_numpy(dtype=np.float32)

    converter = tf.lite.TFLiteConverter.from_keras_model(keras_model)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.representative_dataset = representative_dataset(x_train)
    converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    converter.inference_input_type = tf.int8
    converter.inference_output_type = tf.int8
    int8_model = converter.convert()
    int8_path = MODELS_DIR / "soil_mlp_int8.tflite"
    int8_path.write_bytes(int8_model)

    float_mae = tflite_mae(float_path, x_test, y_test)
    int8_mae = tflite_mae(int8_path, x_test, y_test)
    update_table(float_path, int8_path, float_mae, int8_mae)

    print(f"Float32 TFLite MAE={float_mae:.6f}")
    print(f"Int8 TFLite MAE={int8_mae:.6f}")
    print(f"Float32 size={float_path.stat().st_size / 1024:.3f} KB")
    print(f"Int8 size={int8_path.stat().st_size / 1024:.3f} KB")


if __name__ == "__main__":
    main()
