import argparse
import json

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import FIRMWARE_DIR, MODELS_DIR, PROCESSED_DIR, RAW_DIR


def format_float(value):
    return f"{float(value):.9g}f"


def format_bytes(data):
    lines = []
    for offset in range(0, len(data), 12):
        chunk = data[offset:offset + 12]
        lines.append("  " + ", ".join(f"0x{byte:02x}" for byte in chunk) + ",")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.parse_args()
    FIRMWARE_DIR.mkdir(parents=True, exist_ok=True)

    int8_path = MODELS_DIR / "soil_mlp_int8.tflite"
    model = int8_path.read_bytes()
    (FIRMWARE_DIR / "model_data.h").write_text(
        "#pragma once\n"
        "alignas(16) const unsigned char g_soil_mlp_int8[] = {\n"
        f"{format_bytes(model)}\n"
        "};\n"
        f"const unsigned int g_soil_mlp_int8_len = {len(model)};\n",
        encoding="utf-8",
    )

    test = pd.read_csv(PROCESSED_DIR / "abomey_calavi_test.csv")
    names = json.loads((PROCESSED_DIR / "feature_list.json").read_text())
    test = test.head(10)
    x = test[names].to_numpy(dtype=np.float32)
    actual = test["target"].to_numpy(dtype=np.float32)

    interpreter = tf.lite.Interpreter(model_path=str(int8_path))
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()[0]
    output_details = interpreter.get_output_details()[0]
    input_scale, input_zero = input_details["quantization"]
    output_scale, output_zero = output_details["quantization"]

    expected = []
    quantized_rows = []
    for row in x:
        quantized = np.clip(
            np.round(row / input_scale + input_zero),
            -128,
            127,
        ).astype(np.int8)
        quantized_rows.append(quantized)
        interpreter.set_tensor(input_details["index"], quantized.reshape(1, -1))
        interpreter.invoke()
        output = interpreter.get_tensor(output_details["index"]).astype(np.float32)
        expected.append(float((output.reshape(-1)[0] - output_zero) * output_scale))

    raw = pd.read_csv(RAW_DIR / "benin_daily_2015_2025.csv", parse_dates=["date"])
    train = raw[
        (raw["site"] == "abomey_calavi")
        & (raw["date"] >= "2015-01-01")
        & (raw["date"] <= "2022-12-31")
    ]
    threshold = float(train["soil_moisture_0_to_7cm"].quantile(0.20))

    lines = [
        "#pragma once",
        f"const int kFeatureCount = {len(names)};",
        f"const int kTestDayCount = {len(test)};",
        "const float kTestInput[10][16] = {",
    ]
    for row in x:
        lines.append("  {" + ", ".join(format_float(value) for value in row) + "},")
    lines += [
        "};",
        "const float kExpectedPrediction[10] = {",
        "  " + ", ".join(format_float(value) for value in expected) + ",",
        "};",
        "const float kActualValue[10] = {",
        "  " + ", ".join(format_float(value) for value in actual) + ",",
        "};",
        f"const float kInputScale = {format_float(input_scale)};",
        f"const int kInputZeroPoint = {input_zero};",
        f"const float kOutputScale = {format_float(output_scale)};",
        f"const int kOutputZeroPoint = {output_zero};",
        f"const float kAlertThreshold = {format_float(threshold)};",
    ]
    (FIRMWARE_DIR / "test_data.h").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Generated model_data.h ({len(model)} bytes)")
    print(f"Generated test_data.h: 10 days, threshold={threshold:.6f}")


if __name__ == "__main__":
    main()
