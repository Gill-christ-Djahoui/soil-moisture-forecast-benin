# ESP32 Soil Moisture Inference

## Install

1. Install **TensorFlowLite_ESP32** or **esp-tflite-micro** in the Arduino IDE Library Manager.
2. Install the Espressif ESP32 board package.
3. Open `esp32_inference.ino` from this directory.
4. Select an ESP32 board, then set Serial baud to 115200.

## Board settings

- Board: an ESP32 Dev Module or the specific ESP32 board in use
- Flash size: at least 4 MB
- Partition scheme: Default 4MB with spiffs
- Upload speed: 921600
- CPU frequency: 240 MHz
- PSRAM: disabled unless the selected library/build is configured for it

## Flash

1. Connect the ESP32 by USB.
2. Select the serial port.
3. Compile and upload.
4. Open Serial Monitor at 115200 baud.

The sketch runs 10 consecutive Abomey-Calavi test days and prints prediction, Python
reference prediction, actual value, and inference time. GPIO 2 turns on when the
prediction is below the generated 20th-percentile training threshold.

Success check: prediction difference below 0.005 m³/m³ and inference below 100 ms.
