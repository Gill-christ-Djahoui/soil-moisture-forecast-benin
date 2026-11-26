#include <Arduino.h>
#include "TensorFlowLite.h"
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "model_data.h"
#include "test_data.h"

#define LED_PIN 2

namespace {
  tflite::MicroErrorReporter micro_error_reporter;
  tflite::ErrorReporter* error_reporter = &micro_error_reporter;
  tflite::AllOpsResolver resolver;
  const tflite::Model* model = nullptr;
  tflite::MicroInterpreter* interpreter = nullptr;
  TfLiteTensor* input = nullptr;
  TfLiteTensor* output = nullptr;
  constexpr int kTensorArenaSize = 16 * 1024;
  alignas(16) uint8_t tensor_arena[kTensorArenaSize];
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  model = tflite::GetModel(g_soil_mlp_int8);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    error_reporter->Report("Model schema mismatch");
    return;
  }

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize, error_reporter);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    error_reporter->Report("AllocateTensors failed");
    return;
  }
  input = interpreter->input(0);
  output = interpreter->output(0);

  for (int day = 0; day < kTestDayCount; day++) {
    for (int feature = 0; feature < kFeatureCount; feature++) {
      float scaled = kTestInput[day][feature];
      int32_t quantized = round(scaled / kInputScale + kInputZeroPoint);
      quantized = max(-128, min(127, quantized));
      input->data.int8[feature] = static_cast<int8_t>(quantized);
    }

    unsigned long start = micros();
    if (interpreter->Invoke() != kTfLiteOk) {
      error_reporter->Report("Invoke failed");
      continue;
    }
    unsigned long inference_us = micros() - start;

    float prediction = (output->data.int8[0] - kOutputZeroPoint) * kOutputScale;
    float expected = kExpectedPrediction[day];
    float actual = kActualValue[day];

    Serial.printf(
        "Day %d: prediction=%.6f, python=%.6f, actual=%.6f, time_us=%lu, error=%.6f\n",
        day + 1, prediction, expected, actual, inference_us,
        fabs(prediction - expected));

    digitalWrite(LED_PIN, prediction < kAlertThreshold ? HIGH : LOW);
  }

  Serial.printf("Arena used: %zu bytes\n", interpreter->arena_used_bytes());
  Serial.printf("Alert threshold: %.6f\n", kAlertThreshold);
}

void loop() {
  delay(1000);
}
