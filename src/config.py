from pathlib import Path


SEED = 42
HORIZON = 3

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "figures"
NOTEBOOKS_DIR = ROOT / "notebooks"
FIRMWARE_DIR = ROOT / "firmware" / "esp32_inference"

SITES = {
    "abomey_calavi": {"name": "Abomey-Calavi", "latitude": 6.45, "longitude": 2.35},
    "parakou": {"name": "Parakou", "latitude": 9.34, "longitude": 2.63},
    "kandi": {"name": "Kandi", "latitude": 11.13, "longitude": 2.94},
}

START_DATE = "2015-01-01"
END_DATE = "2025-12-31"

HOURLY_VARIABLES = [
    "soil_moisture_0_to_7cm",
    "soil_moisture_7_to_28cm",
    "precipitation",
    "temperature_2m",
    "relative_humidity_2m",
    "et0_fao_evapotranspiration",
]
