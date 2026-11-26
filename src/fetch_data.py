import argparse
import time
from pathlib import Path

import pandas as pd
import requests

from src.config import END_DATE, HOURLY_VARIABLES, RAW_DIR, SITES, START_DATE


API_URL = "https://archive-api.open-meteo.com/v1/archive"


def fetch_year(site_key, site, year):
    params = {
        "latitude": site["latitude"],
        "longitude": site["longitude"],
        "start_date": f"{year}-01-01",
        "end_date": f"{year}-12-31",
        "hourly": ",".join(HOURLY_VARIABLES),
        "timezone": "auto",
    }
    for attempt in range(3):
        try:
            response = requests.get(API_URL, params=params, timeout=90)
            response.raise_for_status()
            payload = response.json()
            if "hourly" not in payload:
                raise ValueError(f"No hourly data: {payload}")
            frame = pd.DataFrame(payload["hourly"])
            frame["time"] = pd.to_datetime(frame["time"])
            frame["site"] = site_key
            return frame
        except (requests.RequestException, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(
                    f"Failed to fetch {site_key} {year} after 3 attempts: {exc}"
                ) from exc
            time.sleep(2 ** attempt)


def daily_resample(frame):
    mean_columns = [
        "soil_moisture_0_to_7cm",
        "soil_moisture_7_to_28cm",
        "temperature_2m",
        "relative_humidity_2m",
    ]
    sum_columns = ["precipitation", "et0_fao_evapotranspiration"]
    frame = frame.set_index("time")
    daily = frame.resample("D").agg(
        {**{column: "mean" for column in mean_columns},
         **{column: "sum" for column in sum_columns},
         "site": "first"}
    )
    daily.index.name = "date"
    return daily.reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=START_DATE)
    parser.add_argument("--end", default=END_DATE)
    args = parser.parse_args()

    start_year = int(args.start[:4])
    end_year = int(args.end[:4])
    frames = []
    for site_key, site in SITES.items():
        site_frames = []
        for year in range(start_year, end_year + 1):
            print(f"Fetching {site_key}: {year}")
            hourly = fetch_year(site_key, site, year)
            site_frames.append(daily_resample(hourly))
            time.sleep(1)
        frame = pd.concat(site_frames, ignore_index=True)
        frame = frame[(frame["date"] >= args.start) & (frame["date"] <= args.end)]
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)
    combined = combined.sort_values(["site", "date"]).reset_index(drop=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    output = RAW_DIR / "benin_daily_2015_2025.csv"
    combined.to_csv(output, index=False)

    for site_key in SITES:
        frame = combined[combined["site"] == site_key]
        all_dates = pd.date_range(frame["date"].min(), frame["date"].max(), freq="D")
        missing = len(all_dates.difference(frame["date"].drop_duplicates()))
        nan_percent = frame.drop(columns=["date", "site"]).isna().mean().mul(100)
        print(
            f"{site_key}: rows={len(frame)}, first={frame['date'].min().date()}, "
            f"last={frame['date'].max().date()}, missing_dates={missing}"
        )
        print("NaN %: " + ", ".join(f"{key}={value:.3f}" for key, value in nan_percent.items()))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
