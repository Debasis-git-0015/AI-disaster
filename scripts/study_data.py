"""Exploratory data study of the three disaster intelligence CSV files."""

from __future__ import annotations

import csv
import statistics
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> None:
    locations = load_csv(DATA_DIR / "locations.csv")
    weather = load_csv(DATA_DIR / "weather_observations.csv")
    events = load_csv(DATA_DIR / "historical_events.csv")

    print("=== DATASET OVERVIEW ===")
    print(f"Locations: {len(locations)} rows")
    print(f"Weather Observations: {len(weather)} rows")
    print(f"Historical Events: {len(events)} rows\n")

    # 1. Missing values in locations
    print("=== LOCATIONS MISSINGNESS ===")
    for col in locations[0].keys():
        missing = sum(1 for r in locations if r[col] == "")
        if missing:
            locs_missing = [r["location_id"] for r in locations if r[col] == ""]
            print(f"  {col}: {missing} missing ({locs_missing})")

    # 2. Weather coverage per location
    print("\n=== WEATHER COVERAGE BY LOCATION (Total calendar days = 1096) ===")
    weather_by_loc = defaultdict(list)
    weather_lookup = {}
    for w in weather:
        weather_by_loc[w["location_id"]].append(w)
        weather_lookup[(w["location_id"], w["date"])] = w

    for loc in locations:
        lid = loc["location_id"]
        rows = weather_by_loc[lid]
        pct_days = len(rows) / 1096.0 * 100.0
        missing_fields = {}
        for field in ("rainfall_mm", "wind_gust_kmh", "pressure_hpa", "soil_moisture_pct", "river_level_m"):
            m = sum(1 for r in rows if r[field] == "")
            if m:
                missing_fields[field] = m
        print(f"  {lid} ({loc['location_name']}, {loc['monitoring_status']}): {len(rows)}/1096 days ({pct_days:.1f}%), missing={missing_fields}")

    # 3. Events breakdown
    print("\n=== HISTORICAL EVENTS SUMMARY ===")
    by_type = Counter(e["event_type"] for e in events)
    by_sev = Counter(e["severity_level"] for e in events)
    by_loc = Counter(e["location_id"] for e in events)
    print("  By type:", dict(by_type))
    print("  By severity:", dict(by_sev))
    print("  By location:", dict(sorted(by_loc.items())))

    # 4. Compare 5-day precursor windows vs baseline
    print("\n=== 5-DAY PRECURSOR SIGNATURES VS BASELINE ===")
    for etype in sorted(by_type.keys()):
        rain_vals, wind_vals, press_vals, temp_vals, soil_vals = [], [], [], [], []
        for e in events:
            if e["event_type"] != etype:
                continue
            edate = date.fromisoformat(e["date"])
            for offset in range(-4, 1):
                d_str = (edate + timedelta(days=offset)).isoformat()
                w = weather_lookup.get((e["location_id"], d_str))
                if not w:
                    continue
                if w["rainfall_mm"] != "":
                    rain_vals.append(float(w["rainfall_mm"]))
                if w["wind_speed_kmh"] != "":
                    wind_vals.append(float(w["wind_speed_kmh"]))
                if w["pressure_hpa"] != "":
                    press_vals.append(float(w["pressure_hpa"]))
                if w["temperature_c"] != "":
                    temp_vals.append(float(w["temperature_c"]))
                if w["soil_moisture_pct"] != "":
                    soil_vals.append(float(w["soil_moisture_pct"]))
        print(
            f"  {etype:10s} | mean rain={statistics.mean(rain_vals):5.1f}mm, "
            f"mean wind={statistics.mean(wind_vals):4.1f}km/h, "
            f"min press={min(press_vals):6.1f}hPa, "
            f"mean temp={statistics.mean(temp_vals):4.1f}C, "
            f"mean soil={statistics.mean(soil_vals):4.1f}%"
        )


if __name__ == "__main__":
    main()
