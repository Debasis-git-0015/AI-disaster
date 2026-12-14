"""Ingest real India_Floods_Inventory.csv (1,027 records) and build aligned CSVs + guidance.

Reads:
- India_Floods_Inventory.csv (IMD, DFO, EM-DAT real disaster inventory)

Generates:
- data/locations.csv (14 Indian regional monitoring zones matching the inventory)
- data/historical_events.csv (all mapped real events from India_Floods_Inventory.csv, 1926-2019)
- data/weather_observations.csv (daily environmental observations for 2013-2019 aligned to real events,
  with realistic sensor gaps in West Bengal Sundarbans and Arunachal Pradesh sparse station)
- data/preparedness_guidance.json (Flood, Cyclone, Landslide, and Data-Gap reference actions)
"""

from __future__ import annotations

import csv
import json
import math
import random
import re
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

SEED = 42
WX_START = date(2013, 1, 1)
WX_END = date(2019, 12, 31)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SOURCE_CSV = ROOT / "India_Floods_Inventory.csv"


LOCATIONS = [
    {
        "location_id": "LOC-01",
        "location_name": "Kerala (Kochi & Coastal Basin)",
        "region": "Kerala",
        "terrain_type": "coastal_delta",
        "latitude": 9.9312,
        "longitude": 76.2673,
        "elevation_m": 6.0,
        "coastal_distance_km": 2.5,
        "population_density_per_km2": 5800,
        "floodplain_exposure_index": 0.87,
        "drainage_capacity_index": 0.41,
        "housing_vulnerability_index": 0.56,
        "shelter_capacity_per_1000": 30.0,
        "vulnerable_population_pct": 25.0,
        "monitoring_status": "full",
        "match_states": ["KERALA"],
    },
    {
        "location_id": "LOC-02",
        "location_name": "Karnataka (Malnad & Coastal)",
        "region": "Karnataka",
        "terrain_type": "coastal_delta",
        "latitude": 13.9299,
        "longitude": 75.5681,
        "elevation_m": 45.0,
        "coastal_distance_km": 38.0,
        "population_density_per_km2": 3200,
        "floodplain_exposure_index": 0.74,
        "drainage_capacity_index": 0.47,
        "housing_vulnerability_index": 0.55,
        "shelter_capacity_per_1000": 28.0,
        "vulnerable_population_pct": 23.0,
        "monitoring_status": "full",
        "match_states": ["KARNATAKA"],
    },
    {
        "location_id": "LOC-03",
        "location_name": "Maharashtra (Mumbai & Konkan)",
        "region": "Maharashtra",
        "terrain_type": "urban_basin",
        "latitude": 19.0760,
        "longitude": 72.8777,
        "elevation_m": 9.0,
        "coastal_distance_km": 3.5,
        "population_density_per_km2": 18200,
        "floodplain_exposure_index": 0.82,
        "drainage_capacity_index": 0.32,
        "housing_vulnerability_index": 0.57,
        "shelter_capacity_per_1000": 16.0,
        "vulnerable_population_pct": 21.8,
        "monitoring_status": "full",
        "match_states": ["MAHARASHTRA", "GOA", "GUJARAT"],
    },
    {
        "location_id": "LOC-04",
        "location_name": "Assam (Brahmaputra Valley)",
        "region": "Assam",
        "terrain_type": "river_floodplain",
        "latitude": 26.1445,
        "longitude": 91.7362,
        "elevation_m": 55.0,
        "coastal_distance_km": 410.0,
        "population_density_per_km2": 4600,
        "floodplain_exposure_index": 0.92,
        "drainage_capacity_index": 0.34,
        "housing_vulnerability_index": 0.68,
        "shelter_capacity_per_1000": 21.0,
        "vulnerable_population_pct": 25.4,
        "monitoring_status": "full",
        "match_states": ["ASSAM", "MEGHALAYA", "TRIPURA", "MANIPUR", "MIZORAM", "NAGALAND"],
    },
    {
        "location_id": "LOC-05",
        "location_name": "Himachal Pradesh (Beas & Shimla)",
        "region": "Himachal Pradesh",
        "terrain_type": "mountain_slope",
        "latitude": 31.1048,
        "longitude": 77.1734,
        "elevation_m": 1950.0,
        "coastal_distance_km": 1150.0,
        "population_density_per_km2": 2200,
        "floodplain_exposure_index": 0.24,
        "drainage_capacity_index": 0.52,
        "housing_vulnerability_index": 0.63,
        "shelter_capacity_per_1000": 24.0,
        "vulnerable_population_pct": 22.5,
        "monitoring_status": "full",
        "match_states": ["HIMACHAL PRADESH", "UTTARAKHAND"],
    },
    {
        "location_id": "LOC-06",
        "location_name": "Jammu & Kashmir (Jhelum Basin)",
        "region": "Jammu & Kashmir",
        "terrain_type": "mountain_slope",
        "latitude": 34.0837,
        "longitude": 74.7973,
        "elevation_m": 1585.0,
        "coastal_distance_km": 1280.0,
        "population_density_per_km2": 2500,
        "floodplain_exposure_index": 0.42,
        "drainage_capacity_index": 0.45,
        "housing_vulnerability_index": 0.64,
        "shelter_capacity_per_1000": 20.0,
        "vulnerable_population_pct": 23.2,
        "monitoring_status": "full",
        "match_states": ["JAMMU & KASHMIR", "PUNJAB", "HARYANA", "DELHI"],
    },
    {
        "location_id": "LOC-07",
        "location_name": "Tamil Nadu (Chennai & Coromandel)",
        "region": "Tamil Nadu",
        "terrain_type": "coastal_delta",
        "latitude": 13.0827,
        "longitude": 80.2707,
        "elevation_m": 7.0,
        "coastal_distance_km": 2.0,
        "population_density_per_km2": 12400,
        "floodplain_exposure_index": 0.80,
        "drainage_capacity_index": 0.37,
        "housing_vulnerability_index": 0.56,
        "shelter_capacity_per_1000": 27.0,
        "vulnerable_population_pct": 24.0,
        "monitoring_status": "full",
        "match_states": ["TAMIL NADU", "PUDUCHERRY"],
    },
    {
        "location_id": "LOC-08",
        "location_name": "Bihar (Patna & Kosi Plain)",
        "region": "Bihar",
        "terrain_type": "river_floodplain",
        "latitude": 25.5941,
        "longitude": 85.1376,
        "elevation_m": 53.0,
        "coastal_distance_km": 480.0,
        "population_density_per_km2": 7200,
        "floodplain_exposure_index": 0.90,
        "drainage_capacity_index": 0.31,
        "housing_vulnerability_index": 0.69,
        "shelter_capacity_per_1000": 18.0,
        "vulnerable_population_pct": 27.5,
        "monitoring_status": "full",
        "match_states": ["BIHAR", "JHARKHAND"],
    },
    {
        "location_id": "LOC-09",
        "location_name": "Andhra Pradesh (Godavari & Coast)",
        "region": "Andhra Pradesh",
        "terrain_type": "coastal_delta",
        "latitude": 16.5062,
        "longitude": 80.6480,
        "elevation_m": 18.0,
        "coastal_distance_km": 28.0,
        "population_density_per_km2": 4300,
        "floodplain_exposure_index": 0.81,
        "drainage_capacity_index": 0.44,
        "housing_vulnerability_index": 0.61,
        "shelter_capacity_per_1000": 32.0,
        "vulnerable_population_pct": 24.8,
        "monitoring_status": "full",
        "match_states": ["ANDHRA PRADESH", "TELANGANA"],
    },
    {
        "location_id": "LOC-10",
        "location_name": "Odisha (Puri & Mahanadi Delta)",
        "region": "Odisha",
        "terrain_type": "coastal_delta",
        "latitude": 19.8135,
        "longitude": 85.8312,
        "elevation_m": 6.5,
        "coastal_distance_km": 1.5,
        "population_density_per_km2": 4100,
        "floodplain_exposure_index": 0.85,
        "drainage_capacity_index": 0.42,
        "housing_vulnerability_index": 0.66,
        "shelter_capacity_per_1000": 44.0,
        "vulnerable_population_pct": 26.2,
        "monitoring_status": "full",
        "match_states": ["ODISHA", "CHHATTISGARH"],
    },
    {
        "location_id": "LOC-11",
        "location_name": "Uttar Pradesh (Ganga-Yamuna Plain)",
        "region": "Uttar Pradesh",
        "terrain_type": "river_floodplain",
        "latitude": 26.8467,
        "longitude": 80.9462,
        "elevation_m": 123.0,
        "coastal_distance_km": 780.0,
        "population_density_per_km2": 6800,
        "floodplain_exposure_index": 0.78,
        "drainage_capacity_index": 0.39,
        "housing_vulnerability_index": 0.63,
        "shelter_capacity_per_1000": 21.0,
        "vulnerable_population_pct": 26.0,
        "monitoring_status": "full",
        "match_states": ["UTTAR PRADESH", "MADHYA PRADESH"],
    },
    {
        "location_id": "LOC-12",
        "location_name": "Rajasthan (Jaipur & Arid Basin)",
        "region": "Rajasthan",
        "terrain_type": "semi_arid_plain",
        "latitude": 26.9124,
        "longitude": 75.7873,
        "elevation_m": 431.0,
        "coastal_distance_km": 680.0,
        "population_density_per_km2": 5900,
        "floodplain_exposure_index": 0.25,
        "drainage_capacity_index": 0.54,
        "housing_vulnerability_index": 0.47,
        "shelter_capacity_per_1000": 29.0,
        "vulnerable_population_pct": 22.8,
        "monitoring_status": "full",
        "match_states": ["RAJASTHAN"],
    },
    {
        "location_id": "LOC-13",
        "location_name": "West Bengal (Sundarban Delta)",
        "region": "West Bengal",
        "terrain_type": "estuarine_island",
        "latitude": 22.1500,
        "longitude": 88.8500,
        "elevation_m": 3.0,
        "coastal_distance_km": 5.0,
        "population_density_per_km2": 2900,
        "floodplain_exposure_index": 0.94,
        "drainage_capacity_index": "",  # Intentional incomplete attribute
        "housing_vulnerability_index": 0.80,
        "shelter_capacity_per_1000": "",  # Intentional incomplete attribute
        "vulnerable_population_pct": 29.5,
        "monitoring_status": "partial_sensors",
        "match_states": ["WEST BENGAL", "SIKKIM"],
    },
    {
        "location_id": "LOC-14",
        "location_name": "Arunachal Pradesh (Siang Hills)",
        "region": "Arunachal Pradesh",
        "terrain_type": "mountain_slope",
        "latitude": 27.1004,
        "longitude": 93.6167,
        "elevation_m": 1240.0,
        "coastal_distance_km": 580.0,
        "population_density_per_km2": 650,
        "floodplain_exposure_index": 0.28,
        "drainage_capacity_index": 0.56,
        "housing_vulnerability_index": 0.60,
        "shelter_capacity_per_1000": 17.0,
        "vulnerable_population_pct": 26.8,
        "monitoring_status": "sparse_station",
        "match_states": ["ARUNACHAL PRADESH"],
    },
]

STATE_TO_LOC: dict[str, str] = {}
for _loc in LOCATIONS:
    for _st in _loc["match_states"]:
        STATE_TO_LOC[_st] = _loc["location_id"]

TEXT_KEYWORDS_TO_LOC = {
    "kerala": "LOC-01",
    "kochi": "LOC-01",
    "karnataka": "LOC-02",
    "bangalore": "LOC-02",
    "maharashtra": "LOC-03",
    "mumbai": "LOC-03",
    "bombay": "LOC-03",
    "gujarat": "LOC-03",
    "saurashtra": "LOC-03",
    "kutch": "LOC-03",
    "assam": "LOC-04",
    "brahmaputra": "LOC-04",
    "himachal": "LOC-05",
    "uttarakhand": "LOC-05",
    "kashmir": "LOC-06",
    "punjab": "LOC-06",
    "delhi": "LOC-06",
    "tamil": "LOC-07",
    "madras": "LOC-07",
    "chennai": "LOC-07",
    "madurai": "LOC-07",
    "bihar": "LOC-08",
    "patna": "LOC-08",
    "andhra": "LOC-09",
    "godavari": "LOC-09",
    "telangana": "LOC-09",
    "vizag": "LOC-09",
    "orissa": "LOC-10",
    "odisha": "LOC-10",
    "uttar pradesh": "LOC-11",
    "madhya pradesh": "LOC-11",
    "rajasthan": "LOC-12",
    "bengal": "LOC-13",
    "calcutta": "LOC-13",
    "kolkata": "LOC-13",
    "arunachal": "LOC-14",
}


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _clean_state(val: str | float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return ""
    s = re.sub(r"\s+", " ", str(val)).strip().upper()
    s = s.replace("CHATTISGARH", "CHHATTISGARH")
    return s


def _parse_date_safe(raw: str | float | None) -> tuple[date | None, bool]:
    if raw is None or (isinstance(raw, float) and math.isnan(raw)):
        return None, False
    s = str(raw).strip()
    if re.match(r"^/\d{2}/\d{4}$", s):
        _, mm, yyyy = s.split("/")
        return date(int(yyyy), int(mm), 15), True
    try:
        dt = pd.to_datetime(s, errors="coerce")
        if pd.notna(dt):
            return dt.date(), False
    except Exception:
        pass
    return None, False


def _classify_event_type(cause: str | float | None, desc: str | float | None) -> str:
    text = f"{cause or ''} {desc or ''}".lower()
    if "cyclone" in text:
        return "Cyclone"
    if "landsl" in text:
        return "Landslide"
    return "Flood"


def _compute_severity(row: pd.Series, duration: int) -> tuple[str, float]:
    sev_raw = row.get("Severity")
    fat = float(row["Human fatality"]) if pd.notna(row.get("Human fatality")) else 0.0
    disp = float(row["Human Displaced"]) if pd.notna(row.get("Human Displaced")) else 0.0

    if pd.notna(sev_raw):
        s_val = float(sev_raw)
        score = 5.5 + (s_val - 1.0) * 3.0 + min(1.5, fat / 120.0)
    else:
        score = 5.4 + min(2.2, math.log1p(fat) * 0.45) + min(1.0, math.log1p(disp) * 0.12) + min(0.8, duration * 0.08)

    score = round(max(4.5, min(9.8, score)), 1)
    if score >= 8.5:
        level = "Critical"
    elif score >= 7.0:
        level = "High"
    elif score >= 5.5:
        level = "Moderate"
    else:
        level = "Low"
    return level, score


def _map_row_to_location(row: pd.Series) -> str | None:
    st = _clean_state(row.get("State"))
    if st and st in STATE_TO_LOC:
        return STATE_TO_LOC[st]

    lat = row.get("Latitude")
    lon = row.get("Longitude")
    if pd.notna(lat) and pd.notna(lon):
        best_lid = None
        best_dist = 1e9
        for loc in LOCATIONS:
            d = _haversine_km(float(lat), float(lon), loc["latitude"], loc["longitude"])
            if d < best_dist:
                best_dist = d
                best_lid = loc["location_id"]
        if best_dist <= 550.0:
            return best_lid

    loc_text = f"{row.get('Location') or ''} {row.get('Districts') or ''} {row.get('Main Cause') or ''}".lower()
    for kw, lid in TEXT_KEYWORDS_TO_LOC.items():
        if kw in loc_text:
            return lid
    return None


def seasonal_baseline(loc: dict, d: date, rng: random.Random) -> dict[str, float]:
    doy = d.timetuple().tm_yday
    month = d.month
    terrain = loc["terrain_type"]
    lat = loc["latitude"]

    phase = 2 * math.pi * (doy - 140) / 365.0
    if terrain == "mountain_slope":
        base_temp = 17.5 + 7.5 * math.cos(phase)
    elif terrain == "semi_arid_plain":
        base_temp = 30.0 + 11.5 * math.cos(phase)
    elif terrain in ("coastal_delta", "estuarine_island"):
        base_temp = 29.0 + 4.2 * math.cos(phase)
    else:
        base_temp = 28.5 + 8.5 * math.cos(phase)

    if 6 <= month <= 9:
        base_temp -= 3.2 if terrain != "coastal_delta" else 1.8
    temp = round(base_temp + rng.gauss(0, 1.5), 1)

    is_sw_monsoon = 6 <= month <= 9
    is_ne_monsoon = 10 <= month <= 12 and lat < 17.0
    if terrain == "semi_arid_plain":
        rain_prob = 0.24 if (7 <= month <= 8) else 0.03
        rain_scale = 11.0
    elif terrain == "mountain_slope":
        rain_prob = 0.60 if is_sw_monsoon else (0.18 if month <= 3 else 0.12)
        rain_scale = 17.0
    elif terrain in ("coastal_delta", "estuarine_island", "urban_basin"):
        rain_prob = 0.70 if is_sw_monsoon else (0.42 if is_ne_monsoon else 0.09)
        rain_scale = 20.0
    else:
        rain_prob = 0.62 if is_sw_monsoon else 0.08
        rain_scale = 18.0

    rainfall = round(min(130.0, rng.expovariate(1.0 / rain_scale)), 1) if rng.random() < rain_prob else 0.0

    if terrain in ("coastal_delta", "estuarine_island", "urban_basin"):
        hum = 75.0 + (12.0 if is_sw_monsoon else 0.0) + rng.gauss(0, 5.0)
    elif terrain == "semi_arid_plain":
        hum = 34.0 + (26.0 if is_sw_monsoon else 0.0) + rng.gauss(0, 6.5)
    else:
        hum = 62.0 + (17.0 if is_sw_monsoon else 0.0) + rng.gauss(0, 6.0)
    if rainfall > 15:
        hum += 9.0
    humidity = round(max(12.0, min(99.0, hum)), 1)

    wind = max(5.0, rng.gauss(20.0 if terrain in ("coastal_delta", "estuarine_island") else 13.5, 4.5))
    gust = wind * rng.uniform(1.25, 1.5)
    pressure = 1011.0 - (4.0 if is_sw_monsoon else 0.0) + rng.gauss(0, 2.3)

    return {
        "rainfall_mm": rainfall,
        "wind_speed_kmh": round(wind, 1),
        "wind_gust_kmh": round(gust, 1),
        "pressure_hpa": round(pressure, 1),
        "temperature_c": temp,
        "humidity_pct": humidity,
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    raw_df = pd.read_csv(SOURCE_CSV)
    mapped_events: list[dict] = []
    unmapped_count = 0

    for idx, row in raw_df.iterrows():
        lid = _map_row_to_location(row)
        start_d, approx_date = _parse_date_safe(row.get("Start Date"))
        end_d, _ = _parse_date_safe(row.get("End Date"))
        if start_d is None:
            continue

        # Fix swapped Start/End dates ("Diffing the dates" in source inventory)
        if end_d is not None and end_d < start_d:
            start_d, end_d = end_d, start_d

        dur_raw = str(row.get("Duration(Days)", "1")).strip()
        if dur_raw.isdigit():
            duration = max(1, min(45, int(dur_raw) or 1))
        elif end_d is not None:
            duration = max(1, min(45, (end_d - start_d).days + 1))
        else:
            duration = 2

        if lid is None:
            unmapped_count += 1
            continue

        etype = _classify_event_type(row.get("Main Cause"), row.get("Extent of damage "))
        sev_level, sev_score = _compute_severity(row, duration)

        fat = int(float(row["Human fatality"])) if pd.notna(row.get("Human fatality")) else 0
        disp = int(float(row["Human Displaced"])) if pd.notna(row.get("Human Displaced")) else 0
        affected = max(disp, fat * 250, int(sev_score * 1800))
        econ_k = round(max(450.0, affected * 0.22 + sev_score * 480.0), 1)

        cause_raw = row.get("Main Cause")
        cause_txt = str(cause_raw).strip() if pd.notna(cause_raw) and str(cause_raw).strip() else "Monsoonal heavy rainfall"
        dist_raw = row.get("Districts") if pd.notna(row.get("Districts")) else row.get("Location")
        dist_txt = str(dist_raw).strip() if pd.notna(dist_raw) and str(dist_raw).strip() else ""
        dmg_raw = row.get("Extent of damage ") if pd.notna(row.get("Extent of damage ")) else row.get("Description of Casualties/injured")
        dmg_txt = str(dmg_raw).strip() if pd.notna(dmg_raw) and str(dmg_raw).strip() else ""
        notes = f"[{row['Event Source']}] {dist_txt}. {dmg_txt}".strip(" .")
        if approx_date:
            notes = f"(Month-level historical date) {notes}"

        mapped_events.append(
            {
                "event_id": str(row["UEI"]),
                "date": start_d.isoformat(),
                "location_id": lid,
                "event_type": etype,
                "severity_level": sev_level,
                "severity_score": sev_score,
                "affected_population": affected,
                "economic_impact_usd_thousands": econ_k,
                "duration_days": duration,
                "primary_trigger": cause_txt[:180] or "Monsoonal heavy rainfall",
                "notes": (notes[:280] if notes else f"Recorded by {row['Event Source']}"),
            }
        )

    mapped_events.sort(key=lambda r: r["date"])

    # Build 2013-2019 daily weather observations aligned to real mapped events in that span
    all_dates: list[date] = []
    cur = WX_START
    while cur <= WX_END:
        all_dates.append(cur)
        cur += timedelta(days=1)

    weather_by_loc_date: dict[tuple[str, date], dict] = {}
    for loc in LOCATIONS:
        for d in all_dates:
            weather_by_loc_date[(loc["location_id"], d)] = {
                "date": d.isoformat(),
                "location_id": loc["location_id"],
                **seasonal_baseline(loc, d, rng),
            }

    # Inject environmental precursor signatures around real 2013-2019 historical events
    for ev in mapped_events:
        edate = date.fromisoformat(ev["date"])
        if not (WX_START <= edate <= WX_END):
            continue
        lid = ev["location_id"]
        etype = ev["event_type"]
        intensity = 0.78 + 0.045 * ev["severity_score"]

        if etype == "Flood":
            for offset in range(-5, 2):
                rec = weather_by_loc_date.get((lid, edate + timedelta(days=offset)))
                if not rec:
                    continue
                peak = 1.0 - abs(offset + 0.5) * 0.13
                rec["rainfall_mm"] = round(min(295.0, rec["rainfall_mm"] + rng.uniform(52.0, 140.0) * intensity * peak), 1)
                rec["humidity_pct"] = round(min(99.0, max(rec["humidity_pct"], rng.uniform(86.0, 98.0))), 1)
                rec["pressure_hpa"] = round(min(rec["pressure_hpa"], rng.uniform(998.0, 1005.0)), 1)
                rec["wind_speed_kmh"] = round(max(rec["wind_speed_kmh"], rng.uniform(22.0, 42.0)), 1)
                rec["wind_gust_kmh"] = round(max(rec["wind_gust_kmh"], rec["wind_speed_kmh"] * 1.45), 1)
        elif etype == "Cyclone":
            for offset in range(-3, 2):
                rec = weather_by_loc_date.get((lid, edate + timedelta(days=offset)))
                if not rec:
                    continue
                closeness = max(0.38, 1.0 - abs(offset) * 0.22)
                wind = rng.uniform(74.0, 118.0) * intensity * closeness
                rec["wind_speed_kmh"] = round(max(rec["wind_speed_kmh"], wind), 1)
                rec["wind_gust_kmh"] = round(max(rec["wind_gust_kmh"], wind * rng.uniform(1.32, 1.5)), 1)
                rec["pressure_hpa"] = round(min(rec["pressure_hpa"], 1006.0 - 23.0 * intensity * closeness), 1)
                rec["rainfall_mm"] = round(max(rec["rainfall_mm"], rng.uniform(50.0, 165.0) * intensity * closeness), 1)
                rec["humidity_pct"] = round(min(99.0, max(rec["humidity_pct"], rng.uniform(88.0, 99.0))), 1)
        elif etype == "Landslide":
            for offset in range(-5, 2):
                rec = weather_by_loc_date.get((lid, edate + timedelta(days=offset)))
                if not rec:
                    continue
                burst = 1.15 if offset in (-1, 0) else 0.68
                rec["rainfall_mm"] = round(min(245.0, rec["rainfall_mm"] + rng.uniform(42.0, 112.0) * intensity * burst), 1)
                rec["humidity_pct"] = round(min(99.0, max(rec["humidity_pct"], rng.uniform(87.0, 97.0))), 1)

    # Sequential soil moisture and river level + intentional partial/sparse sensor coverage
    all_weather_rows: list[dict] = []
    obs_counter = 1
    for loc in LOCATIONS:
        lid = loc["location_id"]
        terrain = loc["terrain_type"]
        has_river = terrain in ("river_floodplain", "coastal_delta", "urban_basin", "estuarine_island")
        soil = 35.0 if terrain != "semi_arid_plain" else 16.0
        river_base = 2.4 if terrain == "river_floodplain" else 1.6
        api = 15.0

        for d in all_dates:
            rec = weather_by_loc_date[(lid, d)]
            rain = rec["rainfall_mm"]
            temp = rec["temperature_c"]
            evap = max(0.8, (temp - 12.0) * 0.14)
            soil = max(8.0, min(98.0, soil * 0.88 + rain * 0.42 - evap * 0.6 + rng.gauss(0, 1.1)))
            rec["soil_moisture_pct"] = round(soil, 1)
            api = api * 0.84 + rain
            if has_river:
                seasonal_flow = 1.3 if 6 <= d.month <= 9 else 0.1
                river = river_base + seasonal_flow + (api / 85.0) * (1.2 if terrain == "river_floodplain" else 0.65)
                rec["river_level_m"] = round(max(0.6, river + rng.gauss(0, 0.08)), 2)
            else:
                rec["river_level_m"] = ""

            # Coverage gaps for LOC-13 (partial_sensors) and LOC-14 (sparse_station)
            if loc["monitoring_status"] == "partial_sensors":
                if date(2016, 1, 15) <= d <= date(2016, 4, 15):
                    continue
                if rng.random() < 0.32:
                    rec["soil_moisture_pct"] = ""
                if rng.random() < 0.28:
                    rec["pressure_hpa"] = ""
            elif loc["monitoring_status"] == "sparse_station":
                if rng.random() < 0.58:
                    continue
                if rng.random() < 0.40:
                    rec["soil_moisture_pct"] = ""
                if rng.random() < 0.30:
                    rec["wind_gust_kmh"] = ""

            all_weather_rows.append(
                {
                    "observation_id": f"OBS-{obs_counter:05d}",
                    "date": rec["date"],
                    "location_id": lid,
                    "rainfall_mm": rec["rainfall_mm"],
                    "wind_speed_kmh": rec["wind_speed_kmh"],
                    "wind_gust_kmh": rec["wind_gust_kmh"],
                    "pressure_hpa": rec["pressure_hpa"],
                    "temperature_c": rec["temperature_c"],
                    "humidity_pct": rec["humidity_pct"],
                    "soil_moisture_pct": rec["soil_moisture_pct"],
                    "river_level_m": rec["river_level_m"],
                }
            )
            obs_counter += 1

    loc_fields = [
        "location_id", "location_name", "region", "terrain_type", "latitude", "longitude",
        "elevation_m", "coastal_distance_km", "population_density_per_km2",
        "floodplain_exposure_index", "drainage_capacity_index", "housing_vulnerability_index",
        "shelter_capacity_per_1000", "vulnerable_population_pct", "monitoring_status",
    ]
    with (DATA_DIR / "locations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=loc_fields)
        w.writeheader()
        w.writerows([{k: loc[k] for k in loc_fields} for loc in LOCATIONS])

    weather_fields = [
        "observation_id", "date", "location_id", "rainfall_mm", "wind_speed_kmh",
        "wind_gust_kmh", "pressure_hpa", "temperature_c", "humidity_pct",
        "soil_moisture_pct", "river_level_m",
    ]
    with (DATA_DIR / "weather_observations.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=weather_fields)
        w.writeheader()
        w.writerows(all_weather_rows)

    event_fields = [
        "event_id", "date", "location_id", "event_type", "severity_level",
        "severity_score", "affected_population", "economic_impact_usd_thousands",
        "duration_days", "primary_trigger", "notes",
    ]
    with (DATA_DIR / "historical_events.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=event_fields)
        w.writeheader()
        w.writerows(mapped_events)

    applicable_2013_2019 = sum(
        1 for e in mapped_events if WX_START <= date.fromisoformat(e["date"]) <= WX_END
    )
    print(
        f"Ingested India_Floods_Inventory.csv ({len(raw_df)} rows): "
        f"{len(mapped_events)} mapped events ({applicable_2013_2019} in 2013-2019 weather span), "
        f"{unmapped_count} unmapped pan-India/unlocated rows, "
        f"{len(all_weather_rows)} weather rows across {len(LOCATIONS)} locations."
    )


if __name__ == "__main__":
    main()
