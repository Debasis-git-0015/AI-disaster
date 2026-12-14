"""NumPy/pandas feature engineering, scenario simulation, and coverage diagnostics."""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import numpy as np

from backend.data_loader import DisasterDataset, LocationRecord, WeatherObservation

FEATURE_NAMES = (
    "rain_3d_sum",
    "rain_7d_sum",
    "rain_14d_sum",
    "rain_1d_max",
    "wind_max_kmh",
    "gust_max_kmh",
    "pressure_min_hpa",
    "pressure_drop_3d",
    "temp_mean_5d",
    "temp_max_5d",
    "humidity_mean_5d",
    "soil_moisture_latest",
    "river_anomaly_m",
    "elevation_log",
    "coastal_proximity",
    "floodplain_exposure",
    "drainage_deficit",
    "housing_vulnerability",
    "monsoon_season_sin",
    "monsoon_season_cos",
)

FEATURE_LABELS = {
    "rain_3d_sum": "3-Day Cumulative Rainfall (mm)",
    "rain_7d_sum": "7-Day Cumulative Rainfall (mm)",
    "rain_14d_sum": "14-Day Antecedent Rainfall (mm)",
    "rain_1d_max": "Peak Single-Day Rainfall (mm)",
    "wind_max_kmh": "Peak Sustained Wind Speed (km/h)",
    "gust_max_kmh": "Peak Wind Gust (km/h)",
    "pressure_min_hpa": "Minimum Barometric Pressure (hPa)",
    "pressure_drop_3d": "3-Day Pressure Drop (hPa)",
    "temp_mean_5d": "5-Day Mean Temperature (°C)",
    "temp_max_5d": "5-Day Peak Temperature (°C)",
    "humidity_mean_5d": "5-Day Mean Relative Humidity (%)",
    "soil_moisture_latest": "Soil Saturation / Moisture (%)",
    "river_anomaly_m": "River Level Above Location Baseline (m)",
    "elevation_log": "Terrain Elevation Profile (log m)",
    "coastal_proximity": "Coastal Proximity Index",
    "floodplain_exposure": "Floodplain Exposure Index",
    "drainage_deficit": "Drainage Infrastructure Deficit",
    "housing_vulnerability": "Structural Housing Vulnerability",
    "monsoon_season_sin": "Seasonal Cycle (Sine)",
    "monsoon_season_cos": "Seasonal Cycle (Cosine)",
}

SCENARIOS: dict[str, dict[str, Any]] = {
    "historical_observed": {
        "id": "historical_observed",
        "name": "Observed Historical Window",
        "description": "Uses recorded environmental measurements up to the selected date without perturbation.",
        "rain_multiplier": 1.0,
        "wind_delta_kmh": 0.0,
        "temp_delta_c": 0.0,
        "pressure_delta_hpa": 0.0,
        "soil_delta_pct": 0.0,
    },
    "heavy_monsoon_surge": {
        "id": "heavy_monsoon_surge",
        "name": "Scenario: Extreme Monsoon (+45% Rain, +15% Soil Saturation)",
        "description": "Stress-tests drainage and floodplain resilience under intensified multi-day rainfall.",
        "rain_multiplier": 1.45,
        "wind_delta_kmh": 10.0,
        "temp_delta_c": -1.0,
        "pressure_delta_hpa": -4.0,
        "soil_delta_pct": 15.0,
    },
    "cyclone_approach": {
        "id": "cyclone_approach",
        "name": "Scenario: Cyclonic Gale Approach (+50 km/h Wind, -18 hPa)",
        "description": "Simulates sharp barometric pressure drop, gale winds, and squall rainfall.",
        "rain_multiplier": 1.65,
        "wind_delta_kmh": 50.0,
        "temp_delta_c": -1.5,
        "pressure_delta_hpa": -18.0,
        "soil_delta_pct": 12.0,
    },
    "cloudburst_flash_flood": {
        "id": "cloudburst_flash_flood",
        "name": "Scenario: Cloudburst / Flash Flood (+85% Rain)",
        "description": "Evaluates sudden high-intensity rainfall burst on river basins and steep slopes.",
        "rain_multiplier": 1.85,
        "wind_delta_kmh": 12.0,
        "temp_delta_c": -1.0,
        "pressure_delta_hpa": -5.0,
        "soil_delta_pct": 10.0,
    },
    "compound_saturation": {
        "id": "compound_saturation",
        "name": "Scenario: Saturated Soil + Cloudburst (+70% Rain, +20% Soil)",
        "description": "Simulates compound flood/landslide trigger on already saturated ground.",
        "rain_multiplier": 1.70,
        "wind_delta_kmh": 14.0,
        "temp_delta_c": -1.5,
        "pressure_delta_hpa": -6.0,
        "soil_delta_pct": 20.0,
    },
}


@dataclass
class ExtractedFeatures:
    values: dict[str, float]
    raw_summary: dict[str, Any]
    window_coverage: dict[str, Any]
    imputed_fields: list[str]
    series_14d: list[dict[str, Any]]

    def to_vector(self) -> np.ndarray:
        return np.array([self.values[name] for name in FEATURE_NAMES], dtype=np.float64)


def _river_baseline(dataset: DisasterDataset, loc: LocationRecord) -> float | None:
    vals = [
        o.river_level_m
        for o in dataset.weather_by_loc.get(loc.location_id, [])
        if o.river_level_m is not None
    ]
    if not vals:
        return None
    return float(np.median(vals))


def extract_window_features(
    dataset: DisasterDataset,
    location_id: str,
    target_date: date,
    scenario_id: str = "historical_observed",
    overrides: dict[str, float] | None = None,
    river_baselines: dict[str, float | None] | None = None,
) -> ExtractedFeatures:
    """Build NumPy feature vector and coverage diagnostics for (location_id, target_date)."""
    loc = dataset.locations[location_id]
    scen = SCENARIOS.get(scenario_id, SCENARIOS["historical_observed"])
    ov = overrides or {}

    rain_mult = float(ov.get("rain_multiplier", scen["rain_multiplier"]))
    wind_delta = float(ov.get("wind_delta_kmh", scen["wind_delta_kmh"]))
    temp_delta = float(ov.get("temp_delta_c", scen["temp_delta_c"]))
    press_delta = float(ov.get("pressure_delta_hpa", scen["pressure_delta_hpa"]))
    soil_delta = float(ov.get("soil_delta_pct", scen["soil_delta_pct"]))

    window_14: list[tuple[date, WeatherObservation | None]] = [
        (target_date + timedelta(days=offset), dataset.weather_by_loc_date.get((location_id, target_date + timedelta(days=offset))))
        for offset in range(-13, 1)
    ]
    window_7 = window_14[-7:]
    window_5 = window_14[-5:]
    window_3 = window_14[-3:]

    obs_14 = [o for _, o in window_14 if o is not None]
    obs_7 = [o for _, o in window_7 if o is not None]
    obs_5 = [o for _, o in window_5 if o is not None]
    obs_3 = [o for _, o in window_3 if o is not None]

    imputed: list[str] = []

    def _arr(obs_list: list[WeatherObservation], attr: str, transform) -> np.ndarray:
        vals = [transform(getattr(o, attr)) for o in obs_list if getattr(o, attr) is not None]
        return np.array(vals, dtype=np.float64)

    r3 = _arr(obs_3, "rainfall_mm", lambda v: max(0.0, v * rain_mult))
    r7 = _arr(obs_7, "rainfall_mm", lambda v: max(0.0, v * rain_mult))
    r14 = _arr(obs_14, "rainfall_mm", lambda v: max(0.0, v * rain_mult))

    def _scaled_sum(arr: np.ndarray, expected_days: int, tag: str) -> float:
        if arr.size == 0:
            imputed.append(tag)
            return 0.0
        total = float(np.sum(arr))
        if arr.size < expected_days:
            imputed.append(tag)
            return total * (expected_days / arr.size)
        return total

    rain_3d_sum = _scaled_sum(r3, 3, "rain_3d_sum")
    rain_7d_sum = _scaled_sum(r7, 7, "rain_7d_sum")
    rain_14d_sum = _scaled_sum(r14, 14, "rain_14d_sum")
    if r7.size > 0:
        rain_1d_max = float(np.max(r7))
    else:
        rain_1d_max = 0.0
        imputed.append("rain_1d_max")

    w5 = _arr(obs_5, "wind_speed_kmh", lambda v: max(0.0, v + wind_delta))
    g5 = _arr(obs_5, "wind_gust_kmh", lambda v: max(0.0, v + wind_delta * 1.35))
    if w5.size > 0:
        wind_max_kmh = float(np.max(w5))
    else:
        wind_max_kmh = 15.0 + max(0.0, wind_delta)
        imputed.append("wind_max_kmh")
    if g5.size > 0:
        gust_max_kmh = float(np.max(g5))
    else:
        gust_max_kmh = wind_max_kmh * 1.35
        imputed.append("gust_max_kmh")

    p5 = _arr(obs_5, "pressure_hpa", lambda v: max(940.0, min(1035.0, v + press_delta)))
    if p5.size > 0:
        pressure_min_hpa = float(np.min(p5))
    else:
        pressure_min_hpa = 1009.0 + press_delta
        imputed.append("pressure_min_hpa")

    p_early = _arr(obs_7[:4], "pressure_hpa", lambda v: max(940.0, min(1035.0, v + press_delta)))
    p_late = _arr(obs_3, "pressure_hpa", lambda v: max(940.0, min(1035.0, v + press_delta)))
    if p_early.size > 0 and p_late.size > 0:
        pressure_drop_3d = max(0.0, float(np.mean(p_early) - np.min(p_late)))
    else:
        pressure_drop_3d = max(0.0, -press_delta * 0.5)
        if p_late.size == 0:
            imputed.append("pressure_drop_3d")

    t5 = _arr(obs_5, "temperature_c", lambda v: v + temp_delta)
    if t5.size > 0:
        temp_mean_5d = float(np.mean(t5))
        temp_max_5d = float(np.max(t5))
    else:
        temp_mean_5d = 27.0 + temp_delta
        temp_max_5d = temp_mean_5d + 1.5
        imputed.extend(["temp_mean_5d", "temp_max_5d"])

    h5 = _arr(obs_5, "humidity_pct", lambda v: v)
    if h5.size > 0:
        humidity_mean_5d = float(np.mean(h5))
    else:
        humidity_mean_5d = 65.0
        imputed.append("humidity_mean_5d")

    s7 = _arr(obs_7, "soil_moisture_pct", lambda v: max(4.0, min(100.0, v + soil_delta)))
    if s7.size > 0:
        soil_moisture_latest = float(s7[-1])
    else:
        soil_moisture_latest = max(12.0, min(95.0, 28.0 + rain_7d_sum * 0.16 + soil_delta))
        imputed.append("soil_moisture_latest")

    r_base = river_baselines.get(location_id) if river_baselines is not None else _river_baseline(dataset, loc)
    riv7 = _arr(obs_7, "river_level_m", lambda v: v)
    if riv7.size > 0 and r_base is not None:
        river_latest = float(riv7[-1]) + (rain_mult - 1.0) * 0.9
        river_anomaly_m = river_latest - r_base
    else:
        river_latest = None
        river_anomaly_m = 0.0
        if loc.terrain_type in ("river_floodplain", "coastal_delta", "urban_basin", "estuarine_island"):
            imputed.append("river_anomaly_m")

    drainage = loc.drainage_capacity_index
    if drainage is None:
        drainage = 0.45
        imputed.append("drainage_capacity_index")
    drainage_deficit = 1.0 - drainage

    if loc.shelter_capacity_per_1000 is None:
        imputed.append("shelter_capacity_per_1000")

    elevation_log = float(np.log1p(max(0.0, loc.elevation_m)))
    coastal_proximity = float(np.exp(-loc.coastal_distance_km / 45.0))

    doy = target_date.timetuple().tm_yday
    angle = 2.0 * math.pi * doy / 365.25
    monsoon_sin = math.sin(angle)
    monsoon_cos = math.cos(angle)

    values = {
        "rain_3d_sum": round(rain_3d_sum, 2),
        "rain_7d_sum": round(rain_7d_sum, 2),
        "rain_14d_sum": round(rain_14d_sum, 2),
        "rain_1d_max": round(rain_1d_max, 2),
        "wind_max_kmh": round(wind_max_kmh, 2),
        "gust_max_kmh": round(gust_max_kmh, 2),
        "pressure_min_hpa": round(pressure_min_hpa, 2),
        "pressure_drop_3d": round(pressure_drop_3d, 2),
        "temp_mean_5d": round(temp_mean_5d, 2),
        "temp_max_5d": round(temp_max_5d, 2),
        "humidity_mean_5d": round(humidity_mean_5d, 2),
        "soil_moisture_latest": round(soil_moisture_latest, 2),
        "river_anomaly_m": round(river_anomaly_m, 3),
        "elevation_log": round(elevation_log, 3),
        "coastal_proximity": round(coastal_proximity, 3),
        "floodplain_exposure": round(loc.floodplain_exposure_index, 3),
        "drainage_deficit": round(drainage_deficit, 3),
        "housing_vulnerability": round(loc.housing_vulnerability_index, 3),
        "monsoon_season_sin": round(monsoon_sin, 4),
        "monsoon_season_cos": round(monsoon_cos, 4),
    }

    series_14d: list[dict[str, Any]] = []
    for d, o in window_14:
        if o is None:
            series_14d.append(
                {
                    "date": d.isoformat(),
                    "missing": True,
                    "rainfall_mm": None,
                    "wind_speed_kmh": None,
                    "wind_gust_kmh": None,
                    "pressure_hpa": None,
                    "temperature_c": None,
                    "humidity_pct": None,
                    "soil_moisture_pct": None,
                    "river_level_m": None,
                }
            )
        else:
            series_14d.append(
                {
                    "date": d.isoformat(),
                    "missing": False,
                    "rainfall_mm": round(o.rainfall_mm * rain_mult, 1) if o.rainfall_mm is not None else None,
                    "wind_speed_kmh": round(max(0.0, o.wind_speed_kmh + wind_delta), 1)
                    if o.wind_speed_kmh is not None
                    else None,
                    "wind_gust_kmh": round(max(0.0, o.wind_gust_kmh + wind_delta * 1.35), 1)
                    if o.wind_gust_kmh is not None
                    else None,
                    "pressure_hpa": round(max(940.0, min(1035.0, o.pressure_hpa + press_delta)), 1)
                    if o.pressure_hpa is not None
                    else None,
                    "temperature_c": round(o.temperature_c + temp_delta, 1)
                    if o.temperature_c is not None
                    else None,
                    "humidity_pct": o.humidity_pct,
                    "soil_moisture_pct": round(max(4.0, min(100.0, o.soil_moisture_pct + soil_delta)), 1)
                    if o.soil_moisture_pct is not None
                    else None,
                    "river_level_m": round(o.river_level_m + (rain_mult - 1.0) * 0.9, 2)
                    if o.river_level_m is not None
                    else None,
                }
            )

    days_present_7d = len(obs_7)
    days_present_14d = len(obs_14)
    key_sensor_checks = 0
    key_sensor_present = 0
    for o in obs_7:
        for fld in ("rainfall_mm", "wind_speed_kmh", "pressure_hpa", "temperature_c", "soil_moisture_pct"):
            key_sensor_checks += 1
            if getattr(o, fld) is not None:
                key_sensor_present += 1

    day_ratio = days_present_7d / 7.0
    sensor_ratio = (key_sensor_present / key_sensor_checks) if key_sensor_checks else 0.0
    attr_penalty = 0.10 * len(loc.missing_attributes())
    coverage_score = max(0.0, min(100.0, (0.55 * day_ratio + 0.45 * sensor_ratio - attr_penalty) * 100.0))

    window_coverage = {
        "days_present_7d": days_present_7d,
        "days_present_14d": days_present_14d,
        "sensor_completeness_7d_pct": round(sensor_ratio * 100.0, 1),
        "coverage_score_pct": round(coverage_score, 1),
        "missing_location_attributes": loc.missing_attributes(),
        "imputed_features": sorted(set(imputed)),
    }

    raw_summary = {
        "rain_3d_sum": round(rain_3d_sum, 1),
        "rain_7d_sum": round(rain_7d_sum, 1),
        "rain_1d_max": round(rain_1d_max, 1),
        "wind_max_kmh": round(wind_max_kmh, 1),
        "gust_max_kmh": round(gust_max_kmh, 1),
        "pressure_min_hpa": round(pressure_min_hpa, 1),
        "pressure_drop_3d": round(pressure_drop_3d, 1),
        "temp_max_5d": round(temp_max_5d, 1),
        "humidity_mean_5d": round(humidity_mean_5d, 1),
        "soil_moisture_latest": round(soil_moisture_latest, 1),
        "river_latest_m": round(river_latest, 2) if river_latest is not None else None,
        "river_baseline_m": round(r_base, 2) if r_base is not None else None,
    }

    return ExtractedFeatures(
        values=values,
        raw_summary=raw_summary,
        window_coverage=window_coverage,
        imputed_fields=sorted(set(imputed)),
        series_14d=series_14d,
    )
