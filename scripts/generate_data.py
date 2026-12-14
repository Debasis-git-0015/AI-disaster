"""Generate realistic synthetic datasets for AI Disaster Risk & Preparedness Intelligence.

Creates:
- data/locations.csv
- data/weather_observations.csv
- data/historical_events.csv
- data/preparedness_guidance.json
"""

from __future__ import annotations

import csv
import json
import math
import os
import random
from datetime import date, timedelta
from pathlib import Path

SEED = 42
START_DATE = date(2023, 1, 1)
END_DATE = date(2025, 12, 31)

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"


LOCATIONS = [
    {
        "location_id": "LOC-01",
        "location_name": "Kochi Coastal Ward",
        "region": "South-West Coast",
        "terrain_type": "coastal_delta",
        "latitude": 9.9312,
        "longitude": 76.2673,
        "elevation_m": 4.5,
        "coastal_distance_km": 1.8,
        "population_density_per_km2": 6200,
        "floodplain_exposure_index": 0.86,
        "drainage_capacity_index": 0.42,
        "housing_vulnerability_index": 0.58,
        "shelter_capacity_per_1000": 28.0,
        "vulnerable_population_pct": 24.5,
        "monitoring_status": "full",
    },
    {
        "location_id": "LOC-02",
        "location_name": "Puri Shoreline Zone",
        "region": "East Coast",
        "terrain_type": "coastal_delta",
        "latitude": 19.8135,
        "longitude": 85.8312,
        "elevation_m": 6.0,
        "coastal_distance_km": 0.9,
        "population_density_per_km2": 4100,
        "floodplain_exposure_index": 0.78,
        "drainage_capacity_index": 0.48,
        "housing_vulnerability_index": 0.67,
        "shelter_capacity_per_1000": 45.0,
        "vulnerable_population_pct": 26.2,
        "monitoring_status": "full",
    },
    {
        "location_id": "LOC-03",
        "location_name": "Cuttack Delta Basin",
        "region": "East River Delta",
        "terrain_type": "river_floodplain",
        "latitude": 20.4625,
        "longitude": 85.8830,
        "elevation_m": 22.0,
        "coastal_distance_km": 54.0,
        "population_density_per_km2": 5100,
        "floodplain_exposure_index": 0.89,
        "drainage_capacity_index": 0.36,
        "housing_vulnerability_index": 0.61,
        "shelter_capacity_per_1000": 22.0,
        "vulnerable_population_pct": 23.8,
        "monitoring_status": "full",
    },
    {
        "location_id": "LOC-04",
        "location_name": "Patna Riverfront",
        "region": "Gangetic Plain",
        "terrain_type": "river_floodplain",
        "latitude": 25.5941,
        "longitude": 85.1376,
        "elevation_m": 53.0,
        "coastal_distance_km": 480.0,
        "population_density_per_km2": 7400,
        "floodplain_exposure_index": 0.84,
        "drainage_capacity_index": 0.33,
        "housing_vulnerability_index": 0.64,
        "shelter_capacity_per_1000": 18.5,
        "vulnerable_population_pct": 27.1,
        "monitoring_status": "full",
    },
    {
        "location_id": "LOC-05",
        "location_name": "Mumbai Lowland Creek",
        "region": "West Urban Coast",
        "terrain_type": "urban_basin",
        "latitude": 19.0760,
        "longitude": 72.8777,
        "elevation_m": 8.0,
        "coastal_distance_km": 3.5,
        "population_density_per_km2": 18500,
        "floodplain_exposure_index": 0.81,
        "drainage_capacity_index": 0.31,
        "housing_vulnerability_index": 0.54,
        "shelter_capacity_per_1000": 15.0,
        "vulnerable_population_pct": 21.4,
        "monitoring_status": "full",
    },
    {
        "location_id": "LOC-06",
        "location_name": "Shimla Steep Ridge",
        "region": "Western Himalayas",
        "terrain_type": "mountain_slope",
        "latitude": 31.1048,
        "longitude": 77.1734,
        "elevation_m": 2150.0,
        "coastal_distance_km": 1150.0,
        "population_density_per_km2": 2900,
        "floodplain_exposure_index": 0.14,
        "drainage_capacity_index": 0.55,
        "housing_vulnerability_index": 0.62,
        "shelter_capacity_per_1000": 24.0,
        "vulnerable_population_pct": 22.0,
        "monitoring_status": "full",
    },
    {
        "location_id": "LOC-07",
        "location_name": "Guwahati Brahmaputra Bank",
        "region": "North-East Valley",
        "terrain_type": "river_floodplain",
        "latitude": 26.1445,
        "longitude": 91.7362,
        "elevation_m": 55.0,
        "coastal_distance_km": 410.0,
        "population_density_per_km2": 4800,
        "floodplain_exposure_index": 0.91,
        "drainage_capacity_index": 0.35,
        "housing_vulnerability_index": 0.65,
        "shelter_capacity_per_1000": 20.0,
        "vulnerable_population_pct": 25.3,
        "monitoring_status": "full",
    },
    {
        "location_id": "LOC-08",
        "location_name": "Jaipur Arid Urban",
        "region": "North-West Plains",
        "terrain_type": "semi_arid_plain",
        "latitude": 26.9124,
        "longitude": 75.7873,
        "elevation_m": 431.0,
        "coastal_distance_km": 680.0,
        "population_density_per_km2": 6500,
        "floodplain_exposure_index": 0.22,
        "drainage_capacity_index": 0.61,
        "housing_vulnerability_index": 0.45,
        "shelter_capacity_per_1000": 31.0,
        "vulnerable_population_pct": 22.6,
        "monitoring_status": "full",
    },
    {
        "location_id": "LOC-09",
        "location_name": "Sundarban Creek Outpost",
        "region": "Lower Delta Estuary",
        "terrain_type": "estuarine_island",
        "latitude": 21.9497,
        "longitude": 89.1833,
        "elevation_m": 2.5,
        "coastal_distance_km": 4.0,
        "population_density_per_km2": 1600,
        "floodplain_exposure_index": 0.94,
        "drainage_capacity_index": "",  # Intentionally missing attribute
        "housing_vulnerability_index": 0.81,
        "shelter_capacity_per_1000": "",  # Intentionally missing attribute
        "vulnerable_population_pct": 29.8,
        "monitoring_status": "partial_sensors",
    },
    {
        "location_id": "LOC-10",
        "location_name": "Nilgiri Foothill Station",
        "region": "Southern Ghats",
        "terrain_type": "mountain_slope",
        "latitude": 11.4102,
        "longitude": 76.6950,
        "elevation_m": 1680.0,
        "coastal_distance_km": 110.0,
        "population_density_per_km2": 950,
        "floodplain_exposure_index": 0.18,
        "drainage_capacity_index": 0.59,
        "housing_vulnerability_index": 0.53,
        "shelter_capacity_per_1000": 19.0,
        "vulnerable_population_pct": 26.5,
        "monitoring_status": "sparse_station",
    },
]


# Curated historical events across 2023-2025 with realistic seasonal & geographic timing.
# Each tuple: (location_id, date_str, event_type, severity_level, severity_score, affected_pop, econ_k, duration_days, trigger, notes)
RAW_EVENTS = [
    # LOC-01 Kochi Coastal Ward (SW Monsoon floods + pre/post cyclone)
    ("LOC-01", "2023-06-18", "Flood", "High", 7.6, 18500, 4200, 4, "Sustained SW monsoon cloudburst and tidal backflow", "Low-lying wards inundated after 4-day heavy rain."),
    ("LOC-01", "2023-07-24", "Flood", "Moderate", 5.8, 9200, 1750, 3, "Monsoon trough surge and clogged coastal canals", "Localized street flooding and temporary transit disruption."),
    ("LOC-01", "2023-11-04", "Cyclone", "Moderate", 6.1, 14000, 3100, 2, "Arabian Sea depression bringing 88 km/h gusts", "Minor roof damage and fishing harbor suspension."),
    ("LOC-01", "2024-06-29", "Flood", "Critical", 8.8, 34200, 9400, 5, "Extreme 7-day monsoon accumulation with spring tide", "Evacuation shelters opened across 6 coastal divisions."),
    ("LOC-01", "2024-08-12", "Flood", "High", 7.4, 16800, 3900, 3, "Repeated heavy rain bands over saturated coastal soil", "Canal embankments overflowed in eastern ward."),
    ("LOC-01", "2025-05-22", "Cyclone", "High", 7.9, 26500, 7600, 3, "Pre-monsoon cyclonic storm tracking parallel to coast", "Gale-force gusts, power outages, and coastal surge."),
    ("LOC-01", "2025-07-15", "Flood", "High", 7.3, 15400, 3500, 3, "Intense monsoon spell exceeding drainage design load", "Basement pumping stations overwhelmed for 36 hours."),

    # LOC-02 Puri Shoreline Zone (Bay cyclones + coastal floods)
    ("LOC-02", "2023-05-14", "Cyclone", "High", 8.1, 41000, 11800, 3, "Bay of Bengal cyclonic storm making nearby landfall", "112 km/h peak gusts; precautionary coastal evacuation."),
    ("LOC-02", "2023-10-25", "Cyclone", "Critical", 9.1, 68000, 21500, 4, "Severe post-monsoon cyclone with 2.4 m storm surge", "Widespread utility pole damage and saline inundation."),
    ("LOC-02", "2024-08-03", "Flood", "Moderate", 5.9, 11200, 2100, 3, "Monsoon depression rain over flat coastal plain", "Road access cut to 4 peripheral hamlets."),
    ("LOC-02", "2024-10-24", "Cyclone", "High", 8.4, 52000, 14200, 3, "October severe cyclone approaching Odisha shoreline", "High winds and 240 mm 48-hour rainfall."),
    ("LOC-02", "2025-04-28", "Heatwave", "Moderate", 5.7, 19000, 950, 5, "Pre-monsoon coastal heat dome with high humidity", "Heat stress advisories and afternoon work restrictions."),
    ("LOC-02", "2025-11-08", "Cyclone", "High", 7.7, 36000, 8900, 3, "Late-season cyclonic circulation with gale winds", "Shoreline erosion and temporary shelter activation."),

    # LOC-03 Cuttack Delta Basin (River floods + heatwaves + cyclone winds)
    ("LOC-03", "2023-05-29", "Heatwave", "High", 7.2, 42000, 1600, 6, "Persistent dry northwesterly winds and 44C peaks", "Hospital outpatient surge for heat exhaustion."),
    ("LOC-03", "2023-08-19", "Flood", "High", 8.0, 47000, 10800, 5, "Upstream catchment release plus deltaic rainfall", "Mahanadi tributaries breached low embankments."),
    ("LOC-03", "2023-10-26", "Cyclone", "Moderate", 6.4, 24000, 4600, 2, "Inland remnant gale winds from coastal cyclone", "Treefall and agricultural crop lodging."),
    ("LOC-03", "2024-05-19", "Heatwave", "High", 7.5, 49000, 2100, 7, "Severe May heat spell exceeding 44.5C for 4 days", "School schedules shifted and cooling centers opened."),
    ("LOC-03", "2024-09-11", "Flood", "Critical", 8.9, 64000, 16500, 6, "Slow-moving monsoon low over delta basin", "Prolonged waterlogging in low-drainage sectors."),
    ("LOC-03", "2025-07-29", "Flood", "High", 7.6, 38000, 8700, 4, "Peak monsoon discharge and local cloudburst", "River gauge exceeded danger mark for 72 hours."),

    # LOC-04 Patna Riverfront (River floods + intense Gangetic heatwaves)
    ("LOC-04", "2023-06-11", "Heatwave", "Critical", 8.5, 95000, 3800, 7, "Extreme pre-monsoon heatwave with warm nights", "Power grid peak load stress and heat-stroke alerts."),
    ("LOC-04", "2023-08-27", "Flood", "High", 7.9, 72000, 14500, 6, "Swollen river stage combined with urban drainage deficit", "Riverfront wards flooded; pumping deployed."),
    ("LOC-04", "2024-05-28", "Heatwave", "Critical", 8.9, 118000, 4900, 8, "Historic dry heat spell reaching 45.8C", "Emergency hydration kiosks and daytime work ban."),
    ("LOC-04", "2024-09-24", "Flood", "Critical", 9.0, 105000, 22400, 7, "Late-monsoon basin deluge and high river crest", "Major urban floodplain inundation across 11 wards."),
    ("LOC-04", "2025-06-05", "Heatwave", "High", 7.8, 82000, 3100, 6, "Delayed monsoon onset and 43.9C heat plateau", "Vulnerable elderly outreach activated."),
    ("LOC-04", "2025-08-18", "Flood", "High", 7.7, 68000, 13200, 5, "Multi-day Gangetic trough rainfall", "Low-lying settlements relocated to schools."),

    # LOC-05 Mumbai Lowland Creek (Urban monsoon floods + Arabian Sea wind/flood)
    ("LOC-05", "2023-07-08", "Flood", "Critical", 8.7, 145000, 28500, 4, "24-hour extreme rain coinciding with high tide", "Rail corridors halted; creek overflowed retaining walls."),
    ("LOC-05", "2023-09-09", "Flood", "Moderate", 6.2, 54000, 7200, 2, "Intense convective cell over impervious urban basin", "Underpasses submerged during peak commute."),
    ("LOC-05", "2024-07-21", "Flood", "Critical", 9.2, 178000, 36000, 5, "Prolonged 5-day wet spell saturating urban catchment", "Creek basin breached; emergency dewatering deployed."),
    ("LOC-05", "2024-08-29", "Flood", "High", 7.5, 89000, 14800, 3, "High-intensity rainband and blocked stormwater outfalls", "Ground-floor commercial and residential losses."),
    ("LOC-05", "2025-05-25", "Cyclone", "Moderate", 6.3, 46000, 8400, 2, "Offshore cyclonic system driving 84 km/h squalls", "Marine traffic suspended and scaffolding collapses."),
    ("LOC-05", "2025-07-19", "Flood", "High", 8.1, 112000, 21000, 3, "Heavy monsoon surge with tidal lock at creek mouth", "Suburban pockets isolated for 24 hours."),

    # LOC-06 Shimla Steep Ridge (Landslides during intense monsoon/cloudbursts)
    ("LOC-06", "2023-07-11", "Landslide", "High", 8.0, 9500, 5400, 3, "Steep-slope saturation after 5 days of hill rain", "Highway cut at 3 locations; retaining walls failed."),
    ("LOC-06", "2023-08-14", "Landslide", "Critical", 9.1, 16500, 11200, 5, "Cloudburst triggering multiple debris flows", "Severe slope failure damaging hillside structures."),
    ("LOC-06", "2024-07-28", "Landslide", "High", 7.7, 8200, 4600, 3, "Persistent antecedent soil moisture above 85%", "Hill road blocked and localized evacuations."),
    ("LOC-06", "2024-08-22", "Landslide", "Moderate", 6.1, 4100, 1900, 2, "Localized slope slip on saturated cut-slope", "Single-lane disruption and utility line repair."),
    ("LOC-06", "2025-08-06", "Landslide", "High", 8.2, 11400, 6800, 4, "Multi-day monsoon storm on fractured hill strata", "Preventive evacuation of unstable ridge blocks."),

    # LOC-07 Guwahati Brahmaputra Bank (River floods + hillside landslides in peripheral ridges)
    ("LOC-07", "2023-06-22", "Flood", "High", 8.2, 58000, 12100, 6, "Early monsoon surge swelling Brahmaputra tributaries", "Urban wetland spill and riverside inundation."),
    ("LOC-07", "2024-06-19", "Flood", "Critical", 8.9, 86000, 19800, 7, "Persistent Himalayan catchment rain and local deluge", "Relief camps opened across riverside zones."),
    ("LOC-07", "2024-07-09", "Landslide", "Moderate", 6.0, 3800, 1650, 2, "Saturated foothill pocket slip after heavy rain", "Localized slope clearance required."),
    ("LOC-07", "2025-06-27", "Flood", "High", 7.8, 52000, 10900, 5, "June flood pulse overtopping secondary bunds", "Disruption to arterial roads and ferry docks."),
    ("LOC-07", "2025-09-03", "Flood", "Moderate", 6.3, 29000, 5100, 3, "Late-season convective rain over high groundwater", "Waterlogging in low-elevation wards."),

    # LOC-08 Jaipur Arid Urban (Severe heatwaves + rare urban flash flood)
    ("LOC-08", "2023-05-21", "Heatwave", "High", 8.1, 88000, 3200, 6, "Dry desert thermal ridge exceeding 45C", "Night temperatures remained above 31C."),
    ("LOC-08", "2024-05-24", "Heatwave", "Critical", 9.0, 125000, 5400, 8, "Extreme multi-day thermal anomaly peaking at 46.7C", "Heat emergency wards activated citywide."),
    ("LOC-08", "2024-08-14", "Flood", "Moderate", 6.4, 27000, 4800, 2, "Rare intense desert monsoon cloudburst (115 mm/day)", "Flash runoff overwhelmed arid-zone stormwater drains."),
    ("LOC-08", "2025-05-16", "Heatwave", "High", 7.9, 79000, 2900, 6, "Early summer extreme heat wave with 14% humidity", "Outdoor construction hours restricted."),
    ("LOC-08", "2025-06-08", "Heatwave", "Moderate", 6.5, 51000, 1800, 4, "Secondary June heat spike before monsoon arrival", "Water tanker deployment to dense settlements."),

    # LOC-09 Sundarban Creek Outpost (Partial sensors: cyclone + coastal floods; 1 event in partial-gap period)
    ("LOC-09", "2023-10-27", "Cyclone", "High", 8.3, 22000, 6900, 3, "Estuarine storm surge and cyclonic gusts", "Embankment overtopping in 3 creek islands."),
    ("LOC-09", "2024-05-27", "Cyclone", "Critical", 9.0, 31500, 10400, 4, "Severe pre-monsoon cyclone crossing Sundarban delta", "Tidal breach flooded agricultural polders; partial sensor loss."),
    ("LOC-09", "2025-08-11", "Flood", "High", 7.6, 17400, 4300, 4, "Monsoon spring tide combined with creek swelling", "Temporary boat evacuation and saline pond impact."),

    # LOC-10 Nilgiri Foothill Station (Sparse station: only 2 landslides recorded)
    ("LOC-10", "2024-07-30", "Landslide", "High", 7.4, 4200, 2900, 3, "Heavy SW monsoon rain on ghat road cut-slopes", "Ghat rail/road closed; isolated hamlet cut off."),
    ("LOC-10", "2025-10-18", "Landslide", "Moderate", 5.8, 2100, 1200, 2, "NE monsoon intense shower on saturated slope", "Minor debris flow cleared within 36 hours."),
]


def seasonal_baseline(loc: dict, d: date, rng: random.Random) -> dict[str, float]:
    """Generate realistic daily baseline weather for a location and date."""
    day_of_year = d.timetuple().tm_yday
    month = d.month
    terrain = loc["terrain_type"]
    lat = loc["latitude"]

    # Seasonal temperature cycle (peaking May/early June in India-like climate)
    phase = 2 * math.pi * (day_of_year - 140) / 365.0
    if terrain == "mountain_slope":
        base_temp = 17.5 + 7.5 * math.cos(phase)
    elif terrain == "semi_arid_plain":
        base_temp = 30.0 + 11.5 * math.cos(phase)
    elif terrain in ("coastal_delta", "estuarine_island"):
        base_temp = 29.0 + 4.2 * math.cos(phase)
    else:
        base_temp = 28.5 + 8.5 * math.cos(phase)

    # Monsoon cooling (Jun-Sep)
    if 6 <= month <= 9:
        base_temp -= 3.2 if terrain != "coastal_delta" else 1.8

    temp = round(base_temp + rng.gauss(0, 1.6), 1)

    # Rainfall probability and amount by season & region
    is_sw_monsoon = 6 <= month <= 9
    is_ne_monsoon = 10 <= month <= 11 and lat < 21.0
    if terrain == "semi_arid_plain":
        rain_prob = 0.22 if (7 <= month <= 8) else 0.03
        rain_scale = 11.0
    elif terrain == "mountain_slope":
        rain_prob = 0.62 if is_sw_monsoon else (0.28 if is_ne_monsoon else 0.14)
        rain_scale = 18.0
    elif terrain in ("coastal_delta", "estuarine_island", "urban_basin"):
        rain_prob = 0.72 if is_sw_monsoon else (0.35 if is_ne_monsoon else 0.10)
        rain_scale = 22.0
    else:  # river_floodplain
        rain_prob = 0.64 if is_sw_monsoon else 0.08
        rain_scale = 19.0

    if rng.random() < rain_prob:
        rainfall = round(min(135.0, rng.expovariate(1.0 / rain_scale)), 1)
    else:
        rainfall = 0.0

    # Humidity
    if terrain in ("coastal_delta", "estuarine_island", "urban_basin"):
        hum = 76.0 + (12.0 if is_sw_monsoon else 0.0) + rng.gauss(0, 5.5)
    elif terrain == "semi_arid_plain":
        hum = 34.0 + (28.0 if is_sw_monsoon else 0.0) + rng.gauss(0, 7.0)
    else:
        hum = 62.0 + (18.0 if is_sw_monsoon else 0.0) + rng.gauss(0, 6.5)
    if rainfall > 15:
        hum += 9.0
    humidity = round(max(12.0, min(99.0, hum)), 1)

    # Wind and pressure
    if terrain in ("coastal_delta", "estuarine_island"):
        wind = max(6.0, rng.gauss(21.0, 6.0))
    else:
        wind = max(4.0, rng.gauss(14.0, 4.5))
    gust = wind * rng.uniform(1.25, 1.55)
    pressure = 1011.0 - (4.0 if is_sw_monsoon else 0.0) + rng.gauss(0, 2.5)

    return {
        "rainfall_mm": rainfall,
        "wind_speed_kmh": round(wind, 1),
        "wind_gust_kmh": round(gust, 1),
        "pressure_hpa": round(pressure, 1),
        "temperature_c": temp,
        "humidity_pct": humidity,
    }


def apply_event_signatures(
    weather_by_loc_date: dict[tuple[str, date], dict],
    rng: random.Random,
) -> None:
    """Inject physically realistic precursor weather signatures leading up to each historical event."""
    for evt in RAW_EVENTS:
        loc_id, d_str, etype, sev, score, *_ = evt
        edate = date.fromisoformat(d_str)
        intensity = 0.75 + 0.05 * score  # ~1.0 to 1.2

        if etype == "Flood":
            # 6-day wet buildup peaking on event day / day-1
            for offset in range(-5, 2):
                d = edate + timedelta(days=offset)
                rec = weather_by_loc_date.get((loc_id, d))
                if not rec:
                    continue
                peak_factor = 1.0 - abs(offset + 0.5) * 0.13
                added_rain = max(25.0, rng.uniform(55.0, 145.0) * intensity * peak_factor)
                rec["rainfall_mm"] = round(min(295.0, rec["rainfall_mm"] + added_rain), 1)
                rec["humidity_pct"] = round(min(99.0, max(rec["humidity_pct"], rng.uniform(86.0, 98.0))), 1)
                rec["pressure_hpa"] = round(min(rec["pressure_hpa"], rng.uniform(998.0, 1005.0)), 1)
                rec["wind_speed_kmh"] = round(max(rec["wind_speed_kmh"], rng.uniform(22.0, 44.0)), 1)
                rec["wind_gust_kmh"] = round(max(rec["wind_gust_kmh"], rec["wind_speed_kmh"] * 1.45), 1)

        elif etype == "Cyclone":
            # 4-day cyclonic approach: falling pressure, rising wind & rain
            for offset in range(-3, 2):
                d = edate + timedelta(days=offset)
                rec = weather_by_loc_date.get((loc_id, d))
                if not rec:
                    continue
                closeness = max(0.35, 1.0 - abs(offset) * 0.25)
                wind = rng.uniform(72.0, 118.0) * intensity * closeness
                gust = wind * rng.uniform(1.32, 1.52)
                pressure = 1007.0 - (24.0 * intensity * closeness) + rng.uniform(-2.0, 2.0)
                rain = rng.uniform(45.0, 165.0) * intensity * closeness
                rec["wind_speed_kmh"] = round(max(rec["wind_speed_kmh"], wind), 1)
                rec["wind_gust_kmh"] = round(max(rec["wind_gust_kmh"], gust), 1)
                rec["pressure_hpa"] = round(min(rec["pressure_hpa"], pressure), 1)
                rec["rainfall_mm"] = round(max(rec["rainfall_mm"], rain), 1)
                rec["humidity_pct"] = round(min(99.0, max(rec["humidity_pct"], rng.uniform(88.0, 99.0))), 1)

        elif etype == "Heatwave":
            # 7-day dry hot dome peaking around event date
            for offset in range(-5, 3):
                d = edate + timedelta(days=offset)
                rec = weather_by_loc_date.get((loc_id, d))
                if not rec:
                    continue
                peak = 1.0 - abs(offset) * 0.06
                target_t = rng.uniform(42.0, 46.2) * (0.94 + 0.015 * score) * peak
                rec["temperature_c"] = round(max(rec["temperature_c"], min(47.8, target_t)), 1)
                rec["rainfall_mm"] = 0.0
                if loc_id == "LOC-02":  # coastal heatwave has moderate humidity
                    rec["humidity_pct"] = round(rng.uniform(48.0, 66.0), 1)
                else:
                    rec["humidity_pct"] = round(rng.uniform(12.0, 28.0), 1)
                rec["wind_speed_kmh"] = round(rng.uniform(8.0, 18.0), 1)
                rec["wind_gust_kmh"] = round(rec["wind_speed_kmh"] * 1.3, 1)

        elif etype == "Landslide":
            # 6-day antecedent rainfall soaking slope + heavy trigger on -1..0
            for offset in range(-5, 2):
                d = edate + timedelta(days=offset)
                rec = weather_by_loc_date.get((loc_id, d))
                if not rec:
                    continue
                burst = 1.15 if offset in (-1, 0) else 0.65
                added_rain = rng.uniform(38.0, 110.0) * intensity * burst
                rec["rainfall_mm"] = round(min(240.0, rec["rainfall_mm"] + added_rain), 1)
                rec["humidity_pct"] = round(min(99.0, max(rec["humidity_pct"], rng.uniform(87.0, 97.0))), 1)


def compute_soil_and_river(
    loc: dict,
    dates: list[date],
    weather_by_loc_date: dict[tuple[str, date], dict],
    rng: random.Random,
) -> None:
    """Compute realistic Antecedent Precipitation Index (soil moisture) and river stage."""
    loc_id = loc["location_id"]
    terrain = loc["terrain_type"]
    has_river = terrain in ("river_floodplain", "coastal_delta", "urban_basin", "estuarine_island")
    soil = 35.0 if terrain != "semi_arid_plain" else 16.0
    river_base = 2.4 if terrain == "river_floodplain" else (1.5 if terrain in ("coastal_delta", "urban_basin") else 1.8)
    api = 15.0

    for d in dates:
        rec = weather_by_loc_date[(loc_id, d)]
        rain = rec["rainfall_mm"]
        temp = rec["temperature_c"]

        # Soil moisture responds to rainfall and dries faster in heat
        evap = max(0.8, (temp - 12.0) * 0.14)
        soil = soil * 0.88 + rain * 0.42 - evap * 0.6
        soil = max(8.0, min(98.0, soil + rng.gauss(0, 1.2)))
        rec["soil_moisture_pct"] = round(soil, 1)

        # River level responds to lagged catchment runoff (API)
        api = api * 0.84 + rain
        if has_river:
            seasonal_flow = 1.4 if 6 <= d.month <= 9 else 0.1
            river = river_base + seasonal_flow + (api / 85.0) * (1.2 if terrain == "river_floodplain" else 0.65)
            rec["river_level_m"] = round(max(0.6, river + rng.gauss(0, 0.08)), 2)
        else:
            rec["river_level_m"] = ""


def apply_coverage_gaps(
    loc: dict,
    dates: list[date],
    weather_by_loc_date: dict[tuple[str, date], dict],
    rng: random.Random,
) -> list[dict]:
    """Inject realistic missing observations for partial/sparse stations."""
    loc_id = loc["location_id"]
    status = loc["monitoring_status"]
    rows = []

    for d in dates:
        rec = weather_by_loc_date[(loc_id, d)]

        # LOC-09: 90-day sensor outage in Jan-Mar 2024 + intermittent missing soil/pressure
        if status == "partial_sensors":
            if date(2024, 1, 15) <= d <= date(2024, 4, 15):
                continue
            if rng.random() < 0.35:
                rec["soil_moisture_pct"] = ""
            if rng.random() < 0.30:
                rec["pressure_hpa"] = ""
            # Also drop some readings right around 2024-05-27 cyclone to test partial-coverage event handling
            if date(2024, 5, 25) <= d <= date(2024, 5, 26):
                rec["pressure_hpa"] = ""
                rec["wind_gust_kmh"] = ""

        # LOC-10: sparse station (~42% of days recorded, missing soil moisture half the time)
        elif status == "sparse_station":
            # Keep observations around its 2 recorded historical events, drop ~60% elsewhere
            near_event = (
                date(2024, 7, 24) <= d <= date(2024, 8, 1)
                or date(2025, 10, 12) <= d <= date(2025, 10, 20)
            )
            if not near_event and rng.random() < 0.60:
                continue
            if rng.random() < 0.45:
                rec["soil_moisture_pct"] = ""
            if rng.random() < 0.35:
                rec["wind_gust_kmh"] = ""

        rows.append(rec)
    return rows


def build_preparedness_guidance() -> dict:
    """Create structured, cited general preparedness reference guidance."""
    return {
        "disclaimer": (
            "General preparedness reference guidance adapted from public disaster-risk frameworks "
            "(UNDRR Sendai Principles, NDMA Community Preparedness Guidelines, IFRC/Red Cross Ready Guidelines). "
            "Not a substitute for official real-time meteorological forecasts or local civil-defense evacuation orders."
        ),
        "actions": [
            {
                "id": "PREP-FLD-01",
                "disaster_type": "Flood",
                "min_risk_tier": "Moderate",
                "category": "Infrastructure & Drainage",
                "priority": "High",
                "title": "Clear Stormwater Drains, Culverts, and Outfall Channels",
                "description": "Remove silt, solid waste, and debris from local storm drains, canal choke points, and check-valves prior to peak wet windows.",
                "trigger_conditions": ["low_drainage", "high_floodplain_exposure", "high_rainfall_accumulation"],
                "action_steps": [
                    "Audit known waterlogging bottlenecks and culvert inlets in low-elevation wards.",
                    "Pre-position portable dewatering pumps at chronic basement/underpass depressions.",
                    "Verify backflow preventers on tidal or creek-facing outfalls."
                ],
                "source_reference": "NDMA Urban Flood Management & UNDRR Local Drainage Resilience Checklist"
            },
            {
                "id": "PREP-FLD-02",
                "disaster_type": "Flood",
                "min_risk_tier": "Elevated",
                "category": "Evacuation & Shelter",
                "priority": "Critical",
                "title": "Pre-Stage Emergency Shelters and Elevation Staging Zones",
                "description": "Confirm capacity, clean water, backup power, and accessible routes to high-ground shelters before river stages crest.",
                "trigger_conditions": ["low_shelter_capacity", "high_floodplain_exposure", "high_river_stage"],
                "action_steps": [
                    "Inspect designated schools/community halls for dry-floor elevation, sanitation, and backup generators.",
                    "Publish ward-level safe walking routes avoiding low bridges and submerged underpasses.",
                    "Pre-position rescue boats, life jackets, and emergency lighting in floodplain wards."
                ],
                "source_reference": "IFRC Community Flood Evacuation & Shelter Standards"
            },
            {
                "id": "PREP-FLD-03",
                "disaster_type": "Flood",
                "min_risk_tier": "Low",
                "category": "Community & Vulnerable Groups",
                "priority": "Medium",
                "title": "Household Document Waterproofing and Vulnerable-Resident Registry",
                "description": "Prepare household emergency kits and verify contact/transport plans for elderly, disabled, and transit-dependent residents.",
                "trigger_conditions": ["high_vulnerable_pop", "high_housing_vulnerability"],
                "action_steps": [
                    "Update ward-level assistance lists for elderly, medically fragile, and mobility-limited households.",
                    "Advise residents to store identity/medical documents in waterproof pouches above expected flood lines.",
                    "Verify battery-powered radio and offline emergency contact trees."
                ],
                "source_reference": "Red Cross Household & Inclusive Flood Preparedness Guide"
            },
            {
                "id": "PREP-CYC-01",
                "disaster_type": "Cyclone",
                "min_risk_tier": "Moderate",
                "category": "Structural & Coastal Readiness",
                "priority": "High",
                "title": "Secure Roofs, Loose Signage, and Coastal Embankment Weak Points",
                "description": "Inspect fragile roofing, coastal bunds, overhead power corridors, and marine mooring before cyclone season windows.",
                "trigger_conditions": ["coastal_exposure", "high_housing_vulnerability", "high_wind_anomaly"],
                "action_steps": [
                    "Reinforce corrugated/non-engineered roofs and prune overhanging trees near power lines.",
                    "Inspect coastal embankments and sandbag reserves at tidal breach points.",
                    "Notify small-craft/fishing cooperatives regarding seasonal cyclone readiness protocols."
                ],
                "source_reference": "NDMA National Cyclone Risk Mitigation Guidelines"
            },
            {
                "id": "PREP-CYC-02",
                "disaster_type": "Cyclone",
                "min_risk_tier": "Elevated",
                "category": "Evacuation & Shelter",
                "priority": "Critical",
                "title": "Activate Multi-Hazard Cyclone Shelters and Surge-Zone Evacuation Drills",
                "description": "Ensure cyclone shelters have 72-hour potable water, dry rations, medical kits, and surge-safe access roads.",
                "trigger_conditions": ["coastal_exposure", "low_shelter_capacity", "pressure_drop_anomaly"],
                "action_steps": [
                    "Stockpile 72-hour drinking water, non-perishable food, ORS, and essential chronic medications.",
                    "Test backup generators, satellite/VHF communications, and shelter capacity sign-in logs.",
                    "Map households within 2 km of shoreline or estuarine creeks for priority pre-landfall transport."
                ],
                "source_reference": "WMO / UNDRR Coastal Storm Surge & Cyclone Shelter Protocol"
            },
            {
                "id": "PREP-HEAT-01",
                "disaster_type": "Heatwave",
                "min_risk_tier": "Moderate",
                "category": "Public Health & Cooling",
                "priority": "High",
                "title": "Establish Shaded Cooling Centers and Hydration Distribution Points",
                "description": "Open daytime cooling spaces in high-density wards and distribute ORS/potable water at transit hubs and outdoor work sites.",
                "trigger_conditions": ["high_temperature_anomaly", "high_population_density", "high_vulnerable_pop"],
                "action_steps": [
                    "Designate air-conditioned or shaded public halls as midday cooling centers with free drinking water.",
                    "Issue advisory guidance to shift heavy outdoor labor away from 11:00–16:00 peak solar hours.",
                    "Pre-stock Oral Rehydration Salts (ORS) and ice packs at primary health clinics."
                ],
                "source_reference": "WHO / NDMA Heatwave Action Plan Reference Framework"
            },
            {
                "id": "PREP-HEAT-02",
                "disaster_type": "Heatwave",
                "min_risk_tier": "Elevated",
                "category": "Community & Vulnerable Groups",
                "priority": "Critical",
                "title": "Targeted Check-Ins for Elderly, Informal Housing, and Grid Resilience",
                "description": "Monitor vulnerable residents in heat-retaining housing and prepare backup power for critical cooling and health facilities.",
                "trigger_conditions": ["high_housing_vulnerability", "high_vulnerable_pop", "low_soil_moisture"],
                "action_steps": [
                    "Conduct daily community health worker check-ins for isolated elderly and chronic-illness patients.",
                    "Promote low-cost passive cooling (cool-roof white paint, wet curtains, cross-ventilation).",
                    "Coordinate with local utilities to protect hospital and water-pumping feeders during peak afternoon loads."
                ],
                "source_reference": "IFRC Urban Heat Action & Vulnerable Population Guidance"
            },
            {
                "id": "PREP-LND-01",
                "disaster_type": "Landslide",
                "min_risk_tier": "Moderate",
                "category": "Slope & Drainage Stabilization",
                "priority": "High",
                "title": "Inspect Hillside Catchwater Drains, Retaining Walls, and Tension Cracks",
                "description": "Maintain hill-slope surface drainage to prevent pore-water pressure buildup in steep or fractured terrain.",
                "trigger_conditions": ["steep_terrain", "high_soil_moisture", "high_rainfall_accumulation"],
                "action_steps": [
                    "Clear blocked hillside catchwater drains and weep holes in masonry retaining walls.",
                    "Conduct visual inspections for new tension cracks, tilted trees, or muddy spring seepage.",
                    "Pre-position earth-moving equipment near critical ghat/ridge road corridors."
                ],
                "source_reference": "NDMA Landslide Risk Management & Slope Monitoring Guidelines"
            },
            {
                "id": "PREP-LND-02",
                "disaster_type": "Landslide",
                "min_risk_tier": "Elevated",
                "category": "Evacuation & Access",
                "priority": "Critical",
                "title": "Identify Safe Ridge Assembly Points and Alternate Supply Corridors",
                "description": "Plan temporary relocation away from toe-slopes and debris-flow gullies during multi-day saturation spells.",
                "trigger_conditions": ["steep_terrain", "high_housing_vulnerability", "high_rainfall_accumulation"],
                "action_steps": [
                    "Mark high-risk toe-slope structures and seasonal gully crossings for precautionary night relocation.",
                    "Stockpile 7-day food, medical supplies, and fuel in hill stations prone to road isolation.",
                    "Establish community spotter protocols to monitor rainfall thresholds and alert local authorities."
                ],
                "source_reference": "UNDRR Mountain Community Slope Hazard Readiness Reference"
            },
            {
                "id": "PREP-DATA-01",
                "disaster_type": "General",
                "min_risk_tier": "Low",
                "category": "Data & Monitoring",
                "priority": "High",
                "title": "Bridge Environmental Sensor Gaps and Verify Official Warning Channels",
                "description": "Where historical or weather station coverage is incomplete, pair local manual observations with official meteorological bulletins.",
                "trigger_conditions": ["incomplete_data"],
                "action_steps": [
                    "Restore or supplement missing rain-gauge, barometric, and soil-moisture sensors.",
                    "Maintain manual community rain-gauge logs and river staff-gauge readings during outages.",
                    "Subscribe directly to official national meteorological service (e.g., IMD/NOAA/local EOC) advisories before operational decisions."
                ],
                "source_reference": "WMO Multi-Hazard Early Warning Systems (MHEWS) Checklist"
            },
        ],
    }


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)

    # 1. Build daily date range
    all_dates: list[date] = []
    cur = START_DATE
    while cur <= END_DATE:
        all_dates.append(cur)
        cur += timedelta(days=1)

    # 2. Generate baseline weather for all locations and dates
    weather_by_loc_date: dict[tuple[str, date], dict] = {}
    for loc in LOCATIONS:
        for d in all_dates:
            base = seasonal_baseline(loc, d, rng)
            weather_by_loc_date[(loc["location_id"], d)] = {
                "date": d.isoformat(),
                "location_id": loc["location_id"],
                **base,
            }

    # 3. Inject historical event precursor signatures
    apply_event_signatures(weather_by_loc_date, rng)

    # 4. Compute soil moisture and river level sequentially
    all_weather_rows: list[dict] = []
    obs_counter = 1
    for loc in LOCATIONS:
        compute_soil_and_river(loc, all_dates, weather_by_loc_date, rng)
        loc_rows = apply_coverage_gaps(loc, all_dates, weather_by_loc_date, rng)
        for r in loc_rows:
            r_out = {
                "observation_id": f"OBS-{obs_counter:05d}",
                "date": r["date"],
                "location_id": r["location_id"],
                "rainfall_mm": r["rainfall_mm"],
                "wind_speed_kmh": r["wind_speed_kmh"],
                "wind_gust_kmh": r["wind_gust_kmh"],
                "pressure_hpa": r["pressure_hpa"],
                "temperature_c": r["temperature_c"],
                "humidity_pct": r["humidity_pct"],
                "soil_moisture_pct": r["soil_moisture_pct"],
                "river_level_m": r["river_level_m"],
            }
            all_weather_rows.append(r_out)
            obs_counter += 1

    # 5. Write data/locations.csv
    loc_fields = [
        "location_id",
        "location_name",
        "region",
        "terrain_type",
        "latitude",
        "longitude",
        "elevation_m",
        "coastal_distance_km",
        "population_density_per_km2",
        "floodplain_exposure_index",
        "drainage_capacity_index",
        "housing_vulnerability_index",
        "shelter_capacity_per_1000",
        "vulnerable_population_pct",
        "monitoring_status",
    ]
    with (DATA_DIR / "locations.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=loc_fields)
        writer.writeheader()
        writer.writerows(LOCATIONS)

    # 6. Write data/weather_observations.csv
    weather_fields = [
        "observation_id",
        "date",
        "location_id",
        "rainfall_mm",
        "wind_speed_kmh",
        "wind_gust_kmh",
        "pressure_hpa",
        "temperature_c",
        "humidity_pct",
        "soil_moisture_pct",
        "river_level_m",
    ]
    with (DATA_DIR / "weather_observations.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=weather_fields)
        writer.writeheader()
        writer.writerows(all_weather_rows)

    # 7. Write data/historical_events.csv
    event_fields = [
        "event_id",
        "date",
        "location_id",
        "event_type",
        "severity_level",
        "severity_score",
        "affected_population",
        "economic_impact_usd_thousands",
        "duration_days",
        "primary_trigger",
        "notes",
    ]
    event_rows = []
    for idx, evt in enumerate(sorted(RAW_EVENTS, key=lambda x: x[1]), start=1):
        event_rows.append(
            {
                "event_id": f"EVT-{idx:03d}",
                "date": evt[1],
                "location_id": evt[0],
                "event_type": evt[2],
                "severity_level": evt[3],
                "severity_score": evt[4],
                "affected_population": evt[5],
                "economic_impact_usd_thousands": evt[6],
                "duration_days": evt[7],
                "primary_trigger": evt[8],
                "notes": evt[9],
            }
        )
    with (DATA_DIR / "historical_events.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=event_fields)
        writer.writeheader()
        writer.writerows(event_rows)

    # 8. Write data/preparedness_guidance.json
    with (DATA_DIR / "preparedness_guidance.json").open("w", encoding="utf-8") as f:
        json.dump(build_preparedness_guidance(), f, indent=2)

    print(f"Generated {len(LOCATIONS)} locations, {len(all_weather_rows)} weather observations, {len(event_rows)} historical events.")


if __name__ == "__main__":
    main()
