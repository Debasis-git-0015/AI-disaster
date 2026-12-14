"""SQLite + pandas data loading and coverage inspection utilities."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import pandas as pd

from backend.database import DATA_DIR, DisasterDatabase

DISASTER_TYPES = ("Flood", "Cyclone", "Landslide")


def _opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    return float(val)


@dataclass(frozen=True)
class LocationRecord:
    location_id: str
    location_name: str
    region: str
    terrain_type: str
    latitude: float
    longitude: float
    elevation_m: float
    coastal_distance_km: float
    population_density_per_km2: float
    floodplain_exposure_index: float
    drainage_capacity_index: float | None
    housing_vulnerability_index: float
    shelter_capacity_per_1000: float | None
    vulnerable_population_pct: float
    monitoring_status: str

    def missing_attributes(self) -> list[str]:
        missing = []
        if self.drainage_capacity_index is None:
            missing.append("drainage_capacity_index")
        if self.shelter_capacity_per_1000 is None:
            missing.append("shelter_capacity_per_1000")
        return missing

    def to_dict(self) -> dict[str, Any]:
        return {
            "location_id": self.location_id,
            "location_name": self.location_name,
            "region": self.region,
            "terrain_type": self.terrain_type,
            "latitude": self.latitude,
            "longitude": self.longitude,
            "elevation_m": self.elevation_m,
            "coastal_distance_km": self.coastal_distance_km,
            "population_density_per_km2": self.population_density_per_km2,
            "floodplain_exposure_index": self.floodplain_exposure_index,
            "drainage_capacity_index": self.drainage_capacity_index,
            "housing_vulnerability_index": self.housing_vulnerability_index,
            "shelter_capacity_per_1000": self.shelter_capacity_per_1000,
            "vulnerable_population_pct": self.vulnerable_population_pct,
            "monitoring_status": self.monitoring_status,
            "missing_attributes": self.missing_attributes(),
        }


@dataclass(frozen=True)
class WeatherObservation:
    observation_id: str
    obs_date: date
    location_id: str
    rainfall_mm: float | None
    wind_speed_kmh: float | None
    wind_gust_kmh: float | None
    pressure_hpa: float | None
    temperature_c: float | None
    humidity_pct: float | None
    soil_moisture_pct: float | None
    river_level_m: float | None


@dataclass(frozen=True)
class HistoricalEvent:
    event_id: str
    event_date: date
    location_id: str
    event_type: str
    severity_level: str
    severity_score: float
    affected_population: int
    economic_impact_usd_thousands: float
    duration_days: int
    primary_trigger: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "date": self.event_date.isoformat(),
            "location_id": self.location_id,
            "event_type": self.event_type,
            "severity_level": self.severity_level,
            "severity_score": self.severity_score,
            "affected_population": self.affected_population,
            "economic_impact_usd_thousands": self.economic_impact_usd_thousands,
            "duration_days": self.duration_days,
            "primary_trigger": self.primary_trigger,
            "notes": self.notes,
        }


class DisasterDataset:
    """Ingests CSVs into SQLite and loads indexed pandas DataFrames & dataclasses."""

    def __init__(self, data_dir: Path | None = None, db_path: Path | None = None) -> None:
        self.data_dir = data_dir or DATA_DIR
        self.db = DisasterDatabase(db_path=db_path, data_dir=self.data_dir)
        self.db.sync_from_csvs(force=False)

        self.locations_df: pd.DataFrame = pd.DataFrame()
        self.weather_df: pd.DataFrame = pd.DataFrame()
        self.events_df: pd.DataFrame = pd.DataFrame()

        self.locations: dict[str, LocationRecord] = {}
        self.weather_by_loc_date: dict[tuple[str, date], WeatherObservation] = {}
        self.weather_by_loc: dict[str, list[WeatherObservation]] = defaultdict(list)
        self.events: list[HistoricalEvent] = []
        self.events_by_loc: dict[str, list[HistoricalEvent]] = defaultdict(list)
        self.guidance: dict[str, Any] = {}
        self.min_date: date | None = None
        self.max_date: date | None = None
        self._load_from_sqlite()

    def _load_from_sqlite(self) -> None:
        with self.db.connect() as conn:
            self.locations_df = pd.read_sql_query("SELECT * FROM locations ORDER BY location_id", conn)
            self.weather_df = pd.read_sql_query(
                "SELECT * FROM weather_observations ORDER BY location_id, date", conn
            )
            self.events_df = pd.read_sql_query("SELECT * FROM historical_events ORDER BY date", conn)
            row = conn.execute(
                "SELECT value_json FROM guidance_metadata WHERE key = 'preparedness_guidance'"
            ).fetchone()
            self.guidance = json.loads(row[0]) if row else {}

        for rec in self.locations_df.to_dict(orient="records"):
            loc = LocationRecord(
                location_id=str(rec["location_id"]),
                location_name=str(rec["location_name"]),
                region=str(rec["region"]),
                terrain_type=str(rec["terrain_type"]),
                latitude=float(rec["latitude"]),
                longitude=float(rec["longitude"]),
                elevation_m=float(rec["elevation_m"]),
                coastal_distance_km=float(rec["coastal_distance_km"]),
                population_density_per_km2=float(rec["population_density_per_km2"]),
                floodplain_exposure_index=float(rec["floodplain_exposure_index"]),
                drainage_capacity_index=_opt_float(rec["drainage_capacity_index"]),
                housing_vulnerability_index=float(rec["housing_vulnerability_index"]),
                shelter_capacity_per_1000=_opt_float(rec["shelter_capacity_per_1000"]),
                vulnerable_population_pct=float(rec["vulnerable_population_pct"]),
                monitoring_status=str(rec["monitoring_status"]),
            )
            self.locations[loc.location_id] = loc

        for rec in self.weather_df.to_dict(orient="records"):
            d = date.fromisoformat(str(rec["date"]))
            obs = WeatherObservation(
                observation_id=str(rec["observation_id"]),
                obs_date=d,
                location_id=str(rec["location_id"]),
                rainfall_mm=_opt_float(rec["rainfall_mm"]),
                wind_speed_kmh=_opt_float(rec["wind_speed_kmh"]),
                wind_gust_kmh=_opt_float(rec["wind_gust_kmh"]),
                pressure_hpa=_opt_float(rec["pressure_hpa"]),
                temperature_c=_opt_float(rec["temperature_c"]),
                humidity_pct=_opt_float(rec["humidity_pct"]),
                soil_moisture_pct=_opt_float(rec["soil_moisture_pct"]),
                river_level_m=_opt_float(rec["river_level_m"]),
            )
            self.weather_by_loc_date[(obs.location_id, d)] = obs
            self.weather_by_loc[obs.location_id].append(obs)
            if self.min_date is None or d < self.min_date:
                self.min_date = d
            if self.max_date is None or d > self.max_date:
                self.max_date = d

        for rec in self.events_df.to_dict(orient="records"):
            evt = HistoricalEvent(
                event_id=str(rec["event_id"]),
                event_date=date.fromisoformat(str(rec["date"])),
                location_id=str(rec["location_id"]),
                event_type=str(rec["event_type"]),
                severity_level=str(rec["severity_level"]),
                severity_score=float(rec["severity_score"]),
                affected_population=int(rec["affected_population"]),
                economic_impact_usd_thousands=float(rec["economic_impact_usd_thousands"]),
                duration_days=int(rec["duration_days"]),
                primary_trigger=str(rec["primary_trigger"]),
                notes=str(rec["notes"]),
            )
            self.events.append(evt)
            self.events_by_loc[evt.location_id].append(evt)

    def location_coverage_summary(self, location_id: str) -> dict[str, Any]:
        """Compute station and sensor completeness using pandas."""
        loc = self.locations[location_id]
        loc_df = self.weather_df[self.weather_df["location_id"] == location_id]
        total_span_days = ((self.max_date - self.min_date).days + 1) if (self.min_date and self.max_date) else 0
        observed_days = int(len(loc_df))
        date_coverage_pct = (observed_days / total_span_days * 100.0) if total_span_days else 0.0

        sensor_fields = (
            "rainfall_mm",
            "wind_speed_kmh",
            "wind_gust_kmh",
            "pressure_hpa",
            "temperature_c",
            "humidity_pct",
            "soil_moisture_pct",
            "river_level_m",
        )
        sensor_completeness: dict[str, float] = {}
        for fld in sensor_fields:
            if observed_days == 0:
                sensor_completeness[fld] = 0.0
            else:
                present = int(loc_df[fld].notna().sum())
                sensor_completeness[fld] = round(present / observed_days * 100.0, 1)

        return {
            "location_id": location_id,
            "monitoring_status": loc.monitoring_status,
            "observed_days": observed_days,
            "total_span_days": total_span_days,
            "date_coverage_pct": round(date_coverage_pct, 1),
            "missing_location_attributes": loc.missing_attributes(),
            "sensor_completeness_pct": sensor_completeness,
        }
