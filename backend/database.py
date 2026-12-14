"""SQLite database ingestion, synchronization, and analysis history persistence."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DEFAULT_DB_PATH = DATA_DIR / "disaster_intel.db"


class DisasterDatabase:
    """Manages SQLite storage for CSV datasets, preparedness guidance, and analysis logs."""

    def __init__(self, db_path: Path | None = None, data_dir: Path | None = None) -> None:
        self.data_dir = data_dir or DATA_DIR
        self.db_path = db_path or (self.data_dir / "disaster_intel.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS locations (
                    location_id TEXT PRIMARY KEY,
                    location_name TEXT NOT NULL,
                    region TEXT NOT NULL,
                    terrain_type TEXT NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    elevation_m REAL NOT NULL,
                    coastal_distance_km REAL NOT NULL,
                    population_density_per_km2 REAL NOT NULL,
                    floodplain_exposure_index REAL NOT NULL,
                    drainage_capacity_index REAL,
                    housing_vulnerability_index REAL NOT NULL,
                    shelter_capacity_per_1000 REAL,
                    vulnerable_population_pct REAL NOT NULL,
                    monitoring_status TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS weather_observations (
                    observation_id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    location_id TEXT NOT NULL,
                    rainfall_mm REAL,
                    wind_speed_kmh REAL,
                    wind_gust_kmh REAL,
                    pressure_hpa REAL,
                    temperature_c REAL,
                    humidity_pct REAL,
                    soil_moisture_pct REAL,
                    river_level_m REAL,
                    FOREIGN KEY (location_id) REFERENCES locations(location_id)
                );

                CREATE INDEX IF NOT EXISTS idx_weather_loc_date
                ON weather_observations(location_id, date);

                CREATE TABLE IF NOT EXISTS historical_events (
                    event_id TEXT PRIMARY KEY,
                    date TEXT NOT NULL,
                    location_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    severity_level TEXT NOT NULL,
                    severity_score REAL NOT NULL,
                    affected_population INTEGER NOT NULL,
                    economic_impact_usd_thousands REAL NOT NULL,
                    duration_days INTEGER NOT NULL,
                    primary_trigger TEXT NOT NULL,
                    notes TEXT NOT NULL,
                    FOREIGN KEY (location_id) REFERENCES locations(location_id)
                );

                CREATE INDEX IF NOT EXISTS idx_events_loc_type
                ON historical_events(location_id, event_type);

                CREATE TABLE IF NOT EXISTS guidance_metadata (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS analysis_runs (
                    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    location_id TEXT NOT NULL,
                    location_name TEXT NOT NULL,
                    disaster_type TEXT NOT NULL,
                    target_date TEXT NOT NULL,
                    scenario_id TEXT NOT NULL,
                    composite_risk_score REAL NOT NULL,
                    risk_tier TEXT NOT NULL,
                    ml_probability_pct REAL NOT NULL,
                    confidence_level TEXT NOT NULL
                );
                """
            )

    def sync_from_csvs(self, force: bool = False) -> None:
        """Load the 3 CSV files, India_Floods_Inventory.csv, and guidance into SQLite if changed or empty."""
        import pandas as pd  # Lazy import after package setup

        loc_df = pd.read_csv(self.data_dir / "locations.csv")
        weather_df = pd.read_csv(self.data_dir / "weather_observations.csv")
        events_df = pd.read_csv(self.data_dir / "historical_events.csv")

        with self.connect() as conn:
            loc_count = conn.execute("SELECT COUNT(*) FROM locations").fetchone()[0]
            obs_count = conn.execute("SELECT COUNT(*) FROM weather_observations").fetchone()[0]
            evt_count = conn.execute("SELECT COUNT(*) FROM historical_events").fetchone()[0]
            if (
                not force
                and loc_count == len(loc_df)
                and obs_count == len(weather_df)
                and evt_count == len(events_df)
            ):
                return

            conn.execute("DELETE FROM historical_events")
            conn.execute("DELETE FROM weather_observations")
            conn.execute("DELETE FROM locations")

            events_df["primary_trigger"] = events_df["primary_trigger"].fillna("Monsoonal heavy rainfall")
            events_df["notes"] = events_df["notes"].fillna("Historical record")
            loc_df.to_sql("locations", conn, if_exists="append", index=False)
            weather_df.to_sql("weather_observations", conn, if_exists="append", index=False)
            events_df.to_sql("historical_events", conn, if_exists="append", index=False)

            raw_inv = self.data_dir.parent / "India_Floods_Inventory.csv"
            if raw_inv.exists():
                raw_df = pd.read_csv(raw_inv)
                raw_df.to_sql("raw_india_floods", conn, if_exists="replace", index=False)

            with (self.data_dir / "preparedness_guidance.json").open("r", encoding="utf-8") as f:
                guidance_data = json.load(f)
            conn.execute(
                "INSERT OR REPLACE INTO guidance_metadata (key, value_json) VALUES (?, ?)",
                ("preparedness_guidance", json.dumps(guidance_data)),
            )

    def log_analysis_run(
        self,
        location_id: str,
        location_name: str,
        disaster_type: str,
        target_date: str,
        scenario_id: str,
        composite_risk_score: float,
        risk_tier: str,
        ml_probability_pct: float,
        confidence_level: str,
    ) -> int:
        now_iso = datetime.now(timezone.utc).isoformat()
        with self.connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO analysis_runs (
                    created_at, location_id, location_name, disaster_type, target_date,
                    scenario_id, composite_risk_score, risk_tier, ml_probability_pct, confidence_level
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now_iso,
                    location_id,
                    location_name,
                    disaster_type,
                    target_date,
                    scenario_id,
                    composite_risk_score,
                    risk_tier,
                    ml_probability_pct,
                    confidence_level,
                ),
            )
            return int(cur.lastrowid)

    def get_recent_analysis_runs(self, limit: int = 15) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT run_id, created_at, location_id, location_name, disaster_type,
                       target_date, scenario_id, composite_risk_score, risk_tier,
                       ml_probability_pct, confidence_level
                FROM analysis_runs
                ORDER BY run_id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]
