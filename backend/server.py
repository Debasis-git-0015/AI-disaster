"""FastAPI + Uvicorn backend for AI Disaster Risk, Ollama Chat, and Live Official Weather."""

from __future__ import annotations

import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.ai_engine import EPISTEMIC_NOTICE, DisasterRiskAIEngine
from backend.data_loader import DISASTER_TYPES, DisasterDataset
from backend.features import SCENARIOS
from backend.ollama_client import OllamaService
from backend.weather_live import OFFICIAL_PORTALS, LiveWeatherService

ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIST_DIR = ROOT / "frontend" / "dist"


class AnalyzeRequest(BaseModel):
    location_id: str = Field(..., description="Location ID, e.g. LOC-01")
    disaster_type: str = Field(..., description="Disaster type: Flood, Cyclone, Heatwave, or Landslide")
    target_date: str | None = Field(default=None, description="ISO date YYYY-MM-DD")
    scenario_id: str = Field(default="historical_observed")
    overrides: dict[str, float] | None = Field(default=None)


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1)
    location_id: str = Field(default="LOC-01")
    disaster_type: str = Field(default="Flood")
    target_date: str | None = Field(default=None)
    scenario_id: str = Field(default="historical_observed")
    overrides: dict[str, float] | None = Field(default=None)
    history: list[dict[str, str]] | None = Field(default=None)
    ollama_model: str | None = Field(default=None)


def create_app(warm_caches: bool = True) -> FastAPI:
    dataset = DisasterDataset()
    ollama = OllamaService()
    live_weather = LiveWeatherService(ttl_seconds=300)
    engine = DisasterRiskAIEngine(dataset, ollama=ollama)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if warm_caches:
            engine.get_portfolio_overview()
            engine.evaluate_all_historical_events()
        yield

    app = FastAPI(
        title="AegisPulse — AI Disaster Risk & Preparedness Intelligence",
        version="3.0.0",
        lifespan=lifespan,
    )
    app.state.dataset = dataset
    app.state.engine = engine
    app.state.ollama = ollama
    app.state.live_weather = live_weather

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        ol = ollama.status()
        return {
            "status": "ok",
            "stack": "FastAPI + scikit-learn + pandas + numpy + SQLite + Ollama + Open-Meteo",
            "sqlite_db": str(dataset.db.db_path.name),
            "ollama": ol,
            "locations": len(dataset.locations),
            "weather_observations": int(len(dataset.weather_df)),
            "historical_events": len(dataset.events),
        }

    @app.get("/api/metadata")
    def metadata() -> dict[str, Any]:
        ol = ollama.status()
        if ol["available"]:
            ai_provider = f"Ollama ({ol['model']}) + scikit-learn"
        elif os.environ.get("GEMINI_API_KEY", "").strip():
            ai_provider = "Gemini + scikit-learn"
        elif os.environ.get("OPENAI_API_KEY", "").strip():
            ai_provider = "OpenAI + scikit-learn"
        else:
            ai_provider = "scikit-learn ML + Grounded Explainer"

        locations_out = []
        for lid in sorted(dataset.locations.keys()):
            loc = dataset.locations[lid].to_dict()
            loc["coverage"] = dataset.location_coverage_summary(lid)
            loc["historical_event_count"] = len(dataset.events_by_loc.get(lid, []))
            locations_out.append(loc)

        return {
            "locations": locations_out,
            "disaster_types": list(DISASTER_TYPES),
            "scenarios": list(SCENARIOS.values()),
            "date_bounds": {
                "min_date": dataset.min_date.isoformat() if dataset.min_date else None,
                "max_date": dataset.max_date.isoformat() if dataset.max_date else None,
            },
            "dataset_counts": {
                "locations": len(dataset.locations),
                "weather_observations": int(len(dataset.weather_df)),
                "historical_events": len(dataset.events),
            },
            "ollama": ol,
            "trained_models": engine.get_model_summary(),
            "official_weather_portals": OFFICIAL_PORTALS,
            "ai_mode": ai_provider,
            "epistemic_notice": EPISTEMIC_NOTICE,
        }

    @app.post("/api/analyze")
    def analyze(req: AnalyzeRequest) -> dict[str, Any]:
        try:
            return engine.analyze(
                location_id=req.location_id,
                disaster_type=req.disaster_type,
                target_date_str=req.target_date,
                scenario_id=req.scenario_id,
                overrides=req.overrides,
                persist_log=True,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Analysis failed: {exc}") from exc

    @app.get("/api/weather/live/{location_id}")
    def get_live_weather(location_id: str) -> dict[str, Any]:
        if location_id not in dataset.locations:
            raise HTTPException(status_code=404, detail=f"Unknown location_id: {location_id}")
        loc = dataset.locations[location_id]
        return live_weather.get_live_weather(loc.location_id, loc.latitude, loc.longitude)

    @app.get("/api/ollama/status")
    def ollama_status(refresh: bool = True) -> dict[str, Any]:
        return ollama.status(force_refresh=refresh)

    @app.post("/api/chat")
    def chat(req: ChatRequest) -> dict[str, Any]:
        if req.location_id not in dataset.locations:
            raise HTTPException(status_code=400, detail=f"Unknown location_id: {req.location_id}")
        loc = dataset.locations[req.location_id]
        try:
            ctx = engine.analyze(
                location_id=req.location_id,
                disaster_type=req.disaster_type,
                target_date_str=req.target_date,
                scenario_id=req.scenario_id,
                overrides=req.overrides,
                persist_log=False,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        ctx["live_weather"] = live_weather.get_live_weather(
            loc.location_id, loc.latitude, loc.longitude
        )
        return ollama.chat(
            req.message,
            ctx,
            history=req.history,
            model_override=req.ollama_model,
        )

    @app.get("/api/history")
    def analysis_history(limit: int = 12) -> dict[str, Any]:
        return {"runs": dataset.db.get_recent_analysis_runs(limit=limit)}

    @app.get("/api/overview")
    def overview() -> dict[str, Any]:
        return engine.get_portfolio_overview()

    @app.get("/api/backtest")
    def backtest() -> dict[str, Any]:
        return engine.evaluate_all_historical_events()

    assets_dir = FRONTEND_DIST_DIR / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        if FRONTEND_DIST_DIR.exists():
            candidate = FRONTEND_DIST_DIR / full_path
            if full_path and candidate.is_file():
                return FileResponse(candidate)
            index_file = FRONTEND_DIST_DIR / "index.html"
            if index_file.exists():
                return FileResponse(index_file)
        return JSONResponse(
            {"message": "Frontend bundle not built yet. Run 'npm run build' inside frontend/."},
            status_code=200,
        )

    return app


app = create_app(warm_caches=True)


def main() -> None:
    port = int(os.environ.get("PORT", "8050"))
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="info")


if __name__ == "__main__":
    main()
