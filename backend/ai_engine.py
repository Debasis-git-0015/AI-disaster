"""scikit-learn ML Risk Engine, Explainability, Uncertainty Handling, and Preparedness Planner."""

from __future__ import annotations

import inspect
import os
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import httpx
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from backend.data_loader import DISASTER_TYPES, DisasterDataset, LocationRecord
from backend.features import (
    FEATURE_LABELS,
    FEATURE_NAMES,
    SCENARIOS,
    ExtractedFeatures,
    extract_window_features,
)
from backend.ollama_client import OllamaService

TIER_ORDER = {"Low": 0, "Moderate": 1, "Elevated": 2, "High": 3}

EPISTEMIC_NOTICE = {
    "classification": "Historical Pattern & Environmental Indicator Analysis (Planning Support)",
    "is_realtime_forecast": False,
    "is_official_warning": False,
    "summary": (
        "This assessment analyzes historical disaster records, recorded environmental observations, "
        "and geographic vulnerability attributes. It highlights statistical risk patterns and preparedness priorities "
        "but is NOT a validated real-time meteorological forecast, nowcast, or official emergency warning."
    ),
    "recommended_verification": (
        "Always consult official national/regional meteorological agencies and local civil-defense authorities "
        "for live weather forecasts, advisories, and evacuation orders."
    ),
}


def _risk_tier(score: float) -> str:
    if score >= 75.0:
        return "High"
    if score >= 50.0:
        return "Elevated"
    if score >= 25.0:
        return "Moderate"
    return "Low"


@dataclass
class TrainingSample:
    location_id: str
    sample_date: date
    event_id: str | None
    label: int
    vector: np.ndarray
    weight: float = 1.0


class SklearnLogisticRiskModel:
    """scikit-learn Pipeline (StandardScaler + balanced L2 LogisticRegression) with additive attribution."""

    def __init__(self, feature_names: tuple[str, ...], c_reg: float = 0.75) -> None:
        self.feature_names = feature_names
        lr_params = inspect.signature(LogisticRegression.__init__).parameters
        reg_kwargs = {"alpha": 1.0 / c_reg} if "alpha" in lr_params else {"C": c_reg}
        self.pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=500,
                        random_state=42,
                        **reg_kwargs,
                    ),
                ),
            ]
        )

    def fit(self, samples: list[TrainingSample]) -> None:
        if not samples:
            return
        X = np.vstack([s.vector for s in samples])
        y = np.array([s.label for s in samples], dtype=np.int32)
        sw = np.array([s.weight for s in samples], dtype=np.float64)
        self.pipeline.fit(X, y, clf__sample_weight=sw)

    def predict_with_attributions(self, vector: np.ndarray) -> tuple[float, list[dict[str, Any]]]:
        """Return probability and exact additive log-odds feature contributions from scikit-learn weights."""
        X = vector.reshape(1, -1)
        prob = float(self.pipeline.predict_proba(X)[0, 1])

        scaler: StandardScaler = self.pipeline.named_steps["scaler"]
        clf: LogisticRegression = self.pipeline.named_steps["clf"]
        z_vals = scaler.transform(X)[0]
        weights = clf.coef_[0]
        contribs = weights * z_vals

        abs_total = float(np.sum(np.abs(contribs))) or 1.0
        attributions = []
        for j, name in enumerate(self.feature_names):
            c = float(contribs[j])
            attributions.append(
                {
                    "feature": name,
                    "label": FEATURE_LABELS[name],
                    "raw_value": round(float(vector[j]), 3),
                    "z_score": round(float(z_vals[j]), 2),
                    "log_odds_contribution": round(c, 3),
                    "share_pct": round(abs(c) / abs_total * 100.0, 1),
                    "direction": "increases_risk" if c >= 0 else "reduces_risk",
                }
            )
        attributions.sort(key=lambda a: abs(a["log_odds_contribution"]), reverse=True)
        return prob, attributions


class DisasterRiskAIEngine:
    """End-to-end scikit-learn Risk Analysis, Explainability, Backtesting, and Preparedness Engine."""

    def __init__(self, dataset: DisasterDataset, ollama: OllamaService | None = None) -> None:
        self.dataset = dataset
        self.ollama = ollama or OllamaService()
        self.model_cache_path = Path(dataset.data_dir) / "trained_models.joblib"
        self.river_baselines: dict[str, float | None] = {}
        for lid in dataset.locations:
            vals = [
                o.river_level_m
                for o in dataset.weather_by_loc.get(lid, [])
                if o.river_level_m is not None
            ]
            self.river_baselines[lid] = float(np.median(vals)) if vals else None

        self.models: dict[str, SklearnLogisticRiskModel] = {}
        self.training_samples_by_type: dict[str, list[TrainingSample]] = {}
        self._backtest_cache: dict[str, Any] | None = None
        self._overview_cache: dict[str, Any] | None = None
        self._load_or_train_models()

    def _applicable_events(self, disaster_type: str | None = None) -> list:
        min_d = self.dataset.min_date
        max_d = self.dataset.max_date
        out = []
        for e in self.dataset.events:
            if disaster_type is not None and e.event_type != disaster_type:
                continue
            if min_d and max_d and not (min_d <= e.event_date <= max_d):
                continue
            out.append(e)
        return out

    def _build_training_samples(self, disaster_type: str) -> list[TrainingSample]:
        events_of_type = self._applicable_events(disaster_type)
        event_dates_by_loc: dict[str, list[date]] = defaultdict(list)
        for e in events_of_type:
            event_dates_by_loc[e.location_id].append(e.event_date)

        samples: list[TrainingSample] = []
        for e in events_of_type:
            feat = extract_window_features(
                self.dataset,
                e.location_id,
                e.event_date,
                river_baselines=self.river_baselines,
            )
            samples.append(
                TrainingSample(
                    location_id=e.location_id,
                    sample_date=e.event_date,
                    event_id=e.event_id,
                    label=1,
                    vector=feat.to_vector(),
                    weight=1.0 + 0.05 * e.severity_score,
                )
            )

        rng = random.Random(101 + len(disaster_type))
        for lid, obs_list in sorted(self.dataset.weather_by_loc.items()):
            if len(obs_list) < 10:
                continue
            candidate_dates = [o.obs_date for o in obs_list[7::18]]
            rng.shuffle(candidate_dates)
            selected = 0
            for d in candidate_dates:
                near_event = any(abs((d - ed).days) <= 8 for ed in event_dates_by_loc[lid])
                if near_event:
                    continue
                feat = extract_window_features(
                    self.dataset,
                    lid,
                    d,
                    river_baselines=self.river_baselines,
                )
                samples.append(
                    TrainingSample(
                        location_id=lid,
                        sample_date=d,
                        event_id=None,
                        label=0,
                        vector=feat.to_vector(),
                        weight=1.0,
                    )
                )
                selected += 1
                if selected >= 65:
                    break
        return samples

    def _load_or_train_models(self) -> None:
        sig = (
            "v2",
            tuple(DISASTER_TYPES),
            len(self.dataset.locations),
            len(self.dataset.weather_df),
            len(self.dataset.events),
        )
        if self.model_cache_path.exists():
            try:
                bundle = joblib.load(self.model_cache_path)
                if bundle.get("signature") == sig:
                    self.models = bundle["models"]
                    self.training_samples_by_type = bundle["samples"]
                    return
            except Exception:
                pass

        for dtype in DISASTER_TYPES:
            samples = self._build_training_samples(dtype)
            self.training_samples_by_type[dtype] = samples
            model = SklearnLogisticRiskModel(FEATURE_NAMES, c_reg=0.75)
            model.fit(samples)
            self.models[dtype] = model

        try:
            joblib.dump(
                {"signature": sig, "models": self.models, "samples": self.training_samples_by_type},
                self.model_cache_path,
            )
        except Exception:
            pass

    def get_model_summary(self) -> dict[str, Any]:
        """Return metadata about the persisted scikit-learn models."""
        summary = {}
        for dtype, model in self.models.items():
            clf: LogisticRegression = model.pipeline.named_steps["clf"]
            weights = clf.coef_[0]
            top_idx = np.argsort(np.abs(weights))[::-1][:3]
            samples = self.training_samples_by_type.get(dtype, [])
            summary[dtype] = {
                "algorithm": "StandardScaler + Balanced L2 LogisticRegression",
                "training_samples": len(samples),
                "positive_events": sum(1 for s in samples if s.label == 1),
                "top_learned_features": [
                    {"feature": FEATURE_LABELS[FEATURE_NAMES[i]], "weight": round(float(weights[i]), 3)}
                    for i in top_idx
                ],
            }
        return {
            "artifact_path": str(self.model_cache_path.name),
            "persisted": self.model_cache_path.exists(),
            "models": summary,
        }

    def _geographic_plausibility(self, loc: LocationRecord, disaster_type: str) -> tuple[float, str | None]:
        hist_count = sum(
            1 for e in self.dataset.events_by_loc.get(loc.location_id, []) if e.event_type == disaster_type
        )
        if disaster_type == "Cyclone":
            if loc.coastal_distance_km > 350 and loc.elevation_m > 400:
                return 0.22, (
                    f"{loc.location_name} sits {loc.coastal_distance_km:.0f} km inland at {loc.elevation_m:.0f} m elevation; "
                    "direct cyclonic storm surge is physically implausible, though remnant rain/wind bands remain possible."
                )
            if loc.coastal_distance_km > 250:
                return 0.45, (
                    f"{loc.location_name} is {loc.coastal_distance_km:.0f} km inland, reducing direct cyclonic wind and surge intensity."
                )
        elif disaster_type == "Landslide":
            if loc.terrain_type != "mountain_slope" and loc.elevation_m < 45 and hist_count == 0:
                return 0.20, (
                    f"{loc.location_name} is low-relief {loc.terrain_type.replace('_', ' ')} terrain ({loc.elevation_m:.1f} m elevation) "
                    "with negligible slope-failure susceptibility."
                )
        elif disaster_type == "Heatwave":
            if loc.elevation_m > 1400:
                return 0.35, (
                    f"{loc.location_name} is at high elevation ({loc.elevation_m:.0f} m), moderating extreme surface heatwaves."
                )
        return 1.0, None

    def _historical_recurrence(self, location_id: str, disaster_type: str) -> dict[str, Any]:
        loc_events = [
            e for e in self.dataset.events_by_loc.get(location_id, []) if e.event_type == disaster_type
        ]
        if not loc_events:
            return {
                "count": 0,
                "max_severity_score": 0.0,
                "mean_severity_score": 0.0,
                "recurrence_score": 0.0,
                "events": [],
            }
        max_sev = max(e.severity_score for e in loc_events)
        mean_sev = statistics.mean(e.severity_score for e in loc_events)
        freq_component = min(1.0, len(loc_events) / 35.0)
        sev_component = min(1.0, max_sev / 9.5)
        recurrence_score = round((0.60 * freq_component + 0.40 * sev_component) * 100.0, 1)
        return {
            "count": len(loc_events),
            "max_severity_score": round(max_sev, 1),
            "mean_severity_score": round(mean_sev, 1),
            "recurrence_score": recurrence_score,
            "events": [e.to_dict() for e in sorted(loc_events, key=lambda x: x.event_date, reverse=True)[:12]],
        }

    def _vulnerability_index(self, loc: LocationRecord) -> float:
        drainage = loc.drainage_capacity_index if loc.drainage_capacity_index is not None else 0.45
        shelter = loc.shelter_capacity_per_1000 if loc.shelter_capacity_per_1000 is not None else 24.0
        shelter_deficit = max(0.0, min(1.0, 1.0 - shelter / 45.0))
        vuln = (
            0.32 * loc.housing_vulnerability_index
            + 0.28 * (1.0 - drainage)
            + 0.22 * (loc.vulnerable_population_pct / 35.0)
            + 0.18 * shelter_deficit
        )
        return round(max(0.0, min(100.0, vuln * 100.0)), 1)

    def _assess_uncertainty(
        self,
        loc: LocationRecord,
        disaster_type: str,
        feat: ExtractedFeatures,
        hist_count: int,
        plausibility_note: str | None,
        risk_score: float,
    ) -> dict[str, Any]:
        loc_cov = self.dataset.location_coverage_summary(loc.location_id)
        win_cov = feat.window_coverage["coverage_score_pct"]
        overall_cov = loc_cov["date_coverage_pct"]
        combined_cov = round(0.65 * win_cov + 0.35 * overall_cov, 1)

        flags: list[str] = []
        if feat.window_coverage["days_present_7d"] < 5:
            flags.append(
                f"Only {feat.window_coverage['days_present_7d']}/7 daily weather observations recorded in the analysis window."
            )
        if feat.imputed_fields:
            flags.append(
                f"Missing or sparse measurements imputed conservatively for: {', '.join(feat.imputed_fields[:5])}"
                + ("..." if len(feat.imputed_fields) > 5 else ".")
            )
        if loc.missing_attributes():
            flags.append(
                f"Location profile lacks {', '.join(loc.missing_attributes())}; regional median assumed."
            )
        if hist_count == 0:
            flags.append(
                f"No historical {disaster_type.lower()} events recorded for {loc.location_name} in the inventory; "
                "risk estimate relies on cross-location environmental patterns and terrain similarity."
            )
        if plausibility_note:
            flags.append(plausibility_note)

        if combined_cov >= 82.0 and hist_count >= 1 and len(loc.missing_attributes()) == 0:
            confidence = "High"
        elif combined_cov >= 55.0:
            confidence = "Moderate"
        else:
            confidence = "Low"

        half_width = 6.0 + (100.0 - combined_cov) * 0.22 + (6.0 if hist_count == 0 else 0.0)
        low_bound = round(max(0.0, risk_score - half_width), 1)
        high_bound = round(min(100.0, risk_score + half_width), 1)

        return {
            "confidence_level": confidence,
            "combined_coverage_score_pct": combined_cov,
            "window_coverage": feat.window_coverage,
            "station_coverage": loc_cov,
            "risk_interval": [low_bound, high_bound],
            "uncertainty_flags": flags,
            "is_incomplete_or_uncertain": confidence != "High" or len(flags) > 0,
        }

    def _recommend_preparedness(
        self,
        loc: LocationRecord,
        disaster_type: str,
        risk_tier: str,
        feat: ExtractedFeatures,
        uncertainty: dict[str, Any],
    ) -> list[dict[str, Any]]:
        active_triggers: set[str] = set()
        drainage = loc.drainage_capacity_index if loc.drainage_capacity_index is not None else 0.45
        shelter = loc.shelter_capacity_per_1000 if loc.shelter_capacity_per_1000 is not None else 24.0

        if drainage < 0.45:
            active_triggers.add("low_drainage")
        if shelter < 25.0:
            active_triggers.add("low_shelter_capacity")
        if loc.floodplain_exposure_index >= 0.70:
            active_triggers.add("high_floodplain_exposure")
        if loc.housing_vulnerability_index >= 0.60:
            active_triggers.add("high_housing_vulnerability")
        if loc.vulnerable_population_pct >= 25.0:
            active_triggers.add("high_vulnerable_pop")
        if loc.coastal_distance_km <= 25.0:
            active_triggers.add("coastal_exposure")
        if loc.terrain_type == "mountain_slope" or loc.elevation_m >= 500:
            active_triggers.add("steep_terrain")
        if loc.population_density_per_km2 >= 5000:
            active_triggers.add("high_population_density")

        vals = feat.values
        if vals["rain_7d_sum"] >= 140.0:
            active_triggers.add("high_rainfall_accumulation")
        if vals["wind_max_kmh"] >= 55.0:
            active_triggers.add("high_wind_anomaly")
        if vals["pressure_drop_3d"] >= 8.0 or vals["pressure_min_hpa"] <= 996.0:
            active_triggers.add("pressure_drop_anomaly")
        if vals["temp_max_5d"] >= 39.0:
            active_triggers.add("high_temperature_anomaly")
        if vals["soil_moisture_latest"] >= 75.0:
            active_triggers.add("high_soil_moisture")
        if vals["soil_moisture_latest"] <= 20.0:
            active_triggers.add("low_soil_moisture")
        if vals["river_anomaly_m"] >= 1.2:
            active_triggers.add("high_river_stage")
        if uncertainty["is_incomplete_or_uncertain"]:
            active_triggers.add("incomplete_data")

        current_tier_rank = TIER_ORDER[risk_tier]
        recommendations: list[dict[str, Any]] = []

        for action in self.dataset.guidance.get("actions", []):
            if action["disaster_type"] not in (disaster_type, "General"):
                continue
            min_rank = TIER_ORDER.get(action["min_risk_tier"], 0)
            matched = [t for t in action["trigger_conditions"] if t in active_triggers]

            if action["disaster_type"] == "General":
                if not matched:
                    continue
            else:
                if current_tier_rank < min_rank and not matched:
                    continue

            relevance = len(matched) * 2 + (3 if current_tier_rank >= min_rank else 0)
            why_parts = []
            if current_tier_rank >= min_rank:
                why_parts.append(f"risk tier is {risk_tier}")
            if matched:
                why_parts.append("matched local triggers: " + ", ".join(m.replace("_", " ") for m in matched))

            recommendations.append(
                {
                    **action,
                    "matched_triggers": matched,
                    "relevance_score": relevance,
                    "why_recommended": "; ".join(why_parts) if why_parts else "Standard baseline readiness",
                }
            )

        recommendations.sort(key=lambda r: (r["relevance_score"], r["priority"] == "Critical"), reverse=True)
        return recommendations

    def _synthesize_narrative(
        self,
        loc: LocationRecord,
        disaster_type: str,
        target_date: date,
        scenario_name: str,
        risk_score: float,
        risk_tier: str,
        ml_prob: float,
        top_drivers: list[dict[str, Any]],
        hist_rec: dict[str, Any],
        uncertainty: dict[str, Any],
        recommendations: list[dict[str, Any]],
    ) -> dict[str, Any]:
        top_pos = [d for d in top_drivers if d["direction"] == "increases_risk"][:3]
        driver_phrase = (
            ", ".join(f"{d['label']} ({d['raw_value']})" for d in top_pos)
            if top_pos
            else "mild environmental baseline conditions"
        )
        deterministic_summary = (
            f"For {loc.location_name} ({loc.region}) under '{scenario_name}' ending {target_date.isoformat()}, "
            f"the scikit-learn risk model indicates a {risk_tier} ({risk_score:.1f}/100) {disaster_type.lower()} risk index "
            f"(ML environmental probability: {ml_prob*100:.1f}%, confidence: {uncertainty['confidence_level']}). "
            f"Primary contributing factors: {driver_phrase}. "
            f"Historical context: {hist_rec['count']} recorded {disaster_type.lower()} event(s) in 2023–2025. "
            + (
                f"Data caution: {uncertainty['uncertainty_flags'][0]} "
                if uncertainty["uncertainty_flags"]
                else ""
            )
            + (
                f"Top preparedness focus: {recommendations[0]['title']}."
                if recommendations
                else ""
            )
        )

        ollama_text, ollama_model = self.ollama.generate_briefing(deterministic_summary)
        if ollama_text and ollama_model:
            return {"mode": f"scikit-learn ML + Ollama ({ollama_model})", "narrative": ollama_text}

        gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
        openai_key = os.environ.get("OPENAI_API_KEY", "").strip()

        if gemini_key:
            prompt = (
                "You are a disaster preparedness analyst. Summarize the computed scikit-learn ML risk findings in 3 concise, factual sentences. "
                "Explicitly state any data gaps and clarify this is historical/scenario planning intelligence, not a live official forecast.\n"
                f"Location: {loc.location_name} ({loc.terrain_type}), Disaster: {disaster_type}, Date: {target_date.isoformat()}, "
                f"Scenario: {scenario_name}, Score: {risk_score:.1f}/100 ({risk_tier}), ML Prob: {ml_prob*100:.1f}%, "
                f"Confidence: {uncertainty['confidence_level']}, Drivers: {driver_phrase}, "
                f"Historical Events: {hist_rec['count']}, Flags: {uncertainty['uncertainty_flags']}, "
                f"Top Action: {recommendations[0]['title'] if recommendations else 'Baseline monitoring'}."
            )
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={gemini_key}"
                resp = httpx.post(
                    url,
                    json={"contents": [{"parts": [{"text": prompt}]}]},
                    timeout=8.0,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    if text:
                        return {"mode": "scikit-learn ML + Gemini Generative Briefing", "narrative": text}
            except Exception:
                pass

        if openai_key:
            try:
                resp = httpx.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={"Authorization": f"Bearer {openai_key}"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [
                            {
                                "role": "system",
                                "content": "Summarize computed disaster ML outputs concisely in 3 sentences, citing data gaps and stating it is not a live official forecast.",
                            },
                            {"role": "user", "content": deterministic_summary},
                        ],
                        "max_tokens": 180,
                    },
                    timeout=8.0,
                )
                if resp.status_code == 200:
                    text = resp.json()["choices"][0]["message"]["content"].strip()
                    if text:
                        return {"mode": "scikit-learn ML + OpenAI Generative Briefing", "narrative": text}
            except Exception:
                pass

        return {
            "mode": "scikit-learn LogisticRegression + Log-Odds Explainer",
            "narrative": deterministic_summary,
        }

    def analyze(
        self,
        location_id: str,
        disaster_type: str,
        target_date_str: str | None = None,
        scenario_id: str = "historical_observed",
        overrides: dict[str, float] | None = None,
        model_override: SklearnLogisticRiskModel | None = None,
        persist_log: bool = False,
    ) -> dict[str, Any]:
        if location_id not in self.dataset.locations:
            raise ValueError(f"Unknown location_id: {location_id}")
        if disaster_type not in DISASTER_TYPES:
            raise ValueError(f"Unsupported disaster_type: {disaster_type}. Choose from {DISASTER_TYPES}.")

        loc = self.dataset.locations[location_id]
        if target_date_str:
            target_date = date.fromisoformat(target_date_str)
        else:
            obs_list = self.dataset.weather_by_loc.get(location_id, [])
            target_date = obs_list[-1].obs_date if obs_list else (self.dataset.max_date or date(2025, 12, 31))

        feat = extract_window_features(
            self.dataset,
            location_id,
            target_date,
            scenario_id=scenario_id,
            overrides=overrides,
            river_baselines=self.river_baselines,
        )
        vec = feat.to_vector()

        model = model_override or self.models[disaster_type]
        raw_prob, attributions = model.predict_with_attributions(vec)

        plausibility_mult, plausibility_note = self._geographic_plausibility(loc, disaster_type)
        adj_prob = max(0.0, min(1.0, raw_prob * plausibility_mult))

        hist_rec = self._historical_recurrence(location_id, disaster_type)
        vuln_score = self._vulnerability_index(loc)

        composite_score = round(
            max(0.0, min(100.0, 74.0 * adj_prob + 0.16 * hist_rec["recurrence_score"] + 0.10 * vuln_score)),
            1,
        )
        tier = _risk_tier(composite_score)

        uncertainty = self._assess_uncertainty(
            loc, disaster_type, feat, hist_rec["count"], plausibility_note, composite_score
        )
        recommendations = self._recommend_preparedness(loc, disaster_type, tier, feat, uncertainty)
        scen_info = SCENARIOS.get(scenario_id, SCENARIOS["historical_observed"])
        briefing = self._synthesize_narrative(
            loc,
            disaster_type,
            target_date,
            scen_info["name"],
            composite_score,
            tier,
            adj_prob,
            attributions,
            hist_rec,
            uncertainty,
            recommendations,
        )

        multi_hazard = {}
        for dt in DISASTER_TYPES:
            dt_prob, _ = self.models[dt].predict_with_attributions(vec)
            dt_plaus, _ = self._geographic_plausibility(loc, dt)
            dt_adj = dt_prob * dt_plaus
            dt_hist = self._historical_recurrence(location_id, dt)
            dt_score = round(
                max(0.0, min(100.0, 74.0 * dt_adj + 0.16 * dt_hist["recurrence_score"] + 0.10 * vuln_score)),
                1,
            )
            multi_hazard[dt] = {
                "risk_score": dt_score,
                "risk_tier": _risk_tier(dt_score),
                "ml_probability_pct": round(dt_adj * 100.0, 1),
                "historical_count": dt_hist["count"],
            }

        if persist_log:
            self.dataset.db.log_analysis_run(
                location_id=loc.location_id,
                location_name=loc.location_name,
                disaster_type=disaster_type,
                target_date=target_date.isoformat(),
                scenario_id=scenario_id,
                composite_risk_score=composite_score,
                risk_tier=tier,
                ml_probability_pct=round(adj_prob * 100.0, 1),
                confidence_level=uncertainty["confidence_level"],
            )

        return {
            "location": loc.to_dict(),
            "disaster_type": disaster_type,
            "target_date": target_date.isoformat(),
            "scenario": scen_info,
            "risk_assessment": {
                "composite_risk_score": composite_score,
                "risk_tier": tier,
                "ml_probability_pct": round(adj_prob * 100.0, 1),
                "raw_ml_probability_pct": round(raw_prob * 100.0, 1),
                "geographic_plausibility_factor": plausibility_mult,
                "vulnerability_index": vuln_score,
                "historical_recurrence_score": hist_rec["recurrence_score"],
            },
            "uncertainty": uncertainty,
            "factor_attributions": attributions[:8],
            "all_factor_attributions": attributions,
            "environmental_summary": feat.raw_summary,
            "timeseries_14d": feat.series_14d,
            "historical_evidence": hist_rec,
            "multi_hazard_profile": multi_hazard,
            "preparedness_recommendations": recommendations,
            "guidance_disclaimer": self.dataset.guidance.get("disclaimer", ""),
            "ai_briefing": briefing,
            "epistemic_notice": EPISTEMIC_NOTICE,
        }

    def get_portfolio_overview(self) -> dict[str, Any]:
        if self._overview_cache is not None:
            return self._overview_cache

        max_y = self.dataset.max_date.year if self.dataset.max_date else 2019
        years = (max_y - 2, max_y - 1, max_y)
        months = [(y, m) for y in years for m in range(1, 13)]
        location_summaries: list[dict[str, Any]] = []
        heatmap_rows: list[dict[str, Any]] = []
        elevated_periods: list[dict[str, Any]] = []

        for lid, loc in sorted(self.dataset.locations.items()):
            loc_cov = self.dataset.location_coverage_summary(lid)
            vuln = self._vulnerability_index(loc)
            monthly_cells = []
            max_scores_by_type: dict[str, float] = {dt: 0.0 for dt in DISASTER_TYPES}

            # Precompute plausibility & recurrence once per location & disaster type
            plaus_by_type = {dt: self._geographic_plausibility(loc, dt)[0] for dt in DISASTER_TYPES}
            hist_by_type = {dt: self._historical_recurrence(lid, dt)["recurrence_score"] for dt in DISASTER_TYPES}

            # Gather all probe dates across the 36 months and batch-score with scikit-learn
            month_probe_list: list[tuple[int, int, list[date]]] = []
            all_probe_dates: list[date] = []
            for y, m in months:
                probe_dates = {date(y, m, 10), date(y, m, 20), date(y, m, 28)}
                for e in self.dataset.events_by_loc.get(lid, []):
                    if e.event_date.year == y and e.event_date.month == m:
                        probe_dates.add(e.event_date)
                sorted_pd = sorted(probe_dates)
                month_probe_list.append((y, m, sorted_pd))
                all_probe_dates.extend(sorted_pd)

            X_loc = np.vstack(
                [
                    extract_window_features(
                        self.dataset, lid, pd_date, river_baselines=self.river_baselines
                    ).to_vector()
                    for pd_date in all_probe_dates
                ]
            )
            probs_by_type = {
                dt: self.models[dt].pipeline.predict_proba(X_loc)[:, 1] for dt in DISASTER_TYPES
            }

            idx_cursor = 0
            for y, m, sorted_pd in month_probe_list:
                best_score = 0.0
                best_type = "Flood"
                best_date = date(y, m, 20)
                for pd_date in sorted_pd:
                    for dt in DISASTER_TYPES:
                        prob = float(probs_by_type[dt][idx_cursor])
                        sc = round(
                            max(
                                0.0,
                                min(
                                    100.0,
                                    74.0 * (prob * plaus_by_type[dt])
                                    + 0.16 * hist_by_type[dt]
                                    + 0.10 * vuln,
                                ),
                            ),
                            1,
                        )
                        if sc > max_scores_by_type[dt]:
                            max_scores_by_type[dt] = sc
                        if sc > best_score:
                            best_score = sc
                            best_type = dt
                            best_date = pd_date
                    idx_cursor += 1

                month_label = f"{y}-{m:02d}"
                monthly_cells.append(
                    {
                        "month": month_label,
                        "peak_risk_score": best_score,
                        "peak_disaster_type": best_type,
                        "peak_date": best_date.isoformat(),
                        "risk_tier": _risk_tier(best_score),
                    }
                )
                if best_score >= 60.0:
                    elevated_periods.append(
                        {
                            "location_id": lid,
                            "location_name": loc.location_name,
                            "month": month_label,
                            "peak_date": best_date.isoformat(),
                            "disaster_type": best_type,
                            "risk_score": best_score,
                            "risk_tier": _risk_tier(best_score),
                        }
                    )

            elevated_month_count = sum(1 for c in monthly_cells if c["risk_tier"] in ("Elevated", "High"))
            dominant_type = max(max_scores_by_type.items(), key=lambda kv: kv[1])[0]
            overall_peak = max(max_scores_by_type.values())
            mean_monthly = round(float(np.mean([c["peak_risk_score"] for c in monthly_cells])), 1)
            loc_events = self.dataset.events_by_loc.get(lid, [])

            location_summaries.append(
                {
                    "location_id": lid,
                    "location_name": loc.location_name,
                    "region": loc.region,
                    "terrain_type": loc.terrain_type,
                    "latitude": loc.latitude,
                    "longitude": loc.longitude,
                    "monitoring_status": loc.monitoring_status,
                    "date_coverage_pct": loc_cov["date_coverage_pct"],
                    "missing_attributes": loc.missing_attributes(),
                    "historical_event_count": len(loc_events),
                    "vulnerability_index": vuln,
                    "dominant_hazard": dominant_type,
                    "peak_risk_score": overall_peak,
                    "mean_monthly_risk_score": mean_monthly,
                    "elevated_months_count": elevated_month_count,
                    "scores_by_type": max_scores_by_type,
                }
            )
            heatmap_rows.append(
                {
                    "location_id": lid,
                    "location_name": loc.location_name,
                    "cells": monthly_cells,
                }
            )

        location_summaries.sort(key=lambda r: (r["elevated_months_count"], r["peak_risk_score"]), reverse=True)
        elevated_periods.sort(key=lambda p: p["risk_score"], reverse=True)

        self._overview_cache = {
            "location_rankings": location_summaries,
            "monthly_heatmap": heatmap_rows,
            "top_elevated_periods": elevated_periods[:24],
            "months": [f"{y}-{m:02d}" for y, m in months],
            "epistemic_notice": EPISTEMIC_NOTICE,
        }
        return self._overview_cache

    def evaluate_all_historical_events(self) -> dict[str, Any]:
        """Out-of-sample evaluation across EVERY applicable historical event in the weather span."""
        if self._backtest_cache is not None:
            return self._backtest_cache

        applicable_events = self._applicable_events()
        results: list[dict[str, Any]] = []
        y_true_all: list[int] = []
        y_score_all: list[float] = []
        by_type_stats: dict[str, dict[str, Any]] = {
            dt: {"total": 0, "detected_elevated": 0, "detected_moderate_plus": 0, "scores": [], "probs": []}
            for dt in DISASTER_TYPES
        }

        for dtype in DISASTER_TYPES:
            evts_dt = [e for e in applicable_events if e.event_type == dtype]
            if not evts_dt:
                continue
            all_samples = self.training_samples_by_type[dtype]
            bg_samples = [s for s in all_samples if s.label == 0]
            pos_by_id = {s.event_id: s for s in all_samples if s.label == 1 and s.event_id}

            # Strict LOEO for smaller classes (<=25), 10-fold out-of-sample CV for large classes
            n_folds = len(evts_dt) if len(evts_dt) <= 25 else 10
            rng = random.Random(42)
            indices = list(range(len(evts_dt)))
            rng.shuffle(indices)
            folds = [indices[i::n_folds] for i in range(n_folds)]

            for fold_idxs in folds:
                held_out_events = [evts_dt[i] for i in fold_idxs]
                held_ids = {e.event_id for e in held_out_events}

                train_samples = [
                    s
                    for eid, s in pos_by_id.items()
                    if eid not in held_ids
                ] + [
                    s
                    for s in bg_samples
                    if not any(
                        s.location_id == he.location_id and abs((s.sample_date - he.event_date).days) <= 7
                        for he in held_out_events
                    )
                ]
                fold_model = SklearnLogisticRiskModel(FEATURE_NAMES, c_reg=0.75)
                fold_model.fit(train_samples)

                for evt in held_out_events:
                    analysis = self.analyze(
                        location_id=evt.location_id,
                        disaster_type=dtype,
                        target_date_str=evt.event_date.isoformat(),
                        scenario_id="historical_observed",
                        model_override=fold_model,
                        persist_log=False,
                    )
                    ra = analysis["risk_assessment"]
                    score = ra["composite_risk_score"]
                    prob = ra["ml_probability_pct"] / 100.0
                    tier = ra["risk_tier"]
                    detected_elev = score >= 50.0
                    detected_mod = score >= 35.0
                    top_driver = (
                        analysis["factor_attributions"][0]["label"]
                        if analysis["factor_attributions"]
                        else "N/A"
                    )

                    results.append(
                        {
                            "event_id": evt.event_id,
                            "date": evt.event_date.isoformat(),
                            "location_id": evt.location_id,
                            "location_name": self.dataset.locations[evt.location_id].location_name,
                            "event_type": dtype,
                            "severity_level": evt.severity_level,
                            "severity_score": evt.severity_score,
                            "out_of_sample_prob_pct": ra["ml_probability_pct"],
                            "composite_risk_score": score,
                            "predicted_tier": tier,
                            "detected_elevated": detected_elev,
                            "detected_moderate_plus": detected_mod,
                            "coverage_score_pct": analysis["uncertainty"]["combined_coverage_score_pct"],
                            "confidence_level": analysis["uncertainty"]["confidence_level"],
                            "top_driver": top_driver,
                        }
                    )

                    y_true_all.append(1)
                    y_score_all.append(prob)
                    st = by_type_stats[dtype]
                    st["total"] += 1
                    st["detected_elevated"] += int(detected_elev)
                    st["detected_moderate_plus"] += int(detected_mod)
                    st["scores"].append(score)
                    st["probs"].append(prob)

        results.sort(key=lambda r: r["date"], reverse=True)

        bg_probs: list[float] = []
        for dtype in DISASTER_TYPES:
            model = self.models[dtype]
            for s in self.training_samples_by_type[dtype]:
                if s.label == 0:
                    p, _ = model.predict_with_attributions(s.vector)
                    loc = self.dataset.locations[s.location_id]
                    plaus, _ = self._geographic_plausibility(loc, dtype)
                    y_true_all.append(0)
                    adj = p * plaus
                    y_score_all.append(adj)
                    bg_probs.append(adj)

        total_events = len(results)
        elev_hits = sum(1 for r in results if r["detected_elevated"])
        mod_hits = sum(1 for r in results if r["detected_moderate_plus"])
        roc_auc = round(float(roc_auc_score(y_true_all, y_score_all)), 4)
        brier = round(float(brier_score_loss(y_true_all, y_score_all)), 4)

        type_summary = {}
        for dt, st in by_type_stats.items():
            tot = st["total"] or 1
            type_summary[dt] = {
                "total_events": st["total"],
                "elevated_detection_rate_pct": round(st["detected_elevated"] / tot * 100.0, 1),
                "moderate_plus_detection_rate_pct": round(st["detected_moderate_plus"] / tot * 100.0, 1),
                "mean_risk_score": round(float(np.mean(st["scores"])), 1) if st["scores"] else 0.0,
                "mean_ml_probability_pct": round(float(np.mean(st["probs"])) * 100.0, 1) if st["probs"] else 0.0,
            }

        self._backtest_cache = {
            "evaluation_method": "Out-of-Sample Event Validation (LOEO <=25 events, 10-Fold CV >25) via scikit-learn",
            "total_historical_events": total_events,
            "total_archive_events": len(self.dataset.events),
            "elevated_tier_detected_count": elev_hits,
            "elevated_tier_detection_rate_pct": round(elev_hits / max(1, total_events) * 100.0, 1),
            "moderate_plus_detected_count": mod_hits,
            "moderate_plus_detection_rate_pct": round(mod_hits / max(1, total_events) * 100.0, 1),
            "roc_auc": roc_auc,
            "brier_score": brier,
            "mean_background_probability_pct": round(float(np.mean(bg_probs)) * 100.0, 1) if bg_probs else 0.0,
            "by_disaster_type": type_summary,
            "event_results": results,
        }
        return self._backtest_cache
