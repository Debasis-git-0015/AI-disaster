"""Ollama local LLM client with model auto-discovery, model selection, and helpful fallback."""

from __future__ import annotations

import os
import re
import time
from typing import Any

import httpx

PREFERRED_MODELS = (
    "llama3.2",
    "llama3.1",
    "qwen2.5",
    "gemma2",
    "gemma3",
    "mistral",
    "phi3",
)


class OllamaService:
    """Connects to local Ollama for AI risk analysis and interactive preparedness chat."""

    def __init__(self, base_url: str | None = None, preferred_model: str | None = None) -> None:
        raw_url = base_url or os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
        self.base_url = raw_url.rstrip("/")
        self.preferred_model = (preferred_model or os.environ.get("OLLAMA_MODEL", "")).strip()
        self._last_probe_ts: float = 0.0
        self._cached_status: dict[str, Any] = {"available": False, "model": None, "models": [], "base_url": self.base_url}

    def status(self, force_refresh: bool = False) -> dict[str, Any]:
        now = time.time()
        if not force_refresh and self._cached_status.get("available") and (now - self._last_probe_ts) < 30.0:
            return self._cached_status
        if not force_refresh and not self._cached_status.get("available") and (now - self._last_probe_ts) < 5.0:
            return self._cached_status

        self._last_probe_ts = now
        candidate_urls = [self.base_url]
        if "127.0.0.1" in self.base_url:
            candidate_urls.append(self.base_url.replace("127.0.0.1", "localhost"))

        for url in candidate_urls:
            try:
                with httpx.Client(trust_env=False, timeout=httpx.Timeout(1.5, connect=1.0)) as client:
                    resp = client.get(f"{url}/api/tags")
                    if resp.status_code == 200:
                        models = [m.get("name") for m in resp.json().get("models", []) if m.get("name")]
                        chosen = self._pick_model(models)
                        self.base_url = url
                        self._cached_status = {
                            "available": bool(chosen),
                            "model": chosen,
                            "models": models,
                            "base_url": url,
                        }
                        return self._cached_status
            except Exception:
                continue

        self._cached_status = {
            "available": False,
            "model": None,
            "models": [],
            "base_url": self.base_url,
        }
        return self._cached_status

    def _pick_model(self, models: list[str]) -> str | None:
        if not models:
            return None
        if self.preferred_model:
            for m in models:
                if m == self.preferred_model or m.startswith(self.preferred_model + ":"):
                    return m
        for pref in PREFERRED_MODELS:
            for m in models:
                if m == pref or m.startswith(pref + ":"):
                    return m
        return models[0]

    def generate_briefing(self, context_summary: str) -> tuple[str | None, str | None]:
        """Generate a concise, plain-English risk summary using local Ollama if running."""
        st = self.status()
        if not st["available"] or not st["model"]:
            return None, None

        model = st["model"]
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful disaster preparedness assistant. Explain the risk findings in 2 to 3 clear, "
                    "simple sentences that any community planner can understand. Avoid technical jargon. "
                    "Mention any missing data and remind the user this is planning guidance, not a live official warning."
                ),
            },
            {"role": "user", "content": context_summary},
        ]
        try:
            with httpx.Client(trust_env=False, timeout=httpx.Timeout(25.0, connect=2.0)) as client:
                resp = client.post(
                    f"{self.base_url}/api/chat",
                    json={
                        "model": model,
                        "messages": messages,
                        "stream": False,
                        "keep_alive": "10m",
                        "options": {"temperature": 0.2, "num_predict": 160},
                    },
                )
                if resp.status_code == 200:
                    text = resp.json().get("message", {}).get("content", "").strip()
                    if text:
                        return text, model
        except Exception:
            pass
        return None, None

    def chat(
        self,
        user_message: str,
        grounded_context: dict[str, Any],
        history: list[dict[str, str]] | None = None,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        """Answer user questions using local Ollama (preferred) or a clear grounded fallback."""
        st = self.status(force_refresh=not self._cached_status.get("available"))
        loc = grounded_context.get("location", {})
        ra = grounded_context.get("risk_assessment", {})
        unc = grounded_context.get("uncertainty", {})
        drivers = grounded_context.get("factor_attributions", [])[:4]
        recs = grounded_context.get("preparedness_recommendations", [])[:4]
        live = grounded_context.get("live_weather")

        system_ctx = (
            "You are AegisPulse Assistant, a friendly, easy-to-understand disaster preparedness advisor. "
            "Write in simple, clear everyday English (bullet points are great when listing steps). "
            "Always base facts on the data below, and remind users that historical patterns are for planning, "
            "not official live emergency warnings.\n\n"
            f"Location: {loc.get('location_name')} ({loc.get('region')}, {loc.get('terrain_type')})\n"
            f"Selected Hazard: {grounded_context.get('disaster_type')} | Date Window: {grounded_context.get('target_date')}\n"
            f"Scenario: {grounded_context.get('scenario', {}).get('name')}\n"
            f"Risk Score: {ra.get('composite_risk_score')}/100 ({ra.get('risk_tier')}) | "
            f"Data Confidence: {unc.get('confidence_level')} ({unc.get('combined_coverage_score_pct')}% data coverage)\n"
            f"Data Gaps / Notes: {unc.get('uncertainty_flags')}\n"
            f"Top Risk Factors: {[(d.get('label'), d.get('raw_value'), d.get('direction')) for d in drivers]}\n"
            f"Recommended Preparedness Steps: {[(r.get('title'), r.get('action_steps')) for r in recs]}\n"
            f"Live Weather Right Now: {live.get('current') if (live and live.get('available')) else 'Unavailable offline'}\n"
        )

        chosen_model = None
        if model_override and model_override in st.get("models", []):
            chosen_model = model_override
        elif st.get("available"):
            chosen_model = st.get("model")

        ollama_error = None
        if chosen_model:
            msgs = [{"role": "system", "content": system_ctx}]
            for turn in (history or [])[-6:]:
                role = turn.get("role", "user")
                if role in ("user", "assistant") and turn.get("content"):
                    msgs.append({"role": role, "content": turn["content"]})
            msgs.append({"role": "user", "content": user_message})
            try:
                with httpx.Client(trust_env=False, timeout=httpx.Timeout(60.0, connect=2.0)) as client:
                    resp = client.post(
                        f"{self.base_url}/api/chat",
                        json={
                            "model": chosen_model,
                            "messages": msgs,
                            "stream": False,
                            "keep_alive": "10m",
                            "options": {"temperature": 0.25, "num_predict": 360},
                        },
                    )
                    if resp.status_code == 200:
                        text = resp.json().get("message", {}).get("content", "").strip()
                        if text:
                            return {
                                "reply": text,
                                "engine": f"Ollama ({chosen_model})",
                                "ollama_active": True,
                                "model": chosen_model,
                                "available_models": st.get("models", []),
                            }
                    else:
                        ollama_error = f"Ollama returned HTTP {resp.status_code}"
            except Exception as exc:
                ollama_error = str(exc)

        reply = self._deterministic_chat_reply(user_message, grounded_context)
        return {
            "reply": reply,
            "engine": "Built-in Grounded Assistant (Ollama not running)",
            "ollama_active": False,
            "model": None,
            "available_models": st.get("models", []),
            "ollama_error": ollama_error,
        }

    def _deterministic_chat_reply(self, question: str, ctx: dict[str, Any]) -> str:
        q = question.lower().strip()
        loc = ctx.get("location", {})
        loc_name = loc.get("location_name", "this location")
        hazard = ctx.get("disaster_type", "disaster")
        ra = ctx.get("risk_assessment", {})
        unc = ctx.get("uncertainty", {})
        drivers = ctx.get("factor_attributions", [])
        recs = ctx.get("preparedness_recommendations", [])
        live = ctx.get("live_weather")
        mh = ctx.get("multi_hazard_profile", {})

        if re.search(r"\b(hello|hi|hey|help)\b", q) or "what can you" in q:
            return (
                f"Hi! I am currently looking at {loc_name} for {hazard} risk (Score: {ra.get('composite_risk_score')}/100, {ra.get('risk_tier')}).\n\n"
                "You can ask me:\n"
                "• Why is the risk at this level?\n"
                "• What preparedness steps should we take?\n"
                "• Are there any missing sensor gaps or uncertainty?\n"
                "• What is the live weather right now?"
            )

        if re.search(r"\b(prepare|action|checklist|recommend|shelter|plan|steps?)\b", q) or "what should we do" in q:
            if recs:
                lines = [f"Here are the top preparedness steps for {loc_name} ({ra.get('risk_tier')} {hazard} risk):"]
                for idx, r in enumerate(recs[:3], start=1):
                    lines.append(f"{idx}. {r['title']} ({r['priority']} priority)\n   - {r['action_steps'][0]}")
                return "\n".join(lines)
            return f"{hazard} risk at {loc_name} is {ra.get('risk_tier')}. Keep routine seasonal monitoring active and check local emergency channels."

        if re.search(r"\b(why|factors?|drivers?|cause|explain|score|reason)\b", q):
            top_pos = [d for d in drivers if d["direction"] == "increases_risk"][:3]
            if top_pos:
                bullets = "\n".join(f"• {d['label']}: {d['raw_value']}" for d in top_pos)
                return (
                    f"{loc_name} has a {ra.get('risk_tier')} ({ra.get('composite_risk_score')}/100) {hazard.lower()} risk score.\n\n"
                    f"The main reasons are:\n{bullets}"
                )
            return f"Environmental conditions in this window are mild, giving {loc_name} a {ra.get('risk_tier')} score of {ra.get('composite_risk_score')}/100."

        if re.search(r"\b(live|real-time|realtime|forecast|today|now|weather|warning)\b", q):
            if live and live.get("available"):
                cur = live["current"]
                return (
                    f"Live weather in {loc_name} right now:\n"
                    f"• Condition: {cur['condition']}\n"
                    f"• Temperature: {cur['temperature_c']} °C | Humidity: {cur['humidity_pct']}%\n"
                    f"• Wind: {cur['wind_speed_kmh']} km/h (gusts {cur['wind_gusts_kmh']} km/h) | Pressure: {cur['pressure_hpa']} hPa\n\n"
                    "Reminder: This app highlights historical planning patterns. Always check official meteorological agencies for live emergency warnings."
                )
            return (
                "Live weather could not be reached right now (your network may be offline). "
                "Please remember that AegisPulse's risk scores are planning indicators based on historical data—always verify live warnings with official meteorological agencies."
            )

        if re.search(r"\b(missing|gaps?|data|confidence|uncertain|coverage|reliable)\b", q):
            flags = unc.get("uncertainty_flags", [])
            flag_lines = "\n".join(f"• {f}" for f in flags) if flags else "• All key weather sensors and location attributes are complete."
            return (
                f"Data confidence for {loc_name} is {unc.get('confidence_level')} ({unc.get('combined_coverage_score_pct')}% coverage).\n"
                f"Likely score range: {unc.get('risk_interval', [0, 0])[0]} to {unc.get('risk_interval', [0, 0])[1]} / 100.\n\n"
                f"Details:\n{flag_lines}"
            )

        if re.search(r"\b(other|compare|hazards?|all|disasters?|flood|cyclone|heatwave|landslide)\b", q):
            if mh:
                lines = [f"All disaster risk scores for {loc_name} on {ctx.get('target_date')}:"]
                for dt, info in mh.items():
                    lines.append(f"• {dt}: {info['risk_score']}/100 ({info['risk_tier']})")
                return "\n".join(lines)

        return (
            f"For {loc_name} ({hazard} on {ctx.get('target_date')}), the risk is {ra.get('risk_tier')} "
            f"({ra.get('composite_risk_score')}/100) with {unc.get('confidence_level')} data confidence.\n\n"
            "Try asking: \"Why is the risk this level?\", \"What should we prepare?\", or \"Are there any data gaps?\""
        )
