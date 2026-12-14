"""Real-time official meteorological weather fetcher (Open-Meteo WMO feeds) with caching."""

from __future__ import annotations

import time
from typing import Any

import httpx

WMO_WEATHER_CODES = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    80: "Slight rain showers",
    81: "Moderate rain showers",
    82: "Violent rain showers",
    95: "Thunderstorm",
    96: "Thunderstorm with slight hail",
    99: "Thunderstorm with heavy hail",
}

OFFICIAL_PORTALS = [
    {"name": "WMO Severe Weather Information Centre", "url": "https://severeweather.wmo.int/"},
    {"name": "India Meteorological Department (IMD)", "url": "https://mausam.imd.gov.in/"},
    {"name": "NDMA Alerts & Advisories", "url": "https://ndma.gov.in/"},
]


class LiveWeatherService:
    """Fetches real-time meteorological observations & 7-day official model forecasts via Open-Meteo."""

    def __init__(self, ttl_seconds: int = 300) -> None:
        self.ttl_seconds = ttl_seconds
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def get_live_weather(self, location_id: str, latitude: float, longitude: float) -> dict[str, Any]:
        now = time.time()
        cached = self._cache.get(location_id)
        if cached and (now - cached[0]) < self.ttl_seconds:
            return cached[1]

        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": latitude,
            "longitude": longitude,
            "current": (
                "temperature_2m,relative_humidity_2m,precipitation,rain,"
                "surface_pressure,wind_speed_10m,wind_gusts_10m,weather_code"
            ),
            "daily": "weather_code,temperature_2m_max,precipitation_sum,wind_gusts_10m_max",
            "forecast_days": 5,
            "timezone": "auto",
        }
        try:
            with httpx.Client(timeout=4.5) as client:
                resp = client.get(url, params=params)
                if resp.status_code == 200:
                    payload = resp.json()
                    cur = payload.get("current", {})
                    daily = payload.get("daily", {})
                    code = int(cur.get("weather_code", 0))
                    daily_rows = []
                    dates = daily.get("time", [])
                    for idx, d_str in enumerate(dates):
                        d_code = int(daily.get("weather_code", [0] * len(dates))[idx] or 0)
                        daily_rows.append(
                            {
                                "date": d_str,
                                "condition": WMO_WEATHER_CODES.get(d_code, f"Code {d_code}"),
                                "temp_max_c": daily.get("temperature_2m_max", [None] * len(dates))[idx],
                                "precipitation_sum_mm": daily.get("precipitation_sum", [None] * len(dates))[idx],
                                "wind_gusts_max_kmh": daily.get("wind_gusts_10m_max", [None] * len(dates))[idx],
                            }
                        )

                    result = {
                        "available": True,
                        "source": "Open-Meteo Official Meteorological Feed (WMO / National NWP)",
                        "observed_at": cur.get("time"),
                        "timezone": payload.get("timezone"),
                        "current": {
                            "condition": WMO_WEATHER_CODES.get(code, f"Code {code}"),
                            "temperature_c": cur.get("temperature_2m"),
                            "humidity_pct": cur.get("relative_humidity_2m"),
                            "precipitation_mm": cur.get("precipitation"),
                            "pressure_hpa": cur.get("surface_pressure"),
                            "wind_speed_kmh": cur.get("wind_speed_10m"),
                            "wind_gusts_kmh": cur.get("wind_gusts_10m"),
                        },
                        "forecast_5d": daily_rows,
                        "official_portals": OFFICIAL_PORTALS,
                        "notice": (
                            "Live meteorological conditions and short-range NWP forecast. "
                            "Check official national meteorological bulletins for formal warnings."
                        ),
                    }
                    self._cache[location_id] = (now, result)
                    return result
        except Exception as exc:
            err_msg = str(exc)
        else:
            err_msg = "Upstream weather service unavailable"

        return {
            "available": False,
            "source": "Open-Meteo Official Meteorological Feed (Unavailable / Offline)",
            "error": err_msg,
            "official_portals": OFFICIAL_PORTALS,
            "notice": (
                "Could not reach live meteorological feed (offline or restricted network). "
                "Consult official meteorological portals directly for real-time warnings."
            ),
        }
