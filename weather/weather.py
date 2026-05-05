"""
weather/weather.py  —  Person 3
Real-time weather integration via OpenWeatherMap API.
Provides get_weather() with 30-min caching and DEFAULT_WEATHER fallback.
"""

import os
import time
import requests
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────

API_KEY = os.getenv("OPENWEATHER_API_KEY")
BASE_URL = "https://api.openweathermap.org/data/2.5/weather"
CACHE_TTL = 1800  # 30 minutes — prevents API rate-limit issues

# ─────────────────────────────────────────────
# Fallback (used when API is unavailable)
# ─────────────────────────────────────────────

DEFAULT_WEATHER = {
    "temp": 28.0,
    "humidity": 60,
    "rainfall_3h": 0.0,
    "condition": "Clear",
    "wind_speed": 2.0,
    "location": "Unknown",
    "timestamp": "",
}

# ─────────────────────────────────────────────
# Simple in-memory cache  {city_lower: {data, time}}
# ─────────────────────────────────────────────

_cache: dict = {}


def _is_cached(city: str) -> bool:
    key = city.lower().strip()
    if key in _cache:
        return (time.time() - _cache[key]["time"]) < CACHE_TTL
    return False


def _get_cached(city: str) -> dict:
    return _cache[city.lower().strip()]["data"]


def _set_cache(city: str, data: dict):
    _cache[city.lower().strip()] = {"data": data, "time": time.time()}


# ─────────────────────────────────────────────
# Main function
# ─────────────────────────────────────────────

def get_weather(location: str = "Delhi") -> dict:
    """
    Fetch current weather for a city from OpenWeatherMap.

    Args:
        location: City name (e.g. "Delhi", "Lucknow", "Pune")

    Returns:
        dict with keys: temp, humidity, rainfall_3h, condition,
                        wind_speed, location, timestamp
    """
    if not location or not location.strip():
        location = "Delhi"

    # ── Cache check ──────────────────────────
    if _is_cached(location):
        print(f"[weather] Cache hit for {location}")
        return _get_cached(location)

    # ── API key guard ────────────────────────
    if not API_KEY:
        print("[weather] No OPENWEATHER_API_KEY — using DEFAULT_WEATHER")
        return {**DEFAULT_WEATHER, "location": location}

    # ── API call ─────────────────────────────
    try:
        params = {
            "q": location.strip(),
            "appid": API_KEY,
            "units": "metric",
        }
        resp = requests.get(BASE_URL, params=params, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        weather = {
            "temp": round(data["main"]["temp"], 1),
            "humidity": data["main"]["humidity"],
            "rainfall_3h": data.get("rain", {}).get("3h", 0.0),
            "condition": (
                data["weather"][0]["main"]
                if data.get("weather")
                else "Unknown"
            ),
            "wind_speed": round(
                data.get("wind", {}).get("speed", 0.0), 1
            ),
            "location": data.get("name", location),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        _set_cache(location, weather)
        print(
            f"[weather] {weather['location']}: "
            f"{weather['temp']}°C, {weather['condition']}"
        )
        return weather

    except requests.exceptions.RequestException as e:
        print(f"[weather] API error: {e} — using DEFAULT_WEATHER")
        return {**DEFAULT_WEATHER, "location": location}

    except (KeyError, ValueError) as e:
        print(f"[weather] Parse error: {e} — using DEFAULT_WEATHER")
        return {**DEFAULT_WEATHER, "location": location}
