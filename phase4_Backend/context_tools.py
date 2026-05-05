from __future__ import annotations

import json
import os
from datetime import datetime
from urllib.parse import quote
from urllib.request import urlopen


WEATHER_CODE_MAP = {
    0: "Clear sky",
    1: "Mainly clear",
    2: "Partly cloudy",
    3: "Overcast",
    45: "Fog",
    48: "Depositing rime fog",
    51: "Light drizzle",
    53: "Moderate drizzle",
    55: "Dense drizzle",
    56: "Freezing drizzle",
    57: "Dense freezing drizzle",
    61: "Slight rain",
    63: "Moderate rain",
    65: "Heavy rain",
    66: "Freezing rain",
    67: "Heavy freezing rain",
    71: "Slight snow",
    73: "Moderate snow",
    75: "Heavy snow",
    77: "Snow grains",
    80: "Rain showers",
    81: "Heavy rain showers",
    82: "Violent rain showers",
    85: "Snow showers",
    86: "Heavy snow showers",
    95: "Thunderstorm",
    96: "Thunderstorm with hail",
    99: "Heavy thunderstorm with hail",
}


def _fetch_json(url: str, timeout_seconds: int = 6) -> dict:
    with urlopen(url, timeout=timeout_seconds) as response:
        return json.loads(response.read().decode("utf-8"))


def _resolve_city_coordinates(city: str) -> tuple[float, float, str] | None:
    query = quote(city)
    url = (
        "https://geocoding-api.open-meteo.com/v1/search"
        f"?name={query}&count=1&language=en&format=json"
    )
    payload = _fetch_json(url)
    results = payload.get("results") or []
    if not results:
        return None

    first = results[0]
    latitude = first.get("latitude")
    longitude = first.get("longitude")
    display_name = first.get("name") or city

    if latitude is None or longitude is None:
        return None
    return float(latitude), float(longitude), str(display_name)


def _fetch_weather(city: str) -> dict:
    location = _resolve_city_coordinates(city)
    if location is None:
        return {
            "available": False,
            "city": city,
            "error": "Could not resolve city coordinates",
        }

    latitude, longitude, display_name = location
    weather_url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={latitude}&longitude={longitude}"
        "&current=temperature_2m,weather_code,wind_speed_10m"
        "&timezone=auto"
    )
    payload = _fetch_json(weather_url)
    current = payload.get("current") or {}

    if not current:
        return {
            "available": False,
            "city": display_name,
            "error": "No current weather data returned",
        }

    weather_code = current.get("weather_code")
    return {
        "available": True,
        "city": display_name,
        "temperature_c": current.get("temperature_2m"),
        "wind_kmh": current.get("wind_speed_10m"),
        "weather_code": weather_code,
        "weather_text": WEATHER_CODE_MAP.get(weather_code, "Unknown"),
        "observed_at": current.get("time"),
    }


def get_datetime_weather_snapshot(city: str | None = None) -> dict:
    city_name = (city or "").strip() or os.getenv("ARTCRAFT_WEATHER_CITY", "Lahore")
    now_local = datetime.now().astimezone()

    weather = {
        "available": False,
        "city": city_name,
        "error": "Weather fetch not attempted",
    }
    try:
        weather = _fetch_weather(city_name)
    except Exception as exc:
        weather = {
            "available": False,
            "city": city_name,
            "error": str(exc),
        }

    return {
        "datetime": {
            "local_iso": now_local.isoformat(),
            "local_readable": now_local.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "timezone": str(now_local.tzinfo),
        },
        "weather": weather,
    }
