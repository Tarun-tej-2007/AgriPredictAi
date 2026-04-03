from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests

BASE_DIR = Path(__file__).resolve().parents[1]
WEATHER_DATA_PATH = BASE_DIR / "data" / "weather_data.csv"


class WeatherAnalysisService:
    def __init__(self) -> None:
        self.thresholds = {
            "drought": 5.0,
            "flood": 35.0,
        }

    def _fallback_weather(self, location: str) -> Dict[str, Any]:
        df = pd.read_csv(WEATHER_DATA_PATH)
        rows = df[df["location"].str.lower() == location.lower()]
        if rows.empty:
            rows = df

        avg = rows[["temperature", "humidity", "rainfall"]].mean()
        rainfall = float(avg["rainfall"])

        return {
            "location": location,
            "temperature": float(round(avg["temperature"], 2)),
            "humidity": float(round(avg["humidity"], 2)),
            "rainfall": float(round(rainfall, 2)),
            "source": "fallback_dataset",
            "risks": self.detect_risks(rainfall),
        }

    def fetch_weather(self, location: str, api_key: str | None = None) -> Dict[str, Any]:
        key = api_key or os.getenv("OPENWEATHER_API_KEY")
        if not key:
            return self._fallback_weather(location)

        try:
            response = requests.get(
                "https://api.openweathermap.org/data/2.5/weather",
                params={"q": location, "appid": key, "units": "metric"},
                timeout=10,
            )
            response.raise_for_status()
            data = response.json()

            rainfall = 0.0
            if "rain" in data and isinstance(data["rain"], dict):
                rainfall = float(data["rain"].get("1h", data["rain"].get("3h", 0.0)))

            weather = {
                "location": location,
                "temperature": float(data["main"]["temp"]),
                "humidity": float(data["main"]["humidity"]),
                "rainfall": rainfall,
                "source": "openweather",
                "risks": self.detect_risks(rainfall),
            }
            return weather
        except Exception:
            return self._fallback_weather(location)

    def detect_risks(self, rainfall: float) -> List[str]:
        risks: List[str] = []
        if rainfall < self.thresholds["drought"]:
            risks.append("Drought risk: very low rainfall expected.")
        if rainfall > self.thresholds["flood"]:
            risks.append("Flood risk: heavy rainfall expected.")
        if not risks:
            risks.append("No severe rainfall risk detected.")
        return risks


weather_service = WeatherAnalysisService()
