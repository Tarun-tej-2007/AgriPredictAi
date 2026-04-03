from __future__ import annotations

from typing import List

from services.price_prediction import price_service
from services.weather_analysis import weather_service


def generate_alerts(crop: str, location: str, rainfall: float, api_key: str | None = None) -> List[str]:
    alerts: List[str] = []

    weather = weather_service.fetch_weather(location=location, api_key=api_key)
    for risk in weather.get("risks", []):
        if "No severe" not in risk:
            alerts.append(risk)

    trend = price_service.forecast_price_trend(crop=crop, rainfall=rainfall, months_ahead=6)
    if len(trend) >= 2:
        current = trend[0]["predicted_price"]
        future = trend[-1]["predicted_price"]
        if future < current * 0.9:
            alerts.append(
                f"Price drop warning: expected {round(((current - future) / current) * 100, 1)}% decline over 6 months."
            )

    if not alerts:
        alerts.append("No critical alerts at this time.")

    return alerts
