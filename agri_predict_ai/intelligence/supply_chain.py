from __future__ import annotations

from typing import Dict

from services.price_prediction import price_service


def suggest_best_selling_time(crop: str, rainfall: float) -> Dict[str, float | int | str]:
    trend = price_service.forecast_price_trend(crop=crop, rainfall=rainfall, months_ahead=6)
    best = max(trend, key=lambda x: x["predicted_price"])

    return {
        "crop": crop,
        "best_month": int(best["month"]),
        "expected_price": float(best["predicted_price"]),
        "message": f"Best expected selling month is {best['month']} with price around {best['predicted_price']}.",
    }
