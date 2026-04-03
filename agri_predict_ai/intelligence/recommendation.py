from __future__ import annotations

from typing import Dict, List

from services.demand_forecasting import demand_service
from services.price_prediction import price_service
from services.yield_prediction import yield_service


def recommend_crops(
    soil_type: str,
    rainfall: float,
    temperature: float,
    top_n: int = 3,
) -> List[Dict[str, float | str]]:
    candidates = price_service.list_crops()
    if not candidates:
        candidates = ["Wheat", "Rice", "Maize", "Cotton", "Soybean"]

    scored: List[Dict[str, float | str]] = []

    max_price = 1.0
    max_demand = 1.0
    max_yield = 1.0

    raw_rows = []
    for crop in candidates:
        predicted_price = price_service.predict_price(crop=crop, month=6, rainfall=rainfall)
        demand_out = demand_service.forecast_demand(crop=crop, steps=3)
        demand_avg = sum(x["demand"] for x in demand_out["forecast"]) / max(len(demand_out["forecast"]), 1)
        predicted_yield = yield_service.predict_yield(
            soil_type=soil_type,
            rainfall=rainfall,
            temperature=temperature,
        )

        raw_rows.append(
            {
                "crop": crop,
                "price": predicted_price,
                "demand": demand_avg,
                "yield": predicted_yield,
            }
        )

        max_price = max(max_price, predicted_price)
        max_demand = max(max_demand, demand_avg)
        max_yield = max(max_yield, predicted_yield)

    for row in raw_rows:
        price_score = row["price"] / max_price
        demand_score = row["demand"] / max_demand
        yield_score = row["yield"] / max_yield
        total = 0.4 * price_score + 0.3 * demand_score + 0.3 * yield_score

        scored.append(
            {
                "crop": row["crop"],
                "score": round(total, 4),
                "predicted_price": round(row["price"], 2),
                "forecast_demand": round(row["demand"], 2),
                "predicted_yield": round(row["yield"], 3),
            }
        )

    scored = sorted(scored, key=lambda x: x["score"], reverse=True)
    return scored[:top_n]
