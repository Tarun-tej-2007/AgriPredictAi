from __future__ import annotations

from typing import List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from intelligence.alerts import generate_alerts
from intelligence.recommendation import recommend_crops
from services.demand_forecasting import demand_service
from services.price_prediction import price_service
from services.yield_prediction import yield_service

app = FastAPI(title="AgriPredict AI API", version="1.0.0")


class PriceRequest(BaseModel):
    crop: str
    month: int = Field(ge=1, le=12)
    rainfall: float


class YieldRequest(BaseModel):
    soil_type: str
    rainfall: float
    temperature: float


class ForecastRequest(BaseModel):
    crop: str
    steps: int = Field(default=6, ge=1, le=24)


class RecommendRequest(BaseModel):
    soil_type: str
    rainfall: float
    temperature: float


class AlertsRequest(BaseModel):
    crop: str
    location: str
    rainfall: float
    api_key: str | None = None


@app.get("/")
def root() -> dict:
    return {"message": "AgriPredict AI API is running"}


@app.post("/predict-price")
def predict_price(payload: PriceRequest) -> dict:
    try:
        prediction = price_service.predict_price(
            crop=payload.crop,
            month=payload.month,
            rainfall=payload.rainfall,
        )
        return {"crop": payload.crop, "predicted_price": prediction}
    except Exception as ex:
        raise HTTPException(status_code=400, detail=str(ex)) from ex


@app.post("/predict-yield")
def predict_yield(payload: YieldRequest) -> dict:
    try:
        prediction = yield_service.predict_yield(
            soil_type=payload.soil_type,
            rainfall=payload.rainfall,
            temperature=payload.temperature,
        )
        return {"predicted_yield_ton_per_hectare": prediction}
    except Exception as ex:
        raise HTTPException(status_code=400, detail=str(ex)) from ex


@app.post("/forecast-demand")
def forecast_demand(payload: ForecastRequest) -> dict:
    try:
        return demand_service.forecast_demand(crop=payload.crop, steps=payload.steps)
    except Exception as ex:
        raise HTTPException(status_code=400, detail=str(ex)) from ex


@app.post("/recommend-crop")
def recommend_crop(payload: RecommendRequest) -> dict:
    try:
        recommendations = recommend_crops(
            soil_type=payload.soil_type,
            rainfall=payload.rainfall,
            temperature=payload.temperature,
            top_n=3,
        )
        return {"recommendations": recommendations}
    except Exception as ex:
        raise HTTPException(status_code=400, detail=str(ex)) from ex


@app.post("/alerts")
def alerts(payload: AlertsRequest) -> dict:
    try:
        alert_list: List[str] = generate_alerts(
            crop=payload.crop,
            location=payload.location,
            rainfall=payload.rainfall,
            api_key=payload.api_key,
        )
        return {"alerts": alert_list}
    except Exception as ex:
        raise HTTPException(status_code=400, detail=str(ex)) from ex
