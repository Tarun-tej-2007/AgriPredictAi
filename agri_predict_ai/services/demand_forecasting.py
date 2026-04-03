from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "crop_prices.csv"


class DemandForecastService:
    def __init__(self) -> None:
        self.df = self._load_data()

    def _load_data(self) -> pd.DataFrame:
        df = pd.read_csv(DATA_PATH)
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df

    def forecast_demand(self, crop: str, steps: int = 6) -> Dict[str, List[Dict[str, float]]]:
        steps = int(np.clip(steps, 1, 24))
        data = self.df[self.df["crop"].str.lower() == crop.lower()].copy()

        if data.empty:
            data = self.df.copy()

        data = data.sort_values("date")
        series = data.set_index("date")["demand"].asfreq("MS")
        series = series.fillna(method="ffill").fillna(series.mean())

        forecast_values: np.ndarray
        if len(series) >= 8:
            try:
                model = ARIMA(series, order=(1, 1, 1))
                fitted = model.fit()
                forecast_values = np.array(fitted.forecast(steps=steps))
            except Exception:
                last_val = float(series.iloc[-1])
                trend = (float(series.iloc[-1]) - float(series.iloc[0])) / max(len(series) - 1, 1)
                forecast_values = np.array([last_val + trend * (i + 1) for i in range(steps)])
        else:
            last_val = float(series.iloc[-1])
            forecast_values = np.array([last_val for _ in range(steps)])

        future_dates = pd.date_range(series.index[-1] + pd.offsets.MonthBegin(1), periods=steps, freq="MS")

        historical = [
            {"date": str(idx.date()), "demand": float(round(val, 2))}
            for idx, val in series.tail(12).items()
        ]
        forecast = [
            {"date": str(d.date()), "demand": float(round(v, 2))}
            for d, v in zip(future_dates, forecast_values)
        ]

        return {"historical": historical, "forecast": forecast}


demand_service = DemandForecastService()
