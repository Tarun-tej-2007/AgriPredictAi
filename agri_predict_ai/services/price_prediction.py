from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "crop_prices.csv"
MODEL_PATH = BASE_DIR / "models" / "price_model.pkl"


class PricePredictionService:
    def __init__(self) -> None:
        self.model: Pipeline | None = None
        self.crops: List[str] = []
        self._load_or_train_model()

    def _build_model(self) -> Pipeline:
        preprocess = ColumnTransformer(
            transformers=[
                ("crop", OneHotEncoder(handle_unknown="ignore"), ["crop"]),
                ("num", "passthrough", ["month", "rainfall"]),
            ]
        )

        return Pipeline(
            steps=[
                ("preprocess", preprocess),
                (
                    "regressor",
                    RandomForestRegressor(
                        n_estimators=300,
                        random_state=42,
                        min_samples_leaf=1,
                    ),
                ),
            ]
        )

    def _load_data(self) -> pd.DataFrame:
        df = pd.read_csv(DATA_PATH)
        required_cols = {"crop", "month", "rainfall", "price"}
        if not required_cols.issubset(df.columns):
            raise ValueError("crop_prices.csv is missing required columns")
        return df

    def _load_or_train_model(self) -> None:
        if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
            try:
                with MODEL_PATH.open("rb") as f:
                    bundle = pickle.load(f)
                self.model = bundle["model"]
                self.crops = bundle["crops"]
                return
            except Exception:
                pass

        df = self._load_data()
        X = df[["crop", "month", "rainfall"]]
        y = df["price"]

        model = self._build_model()
        model.fit(X, y)

        self.model = model
        self.crops = sorted(df["crop"].astype(str).unique().tolist())

        with MODEL_PATH.open("wb") as f:
            pickle.dump({"model": self.model, "crops": self.crops}, f)

    def predict_price(self, crop: str, month: int, rainfall: float) -> float:
        if self.model is None:
            raise RuntimeError("Price model is not initialized")

        month = int(np.clip(month, 1, 12))
        sample = pd.DataFrame(
            [{"crop": crop, "month": month, "rainfall": float(rainfall)}]
        )
        predicted = self.model.predict(sample)[0]
        return float(round(predicted, 2))

    def forecast_price_trend(
        self, crop: str, rainfall: float, months_ahead: int = 6
    ) -> List[Dict[str, float]]:
        if self.model is None:
            raise RuntimeError("Price model is not initialized")

        months = [((m - 1) % 12) + 1 for m in range(1, months_ahead + 1)]
        rows = pd.DataFrame(
            [{"crop": crop, "month": month, "rainfall": rainfall} for month in months]
        )
        predictions = self.model.predict(rows)

        return [
            {"month": int(months[i]), "predicted_price": float(round(price, 2))}
            for i, price in enumerate(predictions)
        ]

    def list_crops(self) -> List[str]:
        return self.crops


price_service = PricePredictionService()
