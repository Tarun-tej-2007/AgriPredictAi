from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "soil_data.csv"
MODEL_PATH = BASE_DIR / "models" / "yield_model.pkl"


class YieldPredictionService:
    def __init__(self) -> None:
        self.model: Pipeline | None = None
        self._load_or_train_model()

    def _build_model(self) -> Pipeline:
        preprocess = ColumnTransformer(
            transformers=[
                ("soil", OneHotEncoder(handle_unknown="ignore"), ["soil_type"]),
                ("num", "passthrough", ["rainfall", "temperature"]),
            ]
        )
        return Pipeline(
            steps=[
                ("preprocess", preprocess),
                ("regressor", RandomForestRegressor(n_estimators=300, random_state=42)),
            ]
        )

    def _load_or_train_model(self) -> None:
        if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
            try:
                with MODEL_PATH.open("rb") as f:
                    self.model = pickle.load(f)
                return
            except Exception:
                pass

        df = pd.read_csv(DATA_PATH)
        required_cols = {"soil_type", "rainfall", "temperature", "yield"}
        if not required_cols.issubset(df.columns):
            raise ValueError("soil_data.csv is missing required columns")

        X = df[["soil_type", "rainfall", "temperature"]]
        y = df["yield"]

        self.model = self._build_model()
        self.model.fit(X, y)

        with MODEL_PATH.open("wb") as f:
            pickle.dump(self.model, f)

    def predict_yield(self, soil_type: str, rainfall: float, temperature: float) -> float:
        if self.model is None:
            raise RuntimeError("Yield model is not initialized")

        rainfall = float(np.clip(rainfall, 0, 500))
        temperature = float(np.clip(temperature, -10, 60))

        sample = pd.DataFrame(
            [
                {
                    "soil_type": soil_type,
                    "rainfall": rainfall,
                    "temperature": temperature,
                }
            ]
        )
        prediction = self.model.predict(sample)[0]
        return float(round(prediction, 3))

    def estimate_yield_band(
        self, soil_type: str, rainfall: float, temperature: float
    ) -> Dict[str, float]:
        center = self.predict_yield(soil_type, rainfall, temperature)
        return {
            "low": float(round(center * 0.9, 3)),
            "expected": center,
            "high": float(round(center * 1.1, 3)),
        }


yield_service = YieldPredictionService()
