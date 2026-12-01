from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

FEATURE_COLUMNS = (
    "day_of_week",
    "day_of_month",
    "month",
    "day_of_year",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_28",
)


@dataclass
class ForecastResult:
    """Model, chronological holdout results, and future daily revenue estimates."""

    model: RandomForestRegressor
    actual: pd.Series
    predicted: pd.Series
    baseline: pd.Series
    future: pd.Series
    mae: float
    rmse: float
    baseline_mae: float
    split_date: pd.Timestamp


def _features_for_date(history: pd.Series, date: pd.Timestamp) -> dict[str, float]:
    if len(history) < 28:
        raise ValueError("At least 28 days of sales history are required to build lag features.")
    values = history.to_numpy(dtype=float)
    return {
        "day_of_week": float(date.day_of_week),
        "day_of_month": float(date.day),
        "month": float(date.month),
        "day_of_year": float(date.day_of_year),
        "lag_1": float(values[-1]),
        "lag_7": float(values[-7]),
        "lag_14": float(values[-14]),
        "lag_28": float(values[-28]),
        "rolling_mean_7": float(np.mean(values[-7:])),
        "rolling_mean_28": float(np.mean(values[-28:])),
    }


def build_training_features(daily_sales: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """Build leakage-safe features: every rolling statistic excludes its target day."""
    sales = daily_sales.sort_index().astype(float)
    if len(sales) < 60:
        raise ValueError("At least 60 days of daily sales are required for training and evaluation.")
    rows = []
    for position in range(28, len(sales)):
        date = pd.Timestamp(sales.index[position])
        history = sales.iloc[:position]
        rows.append(_features_for_date(history, date))
    features = pd.DataFrame(rows, index=sales.index[28:], columns=FEATURE_COLUMNS)
    targets = sales.loc[features.index]
    return features, targets


def train_and_forecast(daily_sales: pd.Series, horizon: int = 14) -> ForecastResult:
    """Evaluate on the final 20% of dates and fit a final model for recursive forecasting."""
    if not 1 <= horizon <= 90:
        raise ValueError("Forecast horizon must be between 1 and 90 days.")
    sales = daily_sales.sort_index().astype(float)
    if len(sales) < 60:
        raise ValueError("At least 60 days of daily sales are required for training and evaluation.")

    features, targets = build_training_features(sales)
    split_position = int(len(features) * 0.8)
    if split_position < 1 or split_position >= len(features):
        raise ValueError("Not enough history to create a chronological train/test split.")
    split_date = pd.Timestamp(features.index[split_position])

    evaluation_model = RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    evaluation_model.fit(features.iloc[:split_position], targets.iloc[:split_position])
    test_features = features.iloc[split_position:]
    actual = targets.iloc[split_position:]
    predicted = pd.Series(
        np.maximum(evaluation_model.predict(test_features), 0.0),
        index=actual.index,
        name="Model",
    )
    baseline = sales.shift(7).reindex(actual.index).rename("7-day seasonal baseline")
    comparable = baseline.notna()
    if not comparable.any():
        raise ValueError("Not enough data to calculate the seven-day baseline.")
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(root_mean_squared_error(actual, predicted))
    baseline_mae = float(mean_absolute_error(actual.loc[comparable], baseline.loc[comparable]))

    final_model = RandomForestRegressor(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )
    final_model.fit(features, targets)
    history = sales.copy()
    future_values: dict[pd.Timestamp, float] = {}
    for _ in range(horizon):
        next_date = pd.Timestamp(history.index[-1]) + pd.Timedelta(days=1)
        row = pd.DataFrame([_features_for_date(history, next_date)], columns=FEATURE_COLUMNS)
        estimate = max(0.0, float(final_model.predict(row)[0]))
        history.loc[next_date] = estimate
        future_values[next_date] = estimate
    future = pd.Series(future_values, name="Forecast", dtype=float)

    return ForecastResult(
        model=final_model,
        actual=actual,
        predicted=predicted,
        baseline=baseline,
        future=future,
        mae=mae,
        rmse=rmse,
        baseline_mae=baseline_mae,
        split_date=split_date,
    )
