import numpy as np
import pandas as pd
import pytest

from sales_prediction.model import build_training_features, train_and_forecast


def make_sales(days: int = 150) -> pd.Series:
    dates = pd.date_range("2020-01-01", periods=days, freq="D", name="date")
    values = 100.0 + np.arange(days) * 0.2 + 20.0 * np.sin(np.arange(days) * 2 * np.pi / 7)
    return pd.Series(values, index=dates, name="revenue")


def test_training_features_use_only_prior_days() -> None:
    sales = make_sales(80)
    features, targets = build_training_features(sales)

    first_target_date = targets.index[0]
    assert first_target_date == sales.index[28]
    assert features.iloc[0]["lag_1"] == sales.iloc[27]
    assert features.iloc[0]["rolling_mean_7"] == pytest.approx(sales.iloc[21:28].mean())
    assert targets.iloc[0] == sales.iloc[28]


def test_forecast_has_requested_dates_and_nonnegative_values() -> None:
    sales = make_sales()

    result = train_and_forecast(sales, horizon=7)

    assert len(result.future) == 7
    assert result.future.index[0] == sales.index[-1] + pd.Timedelta(days=1)
    assert result.future.index[-1] == sales.index[-1] + pd.Timedelta(days=7)
    assert (result.future >= 0).all()
    assert result.actual.index.min() >= result.split_date
    assert result.mae >= 0
    assert result.rmse >= 0


def test_forecast_rejects_out_of_range_horizon() -> None:
    with pytest.raises(ValueError, match="between 1 and 90"):
        train_and_forecast(make_sales(), horizon=0)
