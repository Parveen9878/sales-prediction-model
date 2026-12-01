from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from sales_prediction.data import DEFAULT_ARCHIVE, ensure_dataset, load_daily_sales
from sales_prediction.model import train_and_forecast

st.set_page_config(page_title="Daily Sales Prediction", layout="wide")
st.title("Daily Sales Prediction")
st.caption("A real-data forecasting project using the UCI Online Retail transaction dataset.")


@st.cache_data(show_spinner="Downloading and processing the UCI dataset…")
def get_daily_sales(archive_path: str) -> pd.Series:
    return load_daily_sales(Path(archive_path))


try:
    archive = ensure_dataset(DEFAULT_ARCHIVE)
    daily_sales = get_daily_sales(str(archive))
except Exception as error:
    st.error(f"Could not load the real UCI dataset: {error}")
    st.markdown(
        "Check your internet connection and run `python download_data.py`, "
        "then refresh this page."
    )
    st.stop()

with st.sidebar:
    st.header("Forecast settings")
    horizon = st.slider("Days to forecast", min_value=7, max_value=30, value=14)
    st.caption("Source: UCI Machine Learning Repository — Online Retail")

@st.cache_data(show_spinner="Training the model…")
def get_forecast(sales: pd.Series, days: int):
    return train_and_forecast(sales, horizon=days)


try:
    result = get_forecast(daily_sales, horizon)
except ValueError as error:
    st.error(f"The dataset could not be used for forecasting: {error}")
    st.stop()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Valid sales days", f"{len(daily_sales):,}")
col2.metric("Holdout MAE", f"£{result.mae:,.2f}")
col3.metric("Holdout RMSE", f"£{result.rmse:,.2f}")
col4.metric("7-day baseline MAE", f"£{result.baseline_mae:,.2f}")

st.subheader("Historical sales and forecast")
chart = pd.concat(
    {
        "Actual daily revenue": daily_sales,
        "Holdout model prediction": result.predicted,
        "Future forecast": result.future,
    },
    axis=1,
).sort_index()
st.line_chart(chart)

st.subheader("Chronological holdout")
st.write(
    f"Model trained on dates before **{result.split_date:%Y-%m-%d}** and evaluated on "
    f"{len(result.actual):,} later days. Holdout predictions use only sales available "
    "before each prediction; they are not shuffled."
)
if result.mae < result.baseline_mae:
    st.success("The model's holdout MAE is lower than the seven-day seasonal baseline.")
else:
    st.info("The model did not beat the seven-day seasonal baseline on this holdout.")

st.subheader(f"Next {horizon} days")
future_frame = result.future.rename("Predicted revenue (GBP)").to_frame()
future_frame.index.name = "Date"
st.dataframe(future_frame.style.format({"Predicted revenue (GBP)": "£{:,.2f}"}), width="stretch")
st.caption(
    "These are recursive point estimates from historical sales patterns, not guaranteed "
    "results or confidence intervals. The dataset covers one retailer and does not include "
    "promotions, holidays, inventory, or other external drivers."
)
