# Daily Sales Prediction

An end-to-end B.Tech project that trains and evaluates a daily sales forecasting model on the **real UCI Online Retail transaction dataset**. It aggregates actual UK online-retail transactions into daily revenue, compares a machine-learning forecast with a seasonal-naive baseline, and presents the results in an interactive Streamlit dashboard.

> **Dataset note:** the dataset is downloaded from UCI when you first run the project. No fabricated sales dataset or pre-filled prediction results are used. The downloaded source file is kept locally and excluded from Git.

## Project profile

- **Student:** B.Tech, third year, fifth semester (SCE, as provided)
- **Training:** Six-week Data Science training with Sensation Software Solution Pvt. Ltd., Mohali
- **Project:** Daily Sales Prediction using Machine Learning
- **Dataset:** UCI Machine Learning Repository — Online Retail

Personal details such as your name, university, enrollment number, and faculty guide are intentionally left out; add them only if your submission requires them.

## What it does

1. Downloads the original UCI Excel dataset on first run.
2. Cleans transaction records and aggregates positive-quantity, positive-price sales into daily revenue in GBP.
3. Builds date, lagged-sales, and trailing-average features using **past data only**.
4. Trains a Random Forest regressor and evaluates it on a chronological holdout period.
5. Compares its holdout MAE with a seven-day seasonal-naive forecast.
6. Forecasts the next 7–30 days recursively and shows historical sales, holdout predictions, and future predictions in a dashboard.

The evaluation is a one-day-ahead rolling backtest: each holdout prediction can use actual sales from earlier dates, as would be available when making the next day's forecast. The future forecast is recursive, so each predicted day feeds into the next. The holdout result is not a guarantee of future accuracy.

## Dataset and attribution

The project uses the **Online Retail** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail). It contains real transactions from a UK-based, non-store online retailer between **1 December 2010 and 9 December 2011**. The project computes revenue as `Quantity × UnitPrice`, excludes cancelled invoices and non-positive quantities/prices, and fills calendar days without recorded sales with zero.

The source archive is downloaded from UCI's public dataset endpoint. Please check the [UCI dataset page](https://archive.ics.uci.edu/dataset/352/online+retail) for dataset details and usage terms before redistributing the data.

## Quick start

Requires Python 3.10 or later.

```bash
git clone https://github.com/Parveen9878/sales-prediction-model.git
cd sales-prediction-model
python -m venv .venv
```

Activate the virtual environment:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Install dependencies, download the dataset, and launch the app:

```bash
python -m pip install -r requirements.txt
python download_data.py
streamlit run app.py
```

On the first run, the download script saves the original archive under `data/raw/`. The dashboard also downloads it automatically if it is missing. The first download requires an internet connection.

## Tests

```bash
python -m pip install -r requirements-dev.txt
python -m pytest
```

The tests use small in-memory fixtures to check data cleaning and forecast behavior; the application itself downloads and uses the real UCI dataset.

## Project report

An editable, dataset-specific report draft is available in [`docs/PROJECT_REPORT.md`](docs/PROJECT_REPORT.md). Fill in the student and institution details and adapt the format to your department's submission requirements.

## Repository layout

```text
.
├── app.py                         # Streamlit dashboard
├── download_data.py               # Fetch and verify the UCI dataset
├── sales_prediction/
│   ├── data.py                    # Download, validate, clean, aggregate
│   └── model.py                   # Features, time split, model and forecast
├── tests/
│   ├── test_data.py
│   └── test_model.py
├── requirements.txt
└── requirements-dev.txt
```

## Method and limitations

- **Target:** daily transaction revenue in GBP (not units sold or a store-level target).
- **Model:** `RandomForestRegressor` with calendar, sales-lag, and trailing-mean features.
- **Validation:** chronological 80/20 split; the final holdout is not shuffled.
- **Reference forecast:** revenue from seven days earlier.
- **Metrics:** mean absolute error (MAE) and root mean squared error (RMSE), reported in GBP.
- **Data limits:** one retailer and roughly one year of historical transactions. The dataset does not represent every business, and its short history limits long-term seasonality analysis.
- **Forecast limits:** no promotions, holidays, inventory, costs, or external factors are included. Predicted revenue is constrained to be non-negative. Forecasts are educational estimates, not financial advice or a guarantee of sales.

## Suggested project-demo outline

1. Explain the business question and identify the UCI dataset as the source.
2. Show how raw invoice lines are cleaned and aggregated into daily revenue.
3. Explain why the chronological holdout avoids random-shuffle leakage.
4. Compare the model's holdout MAE to the seven-day baseline.
5. Demonstrate how changing the forecast horizon affects the recursive forecast.
6. Discuss limitations and possible next steps, such as adding calendar events or testing additional forecasting models.
