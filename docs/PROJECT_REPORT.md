# Daily Sales Prediction Using Machine Learning

## Project cover page

**Submitted by:** [Student name]  
**Enrollment / roll number:** [Enrollment number]  
**Programme:** B.Tech, third year, fifth semester  
**Department:** SCE (confirm the official department name used by your institution)  
**Institution:** [College / university]  
**Project guide:** [Faculty guide]  
**Training:** Six-week Data Science training, Sensation Software Solution Pvt. Ltd., Mohali  
**Academic session:** [Academic session]

> Complete the bracketed fields and follow your department's required report template before submitting.

## Abstract

This project develops a daily sales forecasting workflow using real transaction data from the UCI Machine Learning Repository's Online Retail dataset. Invoice-line revenue is calculated as quantity multiplied by unit price, cleaned, and aggregated by day. A Random Forest regression model uses calendar features, previous-day and previous-week sales, and trailing averages to predict daily revenue. Model performance is evaluated on a chronological 20% holdout using mean absolute error (MAE) and root mean squared error (RMSE), and is compared with a seven-day seasonal-naive baseline. A Streamlit dashboard presents the actual data, evaluation metrics, and a recursive forecast for a user-selected horizon. The work demonstrates a reproducible data-to-forecast pipeline while documenting the limitations of a short, single-retailer dataset.

## 1. Introduction

Sales forecasts help businesses plan inventory, staffing, and purchasing. Historical sales patterns can provide useful signals, but forecasts are uncertain and can be affected by promotions, holidays, stock availability, and market changes. This project explores a practical machine-learning workflow using transaction records that are publicly available for study.

The target in this project is **daily revenue in GBP** for the retailer represented in the source dataset. It is not a forecast of every retailer's sales and should not be treated as a guaranteed business outcome.

## 2. Problem statement

Given a retailer's historical daily sales, estimate revenue for upcoming days using only information that would have been available at forecast time. Evaluate the estimates against later observed data and compare them with a simple weekly seasonal baseline.

## 3. Objectives

1. Obtain and document a real, publicly available transaction dataset.
2. Clean invoice-line data and aggregate revenue by calendar day.
3. Construct sales-history and calendar features without using future target values.
4. Evaluate a machine-learning model with chronological, one-day-ahead holdout predictions.
5. Compare model MAE against a seven-day seasonal-naive forecast.
6. Provide an interactive dashboard for inspecting results and forecasting future dates.

## 4. Dataset

**Name:** Online Retail  
**Publisher:** UCI Machine Learning Repository  
**Source:** <https://archive.ics.uci.edu/dataset/352/online+retail>  
**Observed transaction period:** 1 December 2010 to 9 December 2011  
**Raw file:** Excel workbook distributed in the UCI ZIP archive

The data contains invoice numbers, stock codes, product descriptions, quantities, invoice timestamps, unit prices, customer identifiers, and countries. The project computes line revenue as `Quantity × UnitPrice`. It excludes cancellation invoices (invoice numbers beginning with `C`) and rows with missing dates, non-positive quantities, or non-positive prices. Valid line revenue is summed per day; dates with no retained sales are represented as zero.

The original UCI file is downloaded when needed and stored locally in `data/raw/`, which is excluded from Git. Consult the UCI dataset page for the dataset's current terms and attribution requirements.

## 5. Methodology

### 5.1 Feature engineering

For each target date, the model uses:

- Calendar day of week, day of month, month, and day of year.
- Revenue from 1, 7, 14, and 28 days earlier.
- Mean revenue over the previous 7 and 28 days.

All lag and rolling features are derived only from dates before the target date. The rolling windows exclude the date being predicted.

### 5.2 Model

A `RandomForestRegressor` with 250 trees, a maximum depth of 12, and a minimum leaf size of 2 is used. A fixed random seed makes the model reproducible under the same dependency versions and data.

### 5.3 Evaluation

After feature construction, dates are kept in chronological order. The first 80% of feature rows are used for training and the final 20% for evaluation. Each holdout date is predicted from historical features; earlier actual sales remain available when predicting later dates, matching a rolling one-day-ahead use case. No random shuffle is applied.

- **MAE:** average absolute error, in GBP.
- **RMSE:** square root of the average squared error, in GBP; larger errors receive more weight.
- **Baseline:** revenue observed seven days before each holdout date.

After evaluation, a separate model is fitted on all observed feature rows. The future forecast advances one day at a time; each estimated value becomes history for the next forecast day. Therefore, uncertainty can compound over longer horizons.

## 6. Implementation

The project is implemented in Python using pandas for data handling, scikit-learn for regression and metrics, openpyxl for reading the workbook, and Streamlit for the dashboard.

- `sales_prediction/data.py` downloads, validates, cleans, and aggregates the UCI source.
- `sales_prediction/model.py` builds features, performs the chronological evaluation, and forecasts future revenue.
- `app.py` displays the data, holdout metrics, historical chart, and configurable forecast.
- `download_data.py` downloads and validates the data without launching the dashboard.
- `tests/` contains focused checks for cleaning, leakage-safe features, and forecast behavior.

## 7. Results

Results below were measured by running this project against the downloaded UCI dataset:

| Result | Measured value |
|---|---:|
| Daily calendar observations | 374 |
| Data period | 2010-12-01 to 2011-12-09 |
| Total retained revenue | £10,666,684.54 |
| Chronological holdout observations | 70 |
| Model holdout MAE | £12,936.52 |
| Model holdout RMSE | £23,157.96 |
| Seven-day baseline holdout MAE | £14,184.32 |

For this run, the model's holdout MAE was lower than the seven-day baseline MAE. These are historical holdout measurements, not future accuracy guarantees. Results can vary if the input data or library versions change.

## 8. Limitations and responsible interpretation

- The data represents one retailer and approximately one year of transactions.
- It lacks promotions, public holidays, inventory, costs, and external market variables.
- Daily aggregation can hide product-level and customer-level patterns.
- Dates without retained sales are filled with zero, which can affect model behavior.
- The holdout is a one-day-ahead rolling evaluation; the multi-day future forecast is recursive and can accumulate error.
- This educational model should not be used as the sole basis for purchasing, staffing, or financial decisions.

## 9. Conclusion and future work

The project demonstrates a complete, reproducible sales forecasting workflow, from obtaining a real public dataset to presenting a model evaluation and interactive future estimate. The model beat the simple weekly baseline on MAE in the measured holdout, while the error magnitude and data limitations show why forecasts should be compared with baselines and interpreted cautiously.

Possible extensions include evaluation on multiple rolling-origin periods, holiday and promotion features, product-level forecasts, and comparison with additional forecasting methods. Any extension should retain time-aware validation and a clear comparison with simple baselines.

## References

1. Chen, D. (2015). *Online Retail* [Dataset]. UCI Machine Learning Repository. <https://doi.org/10.24432/C5BW33>
2. scikit-learn developers. *RandomForestRegressor documentation*. <https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html>
3. Streamlit. *Documentation*. <https://docs.streamlit.io/>
