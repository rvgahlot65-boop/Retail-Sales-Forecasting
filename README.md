# Retail Sales Forecasting using ARIMA, SARIMA and LSTM

**NIELIT Artificial Intelligence Project**

## Project overview
This project forecasts daily retail sales using three time-series approaches:
- ARIMA: non-seasonal statistical forecasting baseline.
- SARIMA: statistical forecasting with weekly seasonality.
- LSTM: recurrent neural network that learns patterns from a sliding window.

The project uses a chronological 30-day holdout set and compares models using MAE, RMSE and MAPE. It then generates a 30-day future forecast.

## Dataset
`data/retail_daily_sales.csv` contains 1,095 daily records from 2022-01-01 to 2024-12-29.
**Important:** this is a synthetic teaching dataset generated with a trend, weekly pattern, annual pattern, and random noise. It is not actual business data. Replace it with authorized real sales data before making operational decisions.

Columns:
- `Date`: daily date
- `Sales`: daily sales amount in illustrative currency units

## Run in Google Colab (mobile-friendly)
1. Download and extract this project ZIP.
2. Open https://colab.research.google.com/
3. Choose **Upload** and upload `notebooks/Retail_Sales_Forecasting_ARIMA_SARIMA_LSTM.ipynb`.
4. Upload `data/retail_daily_sales.csv` when the notebook asks for it, if it is not already in the Colab working folder.
5. Run cells from top to bottom. The first cell installs required packages.
6. At the end, download `model_comparison.csv` and `future_30_day_sales_forecast.csv` from Colab's Files panel.

## Run locally
```bash
pip install -r requirements.txt
python retail_sales_forecasting.py
```
Place the `data` folder beside the Python script.

## Outputs
- Forecast comparison plot
- `model_comparison.csv` (MAE, RMSE, MAPE)
- `future_30_day_sales_forecast.csv`
- 30-day forecast visualization

## Methodology
1. Data loading, sorting, duplicate removal and missing-value interpolation.
2. Exploratory analysis and rolling averages.
3. Last 30 days held out for testing; earlier dates used for training.
4. Fit ARIMA(5,1,0).
5. Fit SARIMA(1,1,1)(1,1,1,7), using weekly seasonality for daily data.
6. Train LSTM on 30-day input sequences, with scaling and early stopping.
7. Compare error metrics and create future forecasts.

## Limitations
- Synthetic data cannot establish real-world forecasting performance.
- The selected ARIMA/SARIMA orders are educational baseline choices, not guaranteed optimal.
- Recursive LSTM forecasts can accumulate error.
- Real retail demand can be affected by promotions, holidays, stock-outs, price changes and external events. Add those features for a production-grade system.


## Academic submission details
- Student: Ravinder
- Course: AI Development Associate
- Institute: National Institute of Electronics & Information Technology (NIELIT)
- Submitted to: Mr. Shivlok Singh
- Submission date: 22 December 2026

See the accompanying PDF report for project explanation, methodology, model theory, viva questions and submission checklist.
