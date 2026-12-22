# Retail Sales Forecasting using ARIMA, SARIMA and LSTM
# Run in Google Colab or locally. Dataset is included in data/retail_daily_sales.csv.

import os, warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.preprocessing import MinMaxScaler

# TensorFlow is needed only for the LSTM section
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

SEED = 42
np.random.seed(SEED)
tf.random.set_seed(SEED)

# 1. Load data
# In Colab, upload the CSV or place it in the same folder.
DATA_PATH = "data/retail_daily_sales.csv"
if not os.path.exists(DATA_PATH):
    # Colab fallback: upload file manually, or run the notebook version where data is embedded.
    from google.colab import files
    uploaded = files.upload()
    DATA_PATH = next(iter(uploaded.keys()))

df = pd.read_csv(DATA_PATH, parse_dates=["Date"])
df = df.sort_values("Date").drop_duplicates("Date")
df = df.set_index("Date").asfreq("D")
df["Sales"] = df["Sales"].interpolate().clip(lower=0)

print(df.head())
print(df.describe())

# 2. Exploratory Data Analysis
plt.figure(figsize=(14, 4))
plt.plot(df.index, df["Sales"])
plt.title("Daily Retail Sales")
plt.xlabel("Date"); plt.ylabel("Sales")
plt.tight_layout(); plt.show()

df["rolling_7"] = df["Sales"].rolling(7).mean()
df["rolling_30"] = df["Sales"].rolling(30).mean()
plt.figure(figsize=(14, 4))
plt.plot(df["Sales"], alpha=.45, label="Daily sales")
plt.plot(df["rolling_7"], label="7-day mean")
plt.plot(df["rolling_30"], label="30-day mean")
plt.legend(); plt.title("Rolling averages")
plt.tight_layout(); plt.show()

# 3. Chronological train-test split (last 30 days are held out)
y = df["Sales"].astype(float)
HORIZON = 30
train, test = y.iloc[:-HORIZON], y.iloc[-HORIZON:]

# Metrics: MAPE is reported as percentage; guard against zero actual values.
def evaluate(actual, predicted, model_name):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = np.mean(np.abs((actual - predicted) / np.maximum(np.abs(actual), 1e-8))) * 100
    return {"Model": model_name, "MAE": mae, "RMSE": rmse, "MAPE (%)": mape}

results = []
predictions = {}

# 4. ARIMA model
arima = ARIMA(train, order=(5, 1, 0))
arima_fit = arima.fit()
arima_pred = arima_fit.forecast(steps=HORIZON)
predictions["ARIMA"] = arima_pred
results.append(evaluate(test, arima_pred, "ARIMA"))

# 5. SARIMA model - weekly seasonality (m=7 for daily data)
sarima = SARIMAX(
    train,
    order=(1, 1, 1),
    seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False,
    enforce_invertibility=False
)
sarima_fit = sarima.fit(disp=False)
sarima_pred = sarima_fit.forecast(steps=HORIZON)
predictions["SARIMA"] = sarima_pred
results.append(evaluate(test, sarima_pred, "SARIMA"))

# 6. LSTM model - supervised sliding-window learning
LOOK_BACK = 30
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train.to_numpy().reshape(-1, 1))

def make_sequences(values, look_back):
    X, y_seq = [], []
    for i in range(look_back, len(values)):
        X.append(values[i-look_back:i, 0])
        y_seq.append(values[i, 0])
    return np.array(X), np.array(y_seq)

X_train, y_train = make_sequences(train_scaled, LOOK_BACK)
X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))

model = Sequential([
    LSTM(64, return_sequences=True, input_shape=(LOOK_BACK, 1)),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1)
])
model.compile(optimizer="adam", loss="mse")
early_stop = EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)
history = model.fit(
    X_train, y_train,
    epochs=60, batch_size=32,
    validation_split=0.15,
    callbacks=[early_stop],
    shuffle=False,
    verbose=1
)

# Recursive 30-day forecast: each prediction is appended to the next input window.
window = train_scaled[-LOOK_BACK:].flatten().tolist()
lstm_scaled_forecast = []
for _ in range(HORIZON):
    x_input = np.array(window[-LOOK_BACK:]).reshape(1, LOOK_BACK, 1)
    next_scaled = float(model.predict(x_input, verbose=0)[0, 0])
    lstm_scaled_forecast.append(next_scaled)
    window.append(next_scaled)

lstm_pred = scaler.inverse_transform(np.array(lstm_scaled_forecast).reshape(-1, 1)).flatten()
lstm_pred = np.maximum(lstm_pred, 0)
lstm_pred = pd.Series(lstm_pred, index=test.index)
predictions["LSTM"] = lstm_pred
results.append(evaluate(test, lstm_pred, "LSTM"))

# 7. Compare models
comparison = pd.DataFrame(results).sort_values("RMSE")
print("\nModel comparison (lower is better):")
print(comparison.to_string(index=False))

# 8. Plot test period forecasts
plt.figure(figsize=(14, 5))
plt.plot(test.index, test.values, label="Actual", linewidth=2)
for name, pred in predictions.items():
    plt.plot(test.index, np.asarray(pred), label=name)
plt.title("Actual vs Forecasted Retail Sales (30-day test period)")
plt.xlabel("Date"); plt.ylabel("Sales")
plt.legend(); plt.tight_layout(); plt.show()

# 9. Refit selected statistical models on full data and forecast next 30 days.
# LSTM is retrained on all available observations for the final future forecast.
future_dates = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=30, freq="D")
final_sarima = SARIMAX(
    y, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7),
    enforce_stationarity=False, enforce_invertibility=False
).fit(disp=False)
future_sarima = final_sarima.forecast(30)

all_scaled = scaler.fit_transform(y.to_numpy().reshape(-1, 1))
X_all, y_all = make_sequences(all_scaled, LOOK_BACK)
X_all = X_all.reshape((X_all.shape[0], X_all.shape[1], 1))
final_lstm = Sequential([
    LSTM(64, return_sequences=True, input_shape=(LOOK_BACK, 1)),
    Dropout(0.2),
    LSTM(32),
    Dropout(0.2),
    Dense(16, activation="relu"),
    Dense(1)
])
final_lstm.compile(optimizer="adam", loss="mse")
final_lstm.fit(X_all, y_all, epochs=30, batch_size=32, shuffle=False, verbose=0)

window = all_scaled[-LOOK_BACK:].flatten().tolist()
future_lstm_scaled = []
for _ in range(30):
    next_scaled = float(final_lstm.predict(
        np.array(window[-LOOK_BACK:]).reshape(1, LOOK_BACK, 1), verbose=0
    )[0, 0])
    future_lstm_scaled.append(next_scaled)
    window.append(next_scaled)
future_lstm = scaler.inverse_transform(
    np.array(future_lstm_scaled).reshape(-1, 1)
).flatten()
future_lstm = np.maximum(future_lstm, 0)

future_df = pd.DataFrame({
    "Date": future_dates,
    "SARIMA_Forecast": np.asarray(future_sarima),
    "LSTM_Forecast": future_lstm
})
future_df.to_csv("future_30_day_sales_forecast.csv", index=False)
print("\nNext 30 days forecast:")
print(future_df.head(10).to_string(index=False))

plt.figure(figsize=(14, 5))
plt.plot(y.iloc[-90:], label="Last 90 days actual")
plt.plot(future_dates, future_sarima, label="SARIMA forecast")
plt.plot(future_dates, future_lstm, label="LSTM forecast")
plt.title("Next 30 Days Retail Sales Forecast")
plt.xlabel("Date"); plt.ylabel("Sales")
plt.legend(); plt.tight_layout(); plt.show()

comparison.to_csv("model_comparison.csv", index=False)
print("\nSaved: model_comparison.csv and future_30_day_sales_forecast.csv")
