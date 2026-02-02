from utils.data_loader import fetch_stock_data
from models.lstm_model import LSTMModel

df = fetch_stock_data("AAPL", period_days=730)  # LSTM требует много данных
series = df["Close"]

model = LSTMModel(n_lags=30, epochs=20)  # уменьшим эпохи для теста
model.fit(series)
metrics = model.evaluate()
print(f"LSTM — MAPE: {metrics['mape']:.2f}%, RMSE: {metrics['rmse']:.2f}")

# Прогноз
last_vals = series.values[-30:]
forecast = model.forecast(steps=5, last_window=last_vals)
print("Прогноз на 5 дней:", forecast)
