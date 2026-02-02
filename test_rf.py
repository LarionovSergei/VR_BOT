from utils.data_loader import fetch_stock_data
from models.ml_model import RandomForestLagModel

df = fetch_stock_data("AAPL", period_days=365)
series = df["Close"]

model = RandomForestLagModel(n_lags=10)
model.fit(series)
metrics = model.evaluate()
print(f"MAPE: {metrics['mape']:.2f}%, RMSE: {metrics['rmse']:.2f}")

# Прогноз на 5 дней (для теста)
last_vals = series.values[-10:]  # последние 10 цен
forecast = model.forecast(steps=5, last_window=last_vals)
print("Прогноз:", forecast)
