from utils.data_loader import fetch_stock_data
from models.prophet_model import ProphetModel

df = fetch_stock_data("AAPL", period_days=365)
series = df["Close"]

model = ProphetModel(forecast_horizon_days=30)
model.fit(series)
metrics = model.evaluate()
print(f"Prophet — MAPE: {metrics['mape']:.2f}%, RMSE: {metrics['rmse']:.2f}")

forecast = model.forecast(steps=5)
print("Прогноз на 5 дней:", forecast)
