from utils.data_loader import fetch_stock_data
from models.model_selector import ModelSelector
from utils.visualizer import plot_forecast

df = fetch_stock_data("AAPL", period_days=365)
series = df["Close"]

# Получаем прогноз
selector = ModelSelector(forecast_days=30)
_, _, _, forecast = selector.select_best(series)

# Строим график
buf = plot_forecast(series, forecast, "AAPL")

# Сохраняем для проверки
with open("forecast_test.png", "wb") as f:
    f.write(buf.getbuffer())

print("✅ График сохранён как forecast_test.png")
