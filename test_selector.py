from utils.data_loader import fetch_stock_data
from models.model_selector import ModelSelector

df = fetch_stock_data("AAPL", period_days=730)
series = df["Close"]

selector = ModelSelector(forecast_days=30)
best_model, name, metrics, forecast = selector.select_best(series)

print("\n🏆 Лучшая модель:", name)
print(f"MAPE: {metrics['mape']:.2f}%, RMSE: {metrics['rmse']:.2f}")
print("Прогноз на 30 дней:", forecast[:5], "...")  # первые 5 дней
