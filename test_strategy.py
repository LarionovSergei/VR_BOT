from utils.data_loader import fetch_stock_data
from models.model_selector import ModelSelector
from utils.strategy import calculate_profit, generate_forecast_dates

df = fetch_stock_data("AAPL", period_days=365)
series = df["Close"]
current_price = series.iloc[-1]
last_date = series.index[-1]

selector = ModelSelector(forecast_days=30)
_, _, _, forecast = selector.select_best(series)

dates = generate_forecast_dates(last_date, 30)
result = calculate_profit(
    investment=1000, forecast=forecast, dates=dates, current_price=current_price
)

print("Рекомендация:", result["recommendation"])
print("Прибыль: $", result["profit"], f"({result['profit_pct']}%)")
for t in result["transactions"]:
    print(f"{t['action']} {t['date']} по ${t['price']:.2f}")
