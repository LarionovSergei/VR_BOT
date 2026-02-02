import matplotlib

matplotlib.use("Agg")  # важно для работы без GUI (на сервере)
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import pandas as pd
import numpy as np
from io import BytesIO


def plot_forecast(
    historical_series: pd.Series,
    forecast: np.ndarray,
    ticker: str,
    days_history: int = 90,
    forecast_days: int = 30,
) -> BytesIO:
    """
    Строит график: последние `days_history` дней истории + `forecast_days` прогноза.
    Возвращает BytesIO с изображением в формате PNG.
    """
    # Берём последние N дней истории
    hist_recent = historical_series.tail(days_history)
    hist_dates = hist_recent.index
    hist_values = hist_recent.values

    # Даты для прогноза: начиная со следующего дня после последней даты
    last_date = hist_recent.index[-1]
    forecast_dates = [
        last_date + timedelta(days=i) for i in range(1, forecast_days + 1)
    ]

    # Создаём график
    plt.figure(figsize=(12, 6))
    plt.plot(hist_dates, hist_values, label="История", color="blue", linewidth=2)
    plt.plot(
        forecast_dates,
        forecast,
        label="Прогноз",
        color="red",
        linestyle="--",
        linewidth=2,
    )

    plt.title(f"Прогноз цены акций {ticker} на {forecast_days} дней", fontsize=14)
    plt.xlabel("Дата")
    plt.ylabel("Цена, USD")
    plt.legend()
    plt.grid(True, linestyle=":", alpha=0.7)
    plt.xticks(rotation=45)
    plt.tight_layout()

    # Сохраняем в буфер
    buf = BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    plt.close()  # освобождаем память
    buf.seek(0)
    return buf
