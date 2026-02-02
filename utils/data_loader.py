import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta


def fetch_stock_data(ticker: str, period_days: int = 730) -> pd.DataFrame:
    """
    Загружает исторические данные по тикеру.
    Возвращает DataFrame с одной колонкой 'Close' (обычный Series).
    """
    try:
        # Загружаем данные
        hist = yf.download(
            ticker, period=f"{period_days}d", auto_adjust=True, progress=False
        )

        if hist.empty:
            raise ValueError(f"No data returned for {ticker}")

        # Обработка мультииндекса (если тикер один, но колонки многоуровневые)
        if isinstance(hist.columns, pd.MultiIndex):
            close_series = hist["Close"].iloc[:, 0]  # берем первый (единственный) тикер
        else:
            close_series = hist["Close"]

        # Создаём чистый DataFrame
        df = close_series.to_frame(name="Close")
        df.index.name = "Date"
        return df

    except Exception as e:
        raise ValueError(f"Ошибка загрузки данных для {ticker}: {str(e)}")
