import yfinance as yf
import pandas as pd


def test_yfinance():
    print("Запрашиваем данные для AAPL...")
    data = yf.download("AAPL", period="5d", auto_adjust=True, progress=False)

    if data.empty:
        print("ОШИБКА: Получен пустой DataFrame.")
        return False

    # Упрощаем: оставляем только Close как обычную колонку
    if isinstance(data.columns, pd.MultiIndex):
        # Берём Close по первому (и единственному) тикеру
        close_series = data["Close"].iloc[:, 0]  # первый столбец под 'Close'
    else:
        close_series = data["Close"]

    print("Успешно получены данные:")
    print(close_series.tail(3))
    print(f"Последняя цена закрытия: ${close_series.iloc[-1]:.2f}")
    return True


if __name__ == "__main__":
    test_yfinance()
