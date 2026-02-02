import pandas as pd
import numpy as np
from prophet import Prophet
from sklearn.metrics import mean_squared_error
from typing import Dict, Any, Optional
from models.base import BaseModel


class ProphetModel(BaseModel):
    def __init__(self, forecast_horizon_days: int = 30):
        self.forecast_horizon = forecast_horizon_days
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
            interval_width=0.95,
        )
        self.is_fitted = False
        self.train_df = None
        self.test_df = None

    def _prepare_prophet_df(self, series: pd.Series) -> pd.DataFrame:
        """Преобразует Series в формат Prophet: колонки ds (дата), y (значение)."""
        df = series.reset_index()
        df.columns = ["ds", "y"]
        df["ds"] = pd.to_datetime(df["ds"])
        return df

    def fit(self, series: pd.Series) -> None:
        df = self._prepare_prophet_df(series)

        # Разделение на train/test (оставим последние `forecast_horizon_days` для теста)
        split_idx = len(df) - self.forecast_horizon
        if split_idx <= 0:
            raise ValueError("Недостаточно данных для разделения train/test")

        self.train_df = df.iloc[:split_idx].copy()
        self.test_df = df.iloc[split_idx:].copy()

        # Prophet требует сброс индекса
        self.model.fit(self.train_df.reset_index(drop=True))
        self.is_fitted = True

    def evaluate(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")

        # Прогнозируем на период теста
        future_test = self.test_df[["ds"]].copy()
        forecast_test = self.model.predict(future_test)

        y_true = self.test_df["y"].values
        y_pred = forecast_test["yhat"].values

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100

        return {
            "model_name": "Prophet",
            "rmse": rmse,
            "mape": mape,
            "y_pred": y_pred,
            "y_true": y_true,
            "forecast_test": forecast_test,
        }

    def forecast(self, steps: int = 30, last_window: Optional[Any] = None) -> np.ndarray:
        """Прогноз на `steps` дней вперёд от последней даты в train. 
           last_window ignored for Prophet."""
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")

        # Создаём будущие даты
        last_date = self.train_df["ds"].max()
        future_dates = pd.date_range(
            start=last_date + pd.Timedelta(days=1), periods=steps, freq="D"
        )
        future_df = pd.DataFrame({"ds": future_dates})

        forecast = self.model.predict(future_df)
        return forecast["yhat"].values
