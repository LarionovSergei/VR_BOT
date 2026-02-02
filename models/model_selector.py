import numpy as np
import pandas as pd
from typing import Tuple, Dict, Any, Optional
from models.ml_model import RandomForestLagModel
from models.prophet_model import ProphetModel
from models.lstm_model import LSTMModel


class ModelSelector:
    def __init__(self, forecast_days: int = 30):
        self.forecast_days = forecast_days
        self.models = {
            "RandomForest": RandomForestLagModel(n_lags=10),
            "Prophet": ProphetModel(forecast_horizon_days=forecast_days),
            "LSTM": LSTMModel(n_lags=30, epochs=30),
        }
        self.results = {}
        self.best_model_name = None
        self.best_model = None
        self.best_metrics = None

    def select_best(
        self, series: pd.Series
    ) -> Tuple[Any, str, Dict[str, float], np.ndarray]:
        """
        Обучает все модели, выбирает лучшую по MAPE.
        Возвращает: (модель, имя, метрики, прогноз)
        """
        min_mape = float("inf")
        best_forecast = None

        for name, model in self.models.items():
            try:
                print(f"Обучение модели: {name}")
                model.fit(series)
                metrics = model.evaluate()
                self.results[name] = metrics

                print(f"   → MAPE: {metrics['mape']:.2f}%, RMSE: {metrics['rmse']:.2f}")

                if metrics["mape"] < min_mape:
                    min_mape = metrics["mape"]
                    self.best_model_name = name
                    self.best_model = model
                    self.best_metrics = metrics

            except Exception as e:
                print(f"Ошибка при обучении {name}: {str(e)}")
                continue

        if self.best_model is None:
            raise RuntimeError("Ни одна модель не смогла обучиться!")

        # Генерация прогноза на выбранный период
        # Для моделей, которым нужно окно (RF, LSTM), подготовим его
        # Берем данные с запасом (максимальный лаг = 30 у LSTM)
        last_window = series.values[-30:]
        
        # Вызов forecast унифицирован
        best_forecast = self.best_model.forecast(
            steps=self.forecast_days, 
            last_window=last_window
        )

        return self.best_model, self.best_model_name, self.best_metrics, best_forecast
