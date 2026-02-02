import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from typing import Tuple, Dict, Any, Optional
from models.base import BaseModel


class LSTMModel(BaseModel):
    def __init__(self, n_lags: int = 30, epochs: int = 50, batch_size: int = 32):
        self.n_lags = n_lags
        self.epochs = epochs
        self.batch_size = batch_size
        self.model = None
        self.scaler = MinMaxScaler()
        self.is_fitted = False
        self.X_test_raw = None
        self.y_test_raw = None
        self.test_data = None

    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Создаёт последовательности: X — окно из n_lags, y — следующее значение."""
        X, y = [], []
        for i in range(self.n_lags, len(data)):
            X.append(data[i - self.n_lags : i])
            y.append(data[i])
        return np.array(X), np.array(y)

    def fit(self, series: pd.Series) -> None:
        """
        Обучение модели LSTM.
        """
        # Нормализация
        values = series.values.reshape(-1, 1)
        scaled_values = self.scaler.fit_transform(values).flatten()

        # Разделение на train/test (80/20)
        split_idx = int(len(scaled_values) * 0.8)
        train_data = scaled_values[:split_idx]
        test_data = scaled_values[split_idx:]

        # Создание последовательностей
        X_train, y_train = self._create_sequences(train_data)
        X_test, y_test = self._create_sequences(test_data)

        # Сохраняем для оценки
        self.X_test_raw = X_test
        self.y_test_raw = y_test
        self.test_data = test_data

        # Изменение формы для LSTM: [samples, timesteps, features]
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1], 1))
        # X_test будет сформирован в evaluate

        # Построение модели
        self.model = Sequential(
            [
                LSTM(50, return_sequences=True, input_shape=(self.n_lags, 1)),
                Dropout(0.2),
                LSTM(50, return_sequences=False),
                Dropout(0.2),
                Dense(25),
                Dense(1),
            ]
        )

        self.model.compile(optimizer=Adam(learning_rate=0.001), loss="mse")

        # Обучение
        self.model.fit(
            X_train, y_train, batch_size=self.batch_size, epochs=self.epochs, verbose=0
        )

        self.is_fitted = True

    def evaluate(self) -> Dict[str, Any]:
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")

        # Прогноз на тестовых данных
        X_test = self.X_test_raw.reshape((self.X_test_raw.shape[0], self.n_lags, 1))
        y_pred_scaled = self.model.predict(X_test, verbose=0).flatten()
        y_true_scaled = self.y_test_raw

        # Обратное масштабирование
        y_pred = self.scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
        y_true = self.scaler.inverse_transform(y_true_scaled.reshape(-1, 1)).flatten()

        rmse = np.sqrt(mean_squared_error(y_true, y_pred))
        mape = mean_absolute_percentage_error(y_true, y_pred) * 100

        return {
            "model_name": "LSTM",
            "rmse": rmse,
            "mape": mape,
            "y_pred": y_pred,
            "y_true": y_true,
        }

    def forecast(self, steps: int = 30, last_window: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Рекурсивный прогноз на `steps` шагов.
        last_window: последние n_lags значений (не масштабированные!).
        Если None, то берем из последних данных обучения (не реализовано явно здесь, лучше передавать).
        """
        if not self.is_fitted:
            raise ValueError("Модель не обучена!")
        
        if last_window is None:
             raise ValueError("Для LSTM требуется last_window (последние n_lags значений)")

        # Нормализуем последние значения
        last_window_scaled = self.scaler.transform(last_window.reshape(-1, 1)).flatten()
        current_input = last_window_scaled.copy()
        predictions_scaled = []

        for _ in range(steps):
            # Подготовка входа
            x = current_input[-self.n_lags :].reshape((1, self.n_lags, 1))
            pred_scaled = self.model.predict(x, verbose=0)[0, 0]
            predictions_scaled.append(pred_scaled)

            # Обновляем окно
            current_input = np.append(current_input, pred_scaled)

        # Обратное масштабирование
        predictions_scaled = np.array(predictions_scaled).reshape(-1, 1)
        predictions = self.scaler.inverse_transform(predictions_scaled).flatten()
        return predictions
