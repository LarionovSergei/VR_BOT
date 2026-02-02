from abc import ABC, abstractmethod
import pandas as pd
import numpy as np
from typing import Dict, Any, Tuple

class BaseModel(ABC):
    """
    Abstract base class for all prediction models.
    Enforces a consistent interface for fitting, evaluating, and forecasting.
    """

    @abstractmethod
    def fit(self, series: pd.Series) -> None:
        """
        Train the model on the provided time series data.
        
        Args:
            series (pd.Series): Time series data (prices).
        """
        pass

    @abstractmethod
    def evaluate(self) -> Dict[str, Any]:
        """
        Evaluate the model on the test set.
        
        Returns:
            Dict[str, Any]: Dictionary containing metrics (e.g., 'rmse', 'mape', 'y_pred', 'y_true').
        """
        pass

    @abstractmethod
    def forecast(self, steps: int = 30, last_window: Any = None) -> np.ndarray:
        """
        Generate a forecast for future steps.
        
        Args:
            steps (int): Number of days to forecast.
            last_window (Any, optional): Data needed for recursive forecasting (e.g., last N values).
                                         Specific to the model implementation.
            
        Returns:
            np.ndarray: Array of forecasted values.
        """
        pass
