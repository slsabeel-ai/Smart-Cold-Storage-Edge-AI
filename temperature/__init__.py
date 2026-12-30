"""
Temperature Analysis and Prediction Module

This package provides:
1. Temperature monitoring and anomaly detection (monitoring.py)
2. Temperature prediction using MLP regressor (train_regressor.py)
"""

from .monitoring import (
    AlertSeverity,
    TemperatureReading,
    TemperatureAlert,
    TemperatureMonitor,
)
from .train_regressor import (
    MLP,
    TemperatureRegressorTrainer,
    create_synthetic_dataset,
    train_temperature_model,
)

__all__ = [
    # Monitoring
    "AlertSeverity",
    "TemperatureReading",
    "TemperatureAlert",
    "TemperatureMonitor",
    # Regression
    "MLP",
    "TemperatureRegressorTrainer",
    "create_synthetic_dataset",
    "train_temperature_model",
]
