"""
Temperature Monitoring and Anomaly Detection Module

This module provides real-time temperature monitoring, anomaly detection,
and alert generation for the cold storage system.

Features:
- Continuous temperature tracking with statistical analysis
- Anomaly detection using Z-score and isolation
- Temperature trend analysis
- Severity-based alert system
- CSV export for records
"""

import csv
from dataclasses import dataclass, asdict, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


class AlertSeverity(Enum):
    """Alert severity levels."""
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    
    def __str__(self) -> str:
        return self.value
    
    def __lt__(self, other):
        """Compare severity levels."""
        severity_order = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}
        return severity_order[self.value] < severity_order[other.value]
    
    def __le__(self, other):
        severity_order = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}
        return severity_order[self.value] <= severity_order[other.value]
    
    def __gt__(self, other):
        severity_order = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}
        return severity_order[self.value] > severity_order[other.value]
    
    def __ge__(self, other):
        severity_order = {"INFO": 0, "WARNING": 1, "CRITICAL": 2}
        return severity_order[self.value] >= severity_order[other.value]


@dataclass
class TemperatureReading:
    """Single temperature measurement with context."""
    timestamp: float
    temperature: float
    vehicle_size: Optional[str] = None
    door_duration: float = 0.0
    predicted_delta: Optional[float] = None
    ambient_temp: Optional[float] = None
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)


@dataclass
class TemperatureAlert:
    """Temperature alert."""
    timestamp: float
    severity: AlertSeverity
    message: str
    reading: Optional[TemperatureReading] = None
    anomaly_score: float = 0.0
    
    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return {
            'timestamp': self.timestamp,
            'severity': str(self.severity),
            'message': self.message,
            'anomaly_score': self.anomaly_score,
            'reading': self.reading.to_dict() if self.reading else None
        }


class TemperatureMonitor:
    """
    Monitor cold storage temperature with anomaly detection and alerts.
    
    Provides:
    - Real-time temperature statistics (mean, std, min, max)
    - Anomaly detection using Z-score and isolation
    - Temperature trend analysis
    - Alert generation and management
    - CSV export functionality
    """
    
    def __init__(
        self,
        window_size: int = 20,
        z_threshold: float = 3.0,
        stability_threshold: float = 0.6
    ):
        """
        Initialize temperature monitor.
        
        Args:
            window_size: Number of readings for rolling statistics
            z_threshold: Z-score threshold for anomaly detection
            stability_threshold: Coefficient of variation threshold for stability
        """
        self.window_size = window_size
        self.z_threshold = z_threshold
        self.stability_threshold = stability_threshold
        self.base_upper_threshold = -10.0
        self.base_lower_threshold = -20.0
        self.dynamic_threshold_factor = 0.05
        self.day_offset = 1.0
        self.night_offset = -0.5
        self.cooling_set_point = -18.0
        self.recovery_window_seconds = 900.0
        
        self.readings: List[TemperatureReading] = []
        self.alerts: List[TemperatureAlert] = []
        self.anomaly_indices: List[int] = []
        self.prolonged_exposure_events: List[Dict] = []
    
    def add_reading(self, reading: TemperatureReading) -> None:
        """
        Add temperature reading and perform analysis.
        
        Args:
            reading: Temperature reading to add
        """
        self.readings.append(reading)
        
        # Perform anomaly detection
        self._detect_anomaly(reading)
    
    def _detect_anomaly(self, reading: TemperatureReading) -> None:
        """
        Detect anomalies in temperature reading.
        
        Args:
            reading: Temperature reading to analyze
        """
        if len(self.readings) < 2:
            return
        
        # Get recent readings for statistics
        recent_temps = [r.temperature for r in self.readings[-self.window_size:]]
        
        if len(recent_temps) < 2:
            return
        
        mean_temp = np.mean(recent_temps)
        std_temp = np.std(recent_temps)
        
        # Z-score anomaly detection
        if std_temp > 0:
            z_score = abs((reading.temperature - mean_temp) / std_temp)
            is_anomaly = z_score > self.z_threshold
        else:
            is_anomaly = False
        
        # Generate alert if anomaly detected
        if is_anomaly:
            self.anomaly_indices.append(len(self.readings) - 1)
            alert = TemperatureAlert(
                timestamp=reading.timestamp,
                severity=AlertSeverity.WARNING,
                message=f"Temperature anomaly detected: {reading.temperature:.1f}°C (Z-score: {z_score:.2f})",
                reading=reading,
                anomaly_score=z_score
            )
            self.alerts.append(alert)
        
        ambient_temp = reading.ambient_temp if reading.ambient_temp is not None else 15.0
        upper_threshold, lower_threshold = self.calculate_dynamic_thresholds(reading.timestamp, ambient_temp)
        
        if reading.temperature > upper_threshold:
            alert = TemperatureAlert(
                timestamp=reading.timestamp,
                severity=AlertSeverity.CRITICAL,
                message=(
                    f"CRITICAL: Temperature too high: {reading.temperature:.1f}°C "
                    f"(threshold: {upper_threshold:.1f}°C)"
                ),
                reading=reading,
                anomaly_score=max(z_score, 1.0)
            )
            self.alerts.append(alert)
        elif reading.temperature < lower_threshold:
            alert = TemperatureAlert(
                timestamp=reading.timestamp,
                severity=AlertSeverity.WARNING,
                message=(
                    f"WARNING: Temperature very low: {reading.temperature:.1f}°C "
                    f"(threshold: {lower_threshold:.1f}°C)"
                ),
                reading=reading,
                anomaly_score=0.8
            )
            self.alerts.append(alert)
    
    def get_status_summary(self) -> Dict:
        """
        Get current monitoring status summary.
        
        Returns:
            Dictionary with current statistics and status
        """
        if not self.readings:
            return {
                'status': 'NO_DATA',
                'current_temp': None,
                'mean_temp': None,
                'std_temp': None,
                'min_temp': None,
                'max_temp': None,
                'stability_score': None,
                'recent_anomalies': 0,
                'alert_count': 0
            }
        
        recent_temps = [r.temperature for r in self.readings[-self.window_size:]]
        current_temp = self.readings[-1].temperature
        mean_temp = np.mean(recent_temps)
        std_temp = np.std(recent_temps)
        min_temp = np.min(recent_temps)
        max_temp = np.max(recent_temps)
        
        # Calculate stability score (1.0 = stable, 0.0 = unstable)
        if mean_temp != 0:
            cv = std_temp / abs(mean_temp)
            stability_score = max(0.0, 1.0 - cv)
        else:
            stability_score = 1.0
        
        # Determine status
        if stability_score < 0.3:
            status = 'UNSTABLE'
        elif current_temp > -10.0:
            status = 'CRITICAL'
        elif current_temp < -20.0:
            status = 'WARNING_LOW'
        else:
            status = 'NORMAL'
        
        # Count recent anomalies
        recent_anomalies = sum(
            1 for i in self.anomaly_indices
            if len(self.readings) - i <= self.window_size
        )
        
        dynamic_thresholds = self.calculate_dynamic_thresholds(
            self.readings[-1].timestamp,
            self.readings[-1].ambient_temp if self.readings[-1].ambient_temp is not None else 15.0
        )
        cooling_efficiency = self.calculate_cooling_efficiency_score(
            set_point=self.cooling_set_point,
            max_recovery_seconds=self.recovery_window_seconds
        )
        
        return {
            'status': status,
            'current_temp': float(current_temp),
            'mean_temp': float(mean_temp),
            'std_temp': float(std_temp),
            'min_temp': float(min_temp),
            'max_temp': float(max_temp),
            'stability_score': float(stability_score),
            'recent_anomalies': recent_anomalies,
            'alert_count': len(self.alerts),
            'dynamic_thresholds': {
                'upper': float(dynamic_thresholds[0]),
                'lower': float(dynamic_thresholds[1])
            },
            'cooling_efficiency_score': float(cooling_efficiency),
            'prolonged_exposures': len(self.prolonged_exposure_events)
        }
    
    def analyze_batch(self, readings: List[TemperatureReading]) -> Dict:
        """
        Analyze a batch of readings.
        
        Args:
            readings: List of temperature readings
        
        Returns:
            Batch analysis results
        """
        for reading in readings:
            self.add_reading(reading)
        
        return self.get_status_summary()

    def record_prolonged_exposure(
        self,
        duration_seconds: float,
        threshold_seconds: float,
        timestamp: Optional[float] = None
    ) -> None:
        """
        Record a prolonged exposure event and generate an alert.
        """
        timestamp = timestamp if timestamp is not None else datetime.now().timestamp()
        event = {
            'duration_seconds': duration_seconds,
            'threshold_seconds': threshold_seconds,
            'timestamp': timestamp
        }
        self.prolonged_exposure_events.append(event)
        
        if duration_seconds > threshold_seconds:
            alert = TemperatureAlert(
                timestamp=timestamp,
                severity=AlertSeverity.WARNING,
                message=(
                    f"Prolonged exposure detected: {duration_seconds:.0f}s "
                    f"(threshold: {threshold_seconds:.0f}s)"
                ),
                reading=self.readings[-1] if self.readings else None,
                anomaly_score=0.0
            )
            self.alerts.append(alert)

    def calculate_dynamic_thresholds(
        self,
        timestamp: float,
        ambient_temp: float = 15.0
    ) -> Tuple[float, float]:
        """
        Calculate dynamic safety thresholds based on time of day and ambient temperature.
        """
        hour = datetime.fromtimestamp(timestamp).hour
        day_modifier = self.day_offset if 6 <= hour < 18 else self.night_offset
        ambient_offset = (ambient_temp - 15.0) * self.dynamic_threshold_factor
        upper_threshold = self.base_upper_threshold + day_modifier + ambient_offset
        lower_threshold = self.base_lower_threshold + day_modifier + ambient_offset
        return float(upper_threshold), float(lower_threshold)

    def calculate_cooling_efficiency_score(
        self,
        set_point: float = -18.0,
        max_recovery_seconds: float = 900.0
    ) -> float:
        """
        Calculate a cooling efficiency score based on recovery to the set point.
        """
        if len(self.readings) < 2:
            return 0.0

        departure_index = None
        for idx in range(len(self.readings) - 1, 0, -1):
            if self.readings[idx].vehicle_size is None and self.readings[idx - 1].vehicle_size is not None:
                departure_index = idx
                break

        if departure_index is None:
            return 0.0

        departure_time = self.readings[departure_index].timestamp
        for reading in self.readings[departure_index:]:
            if reading.temperature <= set_point + 0.5:
                recovery_time = reading.timestamp - departure_time
                score = 1.0 - min(1.0, recovery_time / max_recovery_seconds)
                return float(max(0.0, score))

        return 0.0

    def get_alerts_by_severity(self, severity: AlertSeverity) -> List[TemperatureAlert]:
        """
        Get alerts of specific severity level.
        
        Args:
            severity: Alert severity to filter by
        
        Returns:
            List of alerts with specified severity
        """
        return [a for a in self.alerts if a.severity == severity]
    
    def export_readings_csv(self, filepath: Path) -> None:
        """
        Export all readings to CSV.
        
        Args:
            filepath: Output file path
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        if not self.readings:
            return
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'timestamp', 'temperature', 'vehicle_size', 'door_duration', 'predicted_delta', 'ambient_temp'
            ])
            writer.writeheader()
            for reading in self.readings:
                writer.writerow({
                    'timestamp': reading.timestamp,
                    'temperature': reading.temperature,
                    'vehicle_size': reading.vehicle_size or 'N/A',
                    'door_duration': reading.door_duration,
                    'predicted_delta': reading.predicted_delta or 'N/A',
                    'ambient_temp': reading.ambient_temp if reading.ambient_temp is not None else 'N/A'
                })
    
    def export_alerts_csv(self, filepath: Path) -> None:
        """
        Export all alerts to CSV.
        
        Args:
            filepath: Output file path
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        if not self.alerts:
            return
        
        with open(filepath, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=[
                'timestamp', 'severity', 'message', 'anomaly_score'
            ])
            writer.writeheader()
            for alert in self.alerts:
                writer.writerow({
                    'timestamp': alert.timestamp,
                    'severity': str(alert.severity),
                    'message': alert.message,
                    'anomaly_score': alert.anomaly_score
                })
    
    def get_trend_analysis(self) -> Dict:
        """
        Analyze temperature trend.
        
        Returns:
            Trend analysis with direction and rate
        """
        if len(self.readings) < 2:
            return {'trend': 'INSUFFICIENT_DATA'}
        
        recent_temps = [r.temperature for r in self.readings[-self.window_size:]]
        
        # Simple linear trend: compare first half to second half
        mid = len(recent_temps) // 2
        first_half_mean = np.mean(recent_temps[:mid])
        second_half_mean = np.mean(recent_temps[mid:])
        
        delta = second_half_mean - first_half_mean
        
        if abs(delta) < 0.1:
            trend = 'STABLE'
        elif delta > 0:
            trend = 'WARMING'
        else:
            trend = 'COOLING'
        
        return {
            'trend': trend,
            'delta_temp': float(delta),
            'rate_per_reading': float(delta / len(recent_temps))
        }


__all__ = [
    "AlertSeverity",
    "TemperatureReading",
    "TemperatureAlert",
    "TemperatureMonitor",
]
