"""Integrated Pipeline: Connects all 4 models in a modular system.

Architecture:
    Frame (Camera Input)
        ↓
    [Model 1: Vehicle Detection] → Detection(s): (box, confidence)
        ↓
    [Model 2: Size Estimation] → Vehicle Size: 'small', 'medium', 'large'
        ↓
    [Model 3: Temperature Prediction] → Predicted ΔT
        ↓
    [Model 4: Temperature Monitoring] → Health Metrics, Alerts, Analysis

All components are decoupled and can be tested independently or end-to-end.
"""
import torch
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
from dataclasses import dataclass, asdict
import json
from datetime import datetime

try:
    import cv2
except ImportError:
    cv2 = None

# Import individual models
from cold_storage.detection.model import build_detection_model
from cold_storage.size_estimator import estimate_size_from_box
from temperature.train_regressor import MLP
from temperature.monitoring import TemperatureMonitor, TemperatureReading, AlertSeverity


@dataclass
class PipelineFrame:
    """Single frame processed through the pipeline."""
    frame_id: int
    timestamp: float
    image: Optional[np.ndarray] = None
    enhanced_image: Optional[np.ndarray] = None
    detections: Optional[List[Dict]] = None  # From Model 1
    vehicle_size: Optional[str] = None  # From Model 2
    predicted_delta_temp: Optional[float] = None  # From Model 3
    current_temp: Optional[float] = None  # External sensor
    ambient_temp: Optional[float] = None
    behavior_metrics: Optional[Dict] = None
    analysis: Optional[Dict] = None  # From Model 4


@dataclass
class PipelineConfig:
    """Configuration for the integrated pipeline."""
    # Model 1: Detection
    detection_model_path: str = "detection_model.pth"
    detection_confidence_threshold: float = 0.5

    # Model 2: Size Estimation
    size_threshold_small: float = 0.06
    size_threshold_large: float = 0.20

    # Model 3: Temperature Prediction
    temp_model_path: str = "temperature_model/mlp_regressor.pth"
    ambient_temp_default: float = 15.0
    clahe_enabled: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    behavior_window_size: int = 20
    prolonged_exposure_threshold_seconds: float = 300.0

    # Model 4: Monitoring
    monitoring_window_size: int = 20
    monitoring_z_threshold: float = 3.0
    monitoring_stability_threshold: float = 0.6

    def to_dict(self) -> Dict:
        """Convert config to dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict):
        """Create config from dictionary."""
        return cls(**config_dict)

    def save(self, path: str):
        """Save config to JSON."""
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path: str):
        """Load config from JSON."""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)


class BehaviorAnalytics:
    """Simple behavior analytics for vehicle presence over time."""

    def __init__(self, window_size: int = 20):
        self.window_size = window_size
        self.presence_history: List[bool] = []
        self.entry_count = 0
        self.last_presence = False

    def update(self, detections: List[Dict], timestamp: float) -> Dict:
        """Update analytics from current detections."""
        present = bool(detections)
        self.presence_history.append(present)
        if len(self.presence_history) > self.window_size:
            self.presence_history.pop(0)

        if present and not self.last_presence:
            self.entry_count += 1

        self.last_presence = present

        recent_presence = sum(self.presence_history)
        presence_rate = recent_presence / max(1, len(self.presence_history))
        trend = 'INCREASING' if presence_rate > 0.5 else 'DECREASING' if presence_rate < 0.2 else 'STABLE'

        return {
            'entry_count': self.entry_count,
            'presence_rate': float(presence_rate),
            'recent_presence': int(recent_presence),
            'window_size': len(self.presence_history),
            'trend': trend
        }


class Model1_VehicleDetection:
    """Wrapper for Vehicle Detection Model."""

    def __init__(self, model_path: str, device: str = 'cpu', threshold: float = 0.5):
        """Initialize detection model.

        Args:
            model_path: path to detection model checkpoint (best_model.pth preferred)
            device: torch device
            threshold: confidence threshold for detections
        """
        self.device = torch.device(device)
        self.threshold = threshold
        self.model = None

        # Load model with best weights if available
        try:
            self.model = build_detection_model()
            
            # Try to load best model first
            best_model_path = Path(model_path).parent / 'best_model.pth'
            if best_model_path.exists():
                model_path = str(best_model_path)
                print(f"Loading best model from: {model_path}")
            
            if Path(model_path).exists():
                state = torch.load(model_path, map_location=self.device)
                if isinstance(state, dict) and 'model_state_dict' in state:
                    self.model.load_state_dict(state['model_state_dict'])
                elif isinstance(state, dict) and 'state_dict' in state:
                    self.model.load_state_dict(state['state_dict'])
                else:
                    self.model.load_state_dict(state)
                print(f"✓ Detection model weights loaded from: {model_path}")
            else:
                print(f"ℹ Model file not found at {model_path}, using untrained weights")
            
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load detection model ({e})")
            print("Attempting to create fresh model...")
            try:
                self.model = build_detection_model()
                self.model.to(self.device)
                self.model.eval()
            except Exception as e2:
                print(f"Error: Could not build detection model: {e2}")
                self.model = None

    def detect(self, image: np.ndarray) -> List[Dict]:
        """Detect vehicles in image.

        Args:
            image: RGB image as numpy array (H×W×3)

        Returns:
            List of detections: [{'box': (xmin, ymin, xmax, ymax), 'confidence': float}, ...]
        """
        if image is None or self.model is None:
            return []

        try:
            # Convert image to tensor and normalize
            img_tensor = torch.from_numpy(image).float().to(self.device)
            if img_tensor.dim() == 3:
                img_tensor = img_tensor.permute(2, 0, 1)  # HWC -> CHW
            img_tensor = img_tensor / 255.0

            with torch.no_grad():
                outputs = self.model([img_tensor])

            detections = []
            if outputs and len(outputs) > 0:
                boxes = outputs[0]['boxes'].cpu().numpy()
                scores = outputs[0]['scores'].cpu().numpy()

                for box, score in zip(boxes, scores):
                    if score >= self.threshold:
                        detections.append({
                            'box': tuple(box),
                            'confidence': float(score)
                        })

            return detections
        except Exception as e:
            print(f"Warning: Detection forward pass failed ({e})")
            return []


class Model2_SizeEstimation:
    """Wrapper for Vehicle Size Estimation Model."""

    def __init__(self, thresholds: Tuple[float, float] = (0.06, 0.20)):
        """Initialize size estimator.

        Args:
            thresholds: (small/medium, medium/large) area ratio thresholds
        """
        self.thresholds = thresholds

    def estimate(self, box: Tuple, image_size: Tuple[int, int]) -> str:
        """Estimate vehicle size from bounding box.

        Args:
            box: (xmin, ymin, xmax, ymax) in pixels
            image_size: (width, height) in pixels

        Returns:
            Size category: 'small', 'medium', 'large'
        """
        return estimate_size_from_box(box, image_size, self.thresholds)


class Model3_TemperaturePrediction:
    """Wrapper for Temperature Prediction Model."""

    def __init__(self, model_path: str, device: str = 'cpu'):
        """Initialize temperature prediction model.

        Args:
            model_path: path to temperature MLP checkpoint
            device: torch device
        """
        self.device = torch.device(device)
        self.model = None
        self.size_mapping = {'small': 0.0, 'medium': 1.0, 'large': 2.0}

        try:
            self.model = MLP(in_dim=3, hidden=64, num_layers=2)
            
            # Try to load best model if it exists
            model_path_obj = Path(model_path)
            best_model_path = model_path_obj.parent / 'best_model.pth'
            if best_model_path.exists():
                model_path = str(best_model_path)
            
            if Path(model_path).exists():
                state = torch.load(model_path, map_location=self.device)
                if isinstance(state, dict) and 'model_state_dict' in state:
                    self.model.load_state_dict(state['model_state_dict'])
                elif isinstance(state, dict) and 'state_dict' in state:
                    self.model.load_state_dict(state['state_dict'])
                else:
                    self.model.load_state_dict(state)
                print(f"✓ Temperature MLP loaded from: {model_path}")
            else:
                print(f"ℹ Temperature model file not found, using untrained MLP")
            
            self.model.to(self.device)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load temperature model ({e})")
            print("Will use heuristic fallback for predictions")
            self.model = None

    def predict(
        self,
        vehicle_size: str,
        door_duration_seconds: float,
        current_temp: float
    ) -> float:
        """Predict temperature change using MLP.

        Args:
            vehicle_size: 'small', 'medium', 'large'
            door_duration_seconds: how long door is open (seconds)
            current_temp: current cold storage temperature (°C)

        Returns:
            Predicted ΔT in °C (positive = warming)
        """
        if self.model is None:
            # Fallback: heuristic based on physical intuition
            size_mult = {'small': 0.6, 'medium': 1.0, 'large': 1.6}.get(vehicle_size, 1.0)
            return (door_duration_seconds / 60.0) * 0.5 * size_mult

        try:
            # Encode size: small=0, medium=1, large=2
            size_numeric = self.size_mapping.get(vehicle_size, 1.0)
            
            # Normalize features
            size_norm = size_numeric / 2.0  # 0 to 1
            duration_norm = min(1.0, door_duration_seconds / 600.0)  # Normalize 0-600s to 0-1
            temp_norm = (current_temp + 15) / 15.0  # Normalize -25 to -10°C to 0-1
            
            # Create input tensor
            x = torch.tensor(
                [[size_norm, duration_norm, temp_norm]],
                dtype=torch.float32
            ).to(self.device)

            with torch.no_grad():
                pred = self.model(x)

            return float(pred.cpu().item())
        except Exception as e:
            print(f"Warning: Temperature prediction failed ({e})")
            # Fallback to heuristic
            size_mult = {'small': 0.6, 'medium': 1.0, 'large': 1.6}.get(vehicle_size, 1.0)
            return (door_duration_seconds / 60.0) * 0.5 * size_mult


class Model4_TemperatureMonitoring:
    """Wrapper for Temperature Monitoring Model."""

    def __init__(self, config: PipelineConfig):
        """Initialize monitoring model.

        Args:
            config: pipeline configuration
        """
        self.monitor = TemperatureMonitor(
            window_size=config.monitoring_window_size,
            z_threshold=config.monitoring_z_threshold,
            stability_threshold=config.monitoring_stability_threshold
        )

    def analyze(self, reading: TemperatureReading) -> Dict:
        """Analyze temperature reading.

        Args:
            reading: temperature reading with context

        Returns:
            Analysis dict with metrics and alerts
        """
        self.monitor.add_reading(reading)
        # For single readings, just return status
        return self.monitor.get_status_summary()

    def batch_analyze(self, readings: List[TemperatureReading]) -> Dict:
        """Batch analyze multiple readings.

        Args:
            readings: list of temperature readings

        Returns:
            Analysis results
        """
        return self.monitor.analyze_batch(readings)

    def get_alerts(self, severity: Optional[AlertSeverity] = None) -> List:
        """Get alerts.

        Args:
            severity: filter by severity (None = all)

        Returns:
            List of alerts
        """
        if severity:
            return self.monitor.get_alerts_by_severity(severity)
        return self.monitor.alerts


class UnifiedPipeline:
    """Unified pipeline connecting all 4 models."""

    def __init__(self, config: PipelineConfig = None, device: str = 'cpu'):
        """Initialize unified pipeline.

        Args:
            config: pipeline configuration
            device: torch device
        """
        self.config = config or PipelineConfig()
        self.device = device

        # Initialize models
        self.model1 = Model1_VehicleDetection(
            self.config.detection_model_path,
            device=device,
            threshold=self.config.detection_confidence_threshold
        )
        self.model2 = Model2_SizeEstimation(
            thresholds=(self.config.size_threshold_small, self.config.size_threshold_large)
        )
        self.model3 = Model3_TemperaturePrediction(self.config.temp_model_path, device=device)
        self.model4 = Model4_TemperatureMonitoring(self.config)
        self.behavior = BehaviorAnalytics(window_size=self.config.behavior_window_size)

        self.frame_buffer: List[PipelineFrame] = []

    def _apply_clahe(self, image: np.ndarray) -> Optional[np.ndarray]:
        """Apply CLAHE pre-processing to the provided image."""
        if not self.config.clahe_enabled or image is None:
            return None

        if cv2 is None:
            return None

        try:
            if image.ndim == 3 and image.shape[2] == 3:
                lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(
                    clipLimit=self.config.clahe_clip_limit,
                    tileGridSize=self.config.clahe_tile_grid_size
                )
                cl = clahe.apply(l)
                limg = cv2.merge((cl, a, b))
                enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
                return enhanced

            if image.ndim == 2:
                clahe = cv2.createCLAHE(
                    clipLimit=self.config.clahe_clip_limit,
                    tileGridSize=self.config.clahe_tile_grid_size
                )
                return clahe.apply(image)

            return None
        except Exception:
            return None

    def process_frame(
        self,
        frame_id: int,
        image: np.ndarray,
        current_temp: float,
        door_duration: float = 60.0,
        ambient_temp: Optional[float] = None,
        timestamp: Optional[float] = None
    ) -> PipelineFrame:
        """Process a single frame through the full pipeline.

        Args:
            frame_id: frame identifier
            image: RGB image (H×W×3)
            current_temp: current cold storage temperature
            door_duration: estimated door open duration
            timestamp: frame timestamp (default: current time)

        Returns:
            PipelineFrame with all analysis results
        """
        if timestamp is None:
            timestamp = datetime.now().timestamp()

        result = PipelineFrame(
            frame_id=frame_id,
            timestamp=timestamp,
            image=image,
            current_temp=current_temp,
            ambient_temp=ambient_temp
        )

        # Image Pre-processing: Apply CLAHE enhancement if enabled
        result.enhanced_image = self._apply_clahe(image)

        # Model 1: Detection
        detections = self.model1.detect(result.enhanced_image if result.enhanced_image is not None else image)
        result.detections = detections

        # Behavior analytics uses presence across frames regardless of detection
        result.behavior_metrics = self.behavior.update(detections, timestamp)

        if detections:
            best_detection = max(detections, key=lambda x: x['confidence'])
            box = best_detection['box']
            image_size = (image.shape[1], image.shape[0])  # W, H
            size = self.model2.estimate(box, image_size)
            result.vehicle_size = size

            # Model 3: Temperature Prediction
            delta_temp = self.model3.predict(size, door_duration, current_temp)
            result.predicted_delta_temp = delta_temp
        else:
            delta_temp = None

        # Model 4: Monitoring
        reading = TemperatureReading(
            timestamp=timestamp,
            temperature=current_temp,
            vehicle_size=result.vehicle_size,
            door_duration=door_duration,
            predicted_delta=delta_temp,
            ambient_temp=ambient_temp if ambient_temp is not None else self.config.ambient_temp_default
        )
        analysis = self.model4.analyze(reading)
        result.analysis = analysis

        self.frame_buffer.append(result)
        return result

    def process_batch(
        self,
        frames: List[Tuple[int, np.ndarray, float]],
        door_duration: float = 60.0,
        ambient_temp: Optional[float] = None
    ) -> List[PipelineFrame]:
        """Process a batch of frames.

        Args:
            frames: list of (frame_id, image, current_temp) tuples
            door_duration: door open duration

        Returns:
            List of processed PipelineFrames
        """
        results = []
        for frame_id, image, current_temp in frames:
            result = self.process_frame(frame_id, image, current_temp, door_duration, ambient_temp)
            results.append(result)
        return results

    def get_monitoring_summary(self) -> Dict:
        """Get current monitoring summary from Model 4.

        Returns:
            Status summary with metrics and alerts
        """
        return self.model4.monitor.get_status_summary()

    def get_critical_alerts(self) -> List:
        """Get all critical alerts.

        Returns:
            List of critical-level alerts
        """
        return self.model4.get_alerts(AlertSeverity.CRITICAL)

    def export_results(self, out_dir: str):
        """Export all pipeline results.

        Args:
            out_dir: output directory path
        """
        out_path = Path(out_dir)
        out_path.mkdir(exist_ok=True)

        # Export config
        self.config.save(out_path / 'pipeline_config.json')

        # Export monitoring data
        self.model4.monitor.export_readings_csv(out_path / 'readings.csv')
        self.model4.monitor.export_alerts_csv(out_path / 'alerts.csv')

        # Export pipeline summary
        summary = {
            'total_frames': len(self.frame_buffer),
            'frames_with_detection': sum(1 for f in self.frame_buffer if f.detections),
            'monitoring_summary': self.get_monitoring_summary(),
            'critical_alerts': [a.to_dict() for a in self.get_critical_alerts()]
        }
        with open(out_path / 'pipeline_summary.json', 'w') as f:
            json.dump(summary, f, indent=2, default=str)


__all__ = [
    "UnifiedPipeline",
    "PipelineConfig",
    "PipelineFrame",
    "Model1_VehicleDetection",
    "Model2_SizeEstimation",
    "Model3_TemperaturePrediction",
    "Model4_TemperatureMonitoring",
]
