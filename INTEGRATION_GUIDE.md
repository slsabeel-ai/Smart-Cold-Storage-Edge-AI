# Smart Cold Storage System - Complete Integration Guide

## System Overview

The Smart Cold Storage System is a comprehensive AI pipeline for real-time monitoring of cold storage facilities. It integrates 4 key modules:

1. **Module 1: Camera Capture** (`camera.py`)
   - Real-time video feed acquisition
   - Frame buffering and quality control
   - Support for live camera, video files, and synthetic frames

2. **Module 2: Truck Detection** (`cold_storage/detection/model.py`)
   - Faster R-CNN object detection
   - PyTorch & torchvision-based implementation
   - Real-time truck identification with confidence scores

3. **Module 3: Size Estimation** (`cold_storage/size_estimator.py`)
   - Vehicle size classification (small/medium/large)
   - Area-based analysis from bounding boxes
   - Normalized relative size computation

4. **Module 4: Temperature Analysis**
   - **Monitoring** (`temperature/monitoring.py`): Real-time anomaly detection
   - **Prediction** (`temperature/train_regressor.py`): MLP-based temperature change prediction

## Architecture

```
Camera Feed (Module 1)
    ↓ CameraFrame
Truck Detection (Module 2) → Detections (boxes, confidence)
    ↓
Size Estimation (Module 3) → Vehicle Size (small/medium/large)
    ↓
Temperature Prediction (Module 4) → ΔT (temperature change)
    ↓
Temperature Monitoring (Module 4) → Alerts, Status, Anomalies
    ↓
Output & Visualization
```

## Component Details

### 1. Size Estimator (`cold_storage/size_estimator.py`)

**Purpose**: Classify vehicle size based on bounding box dimensions relative to image area.

**Key Functions**:
- `estimate_size_from_box(box, image_size, thresholds)` - Basic classification
- `estimate_size_from_box_advanced(box, image_size, thresholds)` - With confidence score

**Size Thresholds** (customizable):
- Small: < 6% of image area
- Medium: 6% - 20% of image area
- Large: > 20% of image area

**Example**:
```python
from cold_storage.size_estimator import estimate_size_from_box

box = (100, 100, 400, 300)  # x_min, y_min, x_max, y_max
image_size = (640, 480)
size = estimate_size_from_box(box, image_size)
# Output: 'medium'
```

### 2. Temperature Monitoring (`temperature/monitoring.py`)

**Purpose**: Real-time temperature tracking with anomaly detection and alert generation.

**Key Classes**:
- `TemperatureReading` - Single measurement with context
- `TemperatureAlert` - Alert with severity level
- `AlertSeverity` - Enum: INFO, WARNING, CRITICAL
- `TemperatureMonitor` - Main monitoring engine

**Features**:
- Z-score based anomaly detection
- Rolling statistics (mean, std, min, max)
- Trend analysis (warming/cooling/stable)
- CSV export for auditing
- Configurable thresholds

**Example**:
```python
from temperature.monitoring import TemperatureMonitor, TemperatureReading

monitor = TemperatureMonitor(window_size=20, z_threshold=3.0)

reading = TemperatureReading(
    timestamp=1234567890.0,
    temperature=-15.2,
    vehicle_size='medium',
    door_duration=120.0,
    predicted_delta=0.5
)

monitor.add_reading(reading)
status = monitor.get_status_summary()
alerts = monitor.get_alerts_by_severity(AlertSeverity.CRITICAL)
```

### 3. Temperature Regressor (`temperature/train_regressor.py`)

**Purpose**: Predict temperature changes based on vehicle size, door duration, and current temperature.

**Architecture**:
```
Input (3 features) → Hidden(64) → ReLU → Dropout
                  → Hidden(64) → ReLU → Dropout
                  → Output (1: ΔT)
```

**Input Features** (normalized):
1. Vehicle size: 0 (small) to 2 (large)
2. Door duration: 0-600 seconds (normalized to 0-1)
3. Current temperature: -25 to -10°C (normalized to 0-1)

**Output**: Predicted temperature change ΔT in °C

**Example**:
```python
from temperature.train_regressor import MLP, train_temperature_model

# Train model with synthetic data
model = train_temperature_model(
    num_samples=1000,
    num_epochs=50,
    checkpoint_dir='./temperature/checkpoints'
)

# Use model for prediction
import torch
x = torch.tensor([[1.0, 0.5, 0.5]])  # medium size, 300s, normalized temp
with torch.no_grad():
    delta_t = model(x)
```

### 4. Training Pipeline (`train.py`)

**Purpose**: Train object detection models with best model tracking.

**Key Enhancements**:
- Saves both `latest_checkpoint.pth` and `best_model.pth`
- Resumable training from latest checkpoint
- Validation loss tracking
- Inference mode using best weights

**Training Example**:
```bash
python train.py
```

**Key Methods**:
- `train_epoch()` - Single epoch training
- `validate()` - Validation pass
- `save_checkpoint()` - Save with best model tracking
- `infer()` - Inference using best saved model

## Integration Points

### UnifiedPipeline (`pipeline.py`)

Connects all modules in a modular, testable architecture.

**Process Flow**:
```python
from pipeline import UnifiedPipeline, PipelineConfig

# Create pipeline
config = PipelineConfig(
    detection_model_path='./checkpoints/best_model.pth',
    detection_confidence_threshold=0.5,
    temp_model_path='./temperature/checkpoints/best_model.pth'
)
pipeline = UnifiedPipeline(config, device='cuda')

# Process frame
result = pipeline.process_frame(
    frame_id=1,
    image=rgb_image,
    current_temp=-15.0,
    door_duration=120.0
)

# Access results
print(f"Detections: {result.detections}")
print(f"Vehicle size: {result.vehicle_size}")
print(f"Predicted ΔT: {result.predicted_delta_temp}")
print(f"Analysis: {result.analysis}")
```

### SmartColdStorageSystem (`cold_storage_system.py`)

High-level system orchestration with all modules integrated.

**Features**:
- Automatic model initialization
- Live camera/video/synthetic frame support
- End-to-end frame processing
- Visualization and output generation
- Result export (JSON, CSV, plots)

**Usage**:
```python
from cold_storage_system import SmartColdStorageSystem

# Initialize
system = SmartColdStorageSystem(
    camera_source='synthetic',
    output_dir='./results',
    device='cpu'
)

# Run live pipeline
system.run_live(num_frames=100, display=True)

# Results are automatically saved
```

## File Structure

```
GRAD DIRECT/
├── camera.py                          # Module 1: Camera capture
├── train.py                           # Training with best model tracking
├── cold_storage_system.py             # High-level system integration
├── pipeline.py                        # Unified pipeline (modular)
├── integration_test.py                # Integration tests
│
├── cold_storage/
│   ├── __init__.py
│   ├── size_estimator.py              # Module 3: Size estimation ✓
│   └── detection/
│       ├── model.py                   # Module 2: Detection model
│       └── dataset.py
│
├── temperature/
│   ├── __init__.py
│   ├── monitoring.py                  # Module 4a: Monitoring ✓
│   └── train_regressor.py             # Module 4b: Prediction MLP ✓
│
├── data/                              # Dataset
│   ├── train/
│   │   ├── images/
│   │   └── labels/
│   └── val/
│       ├── images/
│       └── labels/
│
└── checkpoints/                       # Saved models
    ├── best_model.pth                 # Best detection model
    └── latest_checkpoint.pth
```

## Error Handling & Fallbacks

The system includes robust fallback mechanisms:

1. **Detection Model**:
   - If best_model.pth not found: uses untrained weights
   - If inference fails: returns empty detections

2. **Size Estimation**:
   - Always available (no ML dependency)
   - Returns classification based on pure geometry

3. **Temperature Prediction**:
   - If MLP unavailable: uses physics-based heuristic
   - Formula: ΔT = (duration/60) × 0.5 × size_multiplier

4. **Monitoring**:
   - Graceful degradation with insufficient data
   - Anomaly detection disables if std_dev=0

## Performance Optimization

### Memory Management
- Frame buffer queue prevents memory leaks
- Batch processing with configurable sizes
- Model inference with `torch.no_grad()`

### Speed Optimization
- Configurable image resolution (default: 640x480)
- FPS regulation for consistent processing
- Lazy loading of models

### Device Support
- Auto-detection of CUDA/CPU
- Configurable device selection
- Fallback to CPU if CUDA unavailable

## Quick Start

### 1. Installation
```bash
pip install torch torchvision numpy opencv-python pillow matplotlib
```

### 2. Training
```bash
python train.py --num-epochs 50 --batch-size 8 --device cuda
```

### 3. Inference
```bash
python cold_storage_system.py --source synthetic --frames 100 --display
```

### 4. Testing
```bash
python integration_test.py
```

## Configuration

### PipelineConfig (`pipeline.py`)
```python
config = PipelineConfig(
    # Detection
    detection_model_path='./checkpoints/best_model.pth',
    detection_confidence_threshold=0.5,
    
    # Size Estimation
    size_threshold_small=0.06,
    size_threshold_large=0.20,
    
    # Temperature
    temp_model_path='./temperature/checkpoints/best_model.pth',
    
    # Monitoring
    monitoring_window_size=20,
    monitoring_z_threshold=3.0,
    monitoring_stability_threshold=0.6
)
```

## Troubleshooting

### Issue: "Import torchvision not found"
**Solution**: `pip install torchvision`

### Issue: "Model weights not loaded"
**Solution**: 
1. Check checkpoint paths exist
2. Ensure .pth files are valid PyTorch checkpoints
3. Check device compatibility (CPU/CUDA)

### Issue: "Size estimator returning wrong sizes"
**Solution**: Verify threshold values in PipelineConfig match your use case

### Issue: "Temperature predictions look wrong"
**Solution**: 
1. Check MLP is trained (run `temperature/train_regressor.py` script)
2. Verify input normalization ranges
3. Inspect synthetic dataset generation

## Validation & Testing

Run comprehensive tests:
```bash
python integration_test.py
```

Tests include:
- ✓ Size estimator accuracy
- ✓ Temperature monitoring with anomalies
- ✓ MLP inference and training
- ✓ Unified pipeline integration
- ✓ SmartColdStorageSystem end-to-end
- ✓ Training pipeline with checkpointing

## Next Steps

1. **Train Temperature MLP**: Run `python -c "from temperature.train_regressor import train_temperature_model; train_temperature_model()"`

2. **Collect Real Data**: Replace synthetic frames with actual camera/video feeds

3. **Tune Thresholds**: Adjust PipelineConfig based on your specific requirements

4. **Deploy**: Use SmartColdStorageSystem or UnifiedPipeline for production

## API Reference

### Key Classes

#### TemperatureMonitor
```python
monitor = TemperatureMonitor(window_size=20, z_threshold=3.0)
monitor.add_reading(reading)
status = monitor.get_status_summary()
alerts = monitor.get_alerts_by_severity(AlertSeverity.CRITICAL)
monitor.export_readings_csv('readings.csv')
monitor.export_alerts_csv('alerts.csv')
```

#### MLP
```python
model = MLP(in_dim=3, hidden=64, num_layers=2)
output = model(torch.randn(1, 3))
```

#### UnifiedPipeline
```python
pipeline = UnifiedPipeline(config, device='cpu')
result = pipeline.process_frame(frame_id, image, current_temp, door_duration)
summary = pipeline.get_monitoring_summary()
pipeline.export_results(output_dir)
```

## References

- PyTorch: https://pytorch.org/
- Faster R-CNN: https://arxiv.org/abs/1506.01497
- Anomaly Detection: Z-score method for statistical outlier detection
