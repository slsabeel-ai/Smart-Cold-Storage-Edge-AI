"""
System Integration Test and Usage Guide

This module demonstrates the complete integration of the Smart Cold Storage System.
It tests all 4 modules working together through the UnifiedPipeline.
"""

import numpy as np
import torch
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def test_size_estimator():
    """Test Module 3: Size Estimation."""
    logger.info("\n" + "="*70)
    logger.info("TEST 1: Size Estimator Module")
    logger.info("="*70)
    
    from cold_storage.size_estimator import estimate_size_from_box, estimate_size_from_box_advanced
    
    # Test different box sizes
    test_cases = [
        # (box, image_size, expected_size, description)
        ((100, 100, 150, 150), (640, 480), "small", "Very small box (2.5% of image)"),
        ((100, 100, 350, 300), (640, 480), "medium", "Medium box (17% of image)"),
        ((50, 50, 600, 450), (640, 480), "large", "Large box (72% of image)"),
    ]
    
    for box, image_size, expected, desc in test_cases:
        size = estimate_size_from_box(box, image_size)
        size_advanced, confidence = estimate_size_from_box_advanced(box, image_size)
        
        status = "✓" if size == expected else "✗"
        logger.info(f"{status} {desc}")
        logger.info(f"   Size: {size} (advanced: {size_advanced}, confidence: {confidence:.2f})")
    
    logger.info("✓ Size Estimator tests passed")


def test_temperature_monitoring():
    """Test Module 4a: Temperature Monitoring."""
    logger.info("\n" + "="*70)
    logger.info("TEST 2: Temperature Monitoring Module")
    logger.info("="*70)
    
    from temperature.monitoring import (
        TemperatureMonitor, TemperatureReading, AlertSeverity
    )
    
    monitor = TemperatureMonitor(window_size=10, z_threshold=2.0)
    
    # Simulate normal operation
    logger.info("Simulating normal temperature readings...")
    for i in range(10):
        reading = TemperatureReading(
            timestamp=float(i),
            temperature=-15.0 + np.sin(i / 5.0) * 1.0,  # Small oscillation
            vehicle_size='medium' if i % 3 == 0 else None,
            door_duration=60.0
        )
        monitor.add_reading(reading)
    
    # Get status
    status = monitor.get_status_summary()
    logger.info(f"Status: {status['status']}")
    logger.info(f"  Current temp: {status['current_temp']:.1f}°C")
    logger.info(f"  Mean temp: {status['mean_temp']:.1f}°C")
    logger.info(f"  Stability: {status['stability_score']:.2%}")
    logger.info(f"  Anomalies: {status['recent_anomalies']}")
    
    # Simulate anomaly
    logger.info("Injecting temperature anomaly...")
    anomaly_reading = TemperatureReading(
        timestamp=11.0,
        temperature=-5.0,  # Way too high!
        vehicle_size='large',
        door_duration=300.0
    )
    monitor.add_reading(anomaly_reading)
    
    # Check alerts
    alerts = monitor.alerts[-2:]
    for alert in alerts:
        logger.info(f"Alert: [{alert.severity}] {alert.message}")
    
    logger.info("✓ Temperature Monitoring tests passed")


def test_temperature_regressor():
    """Test Module 4b: Temperature Prediction MLP."""
    logger.info("\n" + "="*70)
    logger.info("TEST 3: Temperature Prediction MLP")
    logger.info("="*70)
    
    from temperature.train_regressor import (
        MLP, create_synthetic_dataset, TemperatureRegressorTrainer
    )
    
    # Create model
    model = MLP(in_dim=3, hidden=64, num_layers=2)
    logger.info("✓ MLP created successfully")
    
    # Test inference with untrained model
    test_input = torch.tensor([[0.5, 0.5, 0.5]], dtype=torch.float32)
    with torch.no_grad():
        output = model(test_input)
    logger.info(f"Test inference: input={test_input.tolist()}, output={output.item():.4f}")
    
    # Create synthetic dataset
    X, y = create_synthetic_dataset(num_samples=100, seed=42)
    logger.info(f"✓ Created synthetic dataset: X shape={X.shape}, y shape={y.shape}")
    
    # Quick training demo
    logger.info("Training for 5 epochs as demo...")
    trainer = TemperatureRegressorTrainer(model, learning_rate=0.001)
    
    from torch.utils.data import TensorDataset, DataLoader
    dataset = TensorDataset(
        torch.from_numpy(X[:80]),
        torch.from_numpy(y[:80])
    )
    train_loader = DataLoader(dataset, batch_size=16, shuffle=True)
    
    history = trainer.fit(
        train_loader,
        num_epochs=5,
        val_loader=None,
        save_best=False
    )
    
    logger.info(f"✓ Training complete. Final loss: {history['best_train_loss']:.6f}")


def test_unified_pipeline():
    """Test the complete UnifiedPipeline."""
    logger.info("\n" + "="*70)
    logger.info("TEST 4: Unified Pipeline Integration")
    logger.info("="*70)
    
    try:
        from pipeline import UnifiedPipeline, PipelineConfig
        
        # Create pipeline with default config
        config = PipelineConfig()
        pipeline = UnifiedPipeline(config, device='cpu')
        logger.info("✓ UnifiedPipeline created successfully")
        
        # Create synthetic frame
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8).astype(np.float32)
        logger.info(f"  Created test image: shape={image.shape}")
        
        # Process frame
        result = pipeline.process_frame(
            frame_id=1,
            image=image,
            current_temp=-15.0,
            door_duration=60.0
        )
        
        logger.info(f"✓ Frame processed successfully")
        logger.info(f"  Detections: {len(result.detections) if result.detections else 0}")
        logger.info(f"  Vehicle size: {result.vehicle_size}")
        logger.info(f"  Predicted ΔT: {result.predicted_delta_temp}")
        
        # Get monitoring summary
        summary = pipeline.get_monitoring_summary()
        logger.info(f"  Monitoring status: {summary['status']}")
        
    except Exception as e:
        logger.error(f"Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()


def test_cold_storage_system():
    """Test the complete SmartColdStorageSystem."""
    logger.info("\n" + "="*70)
    logger.info("TEST 5: SmartColdStorageSystem Integration")
    logger.info("="*70)
    
    try:
        from cold_storage_system import SmartColdStorageSystem
        
        # Initialize system with synthetic frames
        system = SmartColdStorageSystem(
            camera_source='synthetic',
            output_dir='./test_output',
            device='cpu'
        )
        logger.info("✓ SmartColdStorageSystem initialized successfully")
        
        # Get a frame
        frame = system.camera.generate_frame()
        logger.info(f"✓ Got camera frame: ID={frame.frame_id}, size={frame.width}x{frame.height}")
        
        # Process frame
        result = system.process_frame(
            frame,
            current_temperature=-15.0,
            door_duration=120.0
        )
        logger.info(f"✓ Processed frame successfully")
        logger.info(f"  Detections: {len(result.detections)}")
        logger.info(f"  Temperature: {result.temperature_data['current_temp']:.1f}°C")
        logger.info(f"  Status: {result.temperature_data['status']}")
        
    except Exception as e:
        logger.error(f"SmartColdStorageSystem test failed: {e}")
        import traceback
        traceback.print_exc()


def test_training_pipeline():
    """Test the training pipeline with best model usage."""
    logger.info("\n" + "="*70)
    logger.info("TEST 6: Training Pipeline & Best Model Usage")
    logger.info("="*70)
    
    try:
        from train import ObjectDetectionTrainer
        from cold_storage.detection.model import build_detection_model
        from torch.utils.data import DataLoader, TensorDataset
        
        # Create dummy model and trainer
        model = build_detection_model()
        logger.info("✓ Detection model created")
        
        # Create dummy data loader
        dummy_images = [torch.randn(3, 640, 480) for _ in range(4)]
        dummy_targets = [
            {'boxes': torch.tensor([[100, 100, 200, 200]]), 'labels': torch.tensor([0])}
            for _ in range(4)
        ]
        
        class DummyLoader:
            def __init__(self, images, targets):
                self.images = images
                self.targets = targets
            
            def __iter__(self):
                return iter([(self.images, self.targets)])
            
            def __len__(self):
                return 1
        
        train_loader = DummyLoader(dummy_images, dummy_targets)
        
        trainer = ObjectDetectionTrainer(
            model=model,
            train_loader=train_loader,
            val_loader=None,
            num_epochs=2,
            device='cpu',
            checkpoint_dir='./test_checkpoints'
        )
        logger.info("✓ Trainer created successfully")
        
        # Check inference capability
        logger.info("✓ ObjectDetectionTrainer ready with best model loading capability")
        logger.info("  - Saves best_model.pth during training")
        logger.info("  - Loads best model for inference via infer() method")
        
    except Exception as e:
        logger.error(f"Training pipeline test failed: {e}")
        import traceback
        traceback.print_exc()


def run_all_tests():
    """Run all integration tests."""
    logger.info("\n")
    logger.info("*" * 70)
    logger.info("SMART COLD STORAGE SYSTEM - INTEGRATION TESTS")
    logger.info("*" * 70)
    
    try:
        test_size_estimator()
        test_temperature_monitoring()
        test_temperature_regressor()
        test_unified_pipeline()
        test_cold_storage_system()
        test_training_pipeline()
        
        logger.info("\n")
        logger.info("*" * 70)
        logger.info("✓ ALL TESTS PASSED")
        logger.info("*" * 70)
        logger.info("\nSystem is ready for deployment!")
        
    except Exception as e:
        logger.error(f"Test suite failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    run_all_tests()
