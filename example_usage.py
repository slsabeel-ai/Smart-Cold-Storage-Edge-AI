"""
Example Usage Scripts - Smart Cold Storage System

This file contains practical examples for using the Smart Cold Storage System
in various scenarios.
"""

# ============================================================================
# EXAMPLE 1: Train Detection Model with Best Model Tracking
# ============================================================================

def example_train_detection_model():
    """
    Train the object detection model and save best weights.
    """
    from train import ObjectDetectionTrainer
    from cold_storage.detection.model import build_detection_model
    
    # Create model
    model = build_detection_model(num_classes=1)
    
    # Create data loaders
    # Note: In production, replace these with real DataLoaders from your dataset
    train_loader = None  # Replace with actual DataLoader
    val_loader = None    # Replace with actual DataLoader
    
    if train_loader is None:
        print("Skipping training example - provide real data loaders")
        return
    
    # Initialize trainer
    trainer = ObjectDetectionTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer_type='adam',
        learning_rate=1e-3,
        num_epochs=50,
        device='cuda',
        checkpoint_dir='./checkpoints'
    )
    
    # Train (automatically saves best_model.pth)
    trainer.train()
    
    # Perform inference using best model
    import torch
    test_image = torch.randn(1, 3, 640, 480)
    detections = trainer.infer(test_image)
    print(f"Detections: {detections}")


# ============================================================================
# EXAMPLE 2: Temperature Monitoring with Anomaly Detection
# ============================================================================

def example_temperature_monitoring():
    """
    Set up real-time temperature monitoring with anomaly detection.
    """
    from temperature.monitoring import (
        TemperatureMonitor, TemperatureReading, AlertSeverity
    )
    import numpy as np
    
    # Create monitor
    monitor = TemperatureMonitor(
        window_size=20,
        z_threshold=3.0,
        stability_threshold=0.6
    )
    
    # Simulate temperature readings
    for i in range(50):
        # Normal temperature oscillation
        temp = -15.0 + np.sin(i / 10.0) * 0.5
        
        # Inject anomaly at frame 30
        if i == 30:
            temp = -5.0  # Temperature spike!
        
        reading = TemperatureReading(
            timestamp=float(i),
            temperature=temp,
            vehicle_size='medium' if i % 5 == 0 else None,
            door_duration=120.0,
            predicted_delta=0.3 if i % 5 == 0 else None
        )
        
        monitor.add_reading(reading)
        
        # Check status
        if i % 10 == 0:
            status = monitor.get_status_summary()
            print(f"\nFrame {i}:")
            print(f"  Status: {status['status']}")
            print(f"  Temp: {status['current_temp']:.1f}°C")
            print(f"  Stability: {status['stability_score']:.2%}")
            print(f"  Anomalies: {status['recent_anomalies']}")
    
    # Export results
    monitor.export_readings_csv('temperature_readings.csv')
    monitor.export_alerts_csv('temperature_alerts.csv')
    print("\nResults exported to CSV files")


# ============================================================================
# EXAMPLE 3: Vehicle Size Estimation
# ============================================================================

def example_size_estimation():
    """
    Estimate vehicle sizes from detection boxes.
    """
    from cold_storage.size_estimator import (
        estimate_size_from_box, estimate_size_from_box_advanced
    )
    
    # Test different detection scenarios
    test_cases = [
        {"box": (50, 50, 150, 150), "desc": "Small truck far away"},
        {"box": (100, 100, 500, 400), "desc": "Medium truck"},
        {"box": (10, 10, 630, 470), "desc": "Large truck close up"},
    ]
    
    image_size = (640, 480)
    
    for case in test_cases:
        box = case["box"]
        
        # Basic estimation
        size = estimate_size_from_box(box, image_size)
        
        # Advanced with confidence
        size_adv, confidence = estimate_size_from_box_advanced(box, image_size)
        
        print(f"\n{case['desc']}:")
        print(f"  Box: {box}")
        print(f"  Size: {size}")
        print(f"  Size (advanced): {size_adv}, Confidence: {confidence:.2f}")


# ============================================================================
# EXAMPLE 4: Unified Pipeline - Modular Integration
# ============================================================================

def example_unified_pipeline():
    """
    Use the UnifiedPipeline for modular, end-to-end processing.
    """
    from pipeline import UnifiedPipeline, PipelineConfig
    import numpy as np
    
    # Create configuration
    config = PipelineConfig(
        detection_model_path='./checkpoints/best_model.pth',
        detection_confidence_threshold=0.5,
        size_threshold_small=0.06,
        size_threshold_large=0.20,
        temp_model_path='./temperature/checkpoints/best_model.pth',
        monitoring_window_size=20,
        monitoring_z_threshold=3.0
    )
    
    # Create pipeline
    pipeline = UnifiedPipeline(config, device='cuda')
    print("Pipeline initialized successfully")
    
    # Process multiple frames
    num_frames = 10
    for frame_id in range(num_frames):
        # Create synthetic frame
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8).astype(np.float32)
        
        # Simulate temperature variation
        current_temp = -15.0 + np.sin(frame_id / 5.0) * 2.0
        
        # Process frame
        result = pipeline.process_frame(
            frame_id=frame_id,
            image=frame,
            current_temp=current_temp,
            door_duration=120.0
        )
        
        # Print results
        print(f"\nFrame {frame_id}:")
        print(f"  Detections: {len(result.detections)}")
        print(f"  Vehicle size: {result.vehicle_size}")
        print(f"  Predicted ΔT: {result.predicted_delta_temp:.2f}°C")
        if result.analysis:
            print(f"  Analysis: {result.analysis.get('status', 'N/A')}")
    
    # Export summary
    pipeline.export_results('./pipeline_output')
    print("\nResults exported")


# ============================================================================
# EXAMPLE 5: SmartColdStorageSystem - High-Level Interface
# ============================================================================

def example_smart_cold_storage_system():
    """
    Use the high-level SmartColdStorageSystem for complete monitoring.
    """
    from cold_storage_system import SmartColdStorageSystem
    
    # Initialize system
    system = SmartColdStorageSystem(
        camera_source='synthetic',  # or 'camera', 'video_file'
        output_dir='./cold_storage_output',
        device='cuda'
    )
    print("System initialized")
    
    # Option 1: Run live pipeline
    system.run_live(num_frames=100, display=True)
    
    # Option 2: Process individual frames (more control)
    # for _ in range(100):
    #     frame = system.camera.get_frame()
    #     if frame is None:
    #         break
    #     
    #     result = system.process_frame(
    #         frame,
    #         current_temperature=-15.0,
    #         door_duration=120.0
    #     )
    #     
    #     # Custom processing here
    #     print(f"Frame: {result.frame_id}, Detections: {len(result.detections)}")
    #
    # system.save_results()


# ============================================================================
# EXAMPLE 6: Training Temperature Prediction Model
# ============================================================================

def example_train_temperature_model():
    """
    Train the MLP temperature prediction model.
    """
    from temperature.train_regressor import train_temperature_model
    
    # Train model with synthetic data
    model = train_temperature_model(
        num_samples=1000,
        num_epochs=50,
        batch_size=32,
        checkpoint_dir='./temperature/checkpoints',
        device='cuda'
    )
    
    print("Temperature model trained and saved")
    
    # Use model for predictions
    import torch
    x = torch.tensor([[1.0, 0.5, 0.5]], dtype=torch.float32)  # medium, 300s, normalized temp
    with torch.no_grad():
        delta_t = model(x)
    print(f"Predicted ΔT for medium truck: {delta_t.item():.2f}°C")


# ============================================================================
# EXAMPLE 7: Custom Pipeline with Real Data
# ============================================================================

def example_custom_pipeline_real_data():
    """
    Create a custom pipeline with real camera or video data.
    """
    from cold_storage_system import SmartColdStorageSystem
    
    # Option 1: Live camera
    system = SmartColdStorageSystem(
        camera_source='camera',
        camera_id=0,
        output_dir='./live_monitoring'
    )
    
    # Option 2: Video file
    # system = SmartColdStorageSystem(
    #     camera_source='video_file',
    #     video_path='./path/to/video.mp4',
    #     output_dir='./video_analysis'
    # )
    
    # Run monitoring
    system.run_live(num_frames=1000, display=True)


# ============================================================================
# EXAMPLE 8: Batch Processing Multiple Frames
# ============================================================================

def example_batch_processing():
    """
    Process multiple frames in batch mode.
    """
    from pipeline import UnifiedPipeline, PipelineConfig
    import numpy as np
    
    config = PipelineConfig()
    pipeline = UnifiedPipeline(config, device='cuda')
    
    # Generate batch of frames
    frames_batch = []
    for i in range(20):
        frame = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8).astype(np.float32)
        current_temp = -15.0 + np.sin(i / 5.0) * 2.0
        frames_batch.append((i, frame, current_temp))
    
    # Process batch
    results = pipeline.process_batch(frames_batch)
    
    print(f"Processed {len(results)} frames")
    print(f"Frames with detections: {sum(1 for r in results if r.detections)}")
    
    # Get monitoring summary
    summary = pipeline.get_monitoring_summary()
    print(f"Overall status: {summary['status']}")


# ============================================================================
# EXAMPLE 9: Custom Monitoring with Alerts
# ============================================================================

def example_custom_monitoring():
    """
    Set up custom monitoring with specific alert rules.
    """
    from temperature.monitoring import (
        TemperatureMonitor, TemperatureReading, AlertSeverity
    )
    
    class CustomTemperatureMonitor(TemperatureMonitor):
        """Extended monitor with custom alert rules."""
        
        def add_reading_custom(self, reading):
            """Add reading and apply custom rules."""
            self.add_reading(reading)
            
            # Custom rule: Alert if temperature above -10°C
            if reading.temperature > -10.0:
                from temperature.monitoring import TemperatureAlert
                alert = TemperatureAlert(
                    timestamp=reading.timestamp,
                    severity=AlertSeverity.CRITICAL,
                    message=f"Temperature too high! {reading.temperature:.1f}°C",
                    reading=reading
                )
                self.alerts.append(alert)
            
            # Custom rule: Alert if door open too long
            if reading.door_duration > 300.0:  # 5 minutes
                from temperature.monitoring import TemperatureAlert
                alert = TemperatureAlert(
                    timestamp=reading.timestamp,
                    severity=AlertSeverity.WARNING,
                    message=f"Door open too long: {reading.door_duration:.0f}s",
                    reading=reading
                )
                self.alerts.append(alert)
    
    # Use custom monitor
    monitor = CustomTemperatureMonitor()
    
    reading = TemperatureReading(
        timestamp=0.0,
        temperature=-8.0,  # Critical
        door_duration=400.0,  # Warning
        vehicle_size='large'
    )
    
    monitor.add_reading_custom(reading)
    
    # Check alerts
    for alert in monitor.alerts:
        print(f"[{alert.severity}] {alert.message}")


# ============================================================================
# EXAMPLE 10: Run All Examples
# ============================================================================

def run_all_examples():
    """Run all examples sequentially."""
    
    examples = [
        ("Temperature Monitoring", example_temperature_monitoring),
        ("Vehicle Size Estimation", example_size_estimation),
        ("Unified Pipeline", example_unified_pipeline),
        ("Temperature Model Training", example_train_temperature_model),
        ("Batch Processing", example_batch_processing),
        ("Custom Monitoring", example_custom_monitoring),
    ]
    
    for name, example_func in examples:
        try:
            print(f"\n{'='*70}")
            print(f"Running: {name}")
            print(f"{'='*70}")
            example_func()
        except Exception as e:
            print(f"Error in {name}: {e}")
            import traceback
            traceback.print_exc()


if __name__ == '__main__':
    # Run specific examples
    print("Smart Cold Storage System - Usage Examples")
    print("="*70)
    print("\nChoose an example to run:")
    print("1. Temperature Monitoring")
    print("2. Vehicle Size Estimation")
    print("3. Unified Pipeline")
    print("4. Temperature Model Training")
    print("5. Batch Processing")
    print("6. Custom Monitoring")
    print("7. All Examples")
    
    choice = input("\nEnter choice (1-7): ").strip()
    
    examples_map = {
        '1': example_temperature_monitoring,
        '2': example_size_estimation,
        '3': example_unified_pipeline,
        '4': example_train_temperature_model,
        '5': example_batch_processing,
        '6': example_custom_monitoring,
        '7': run_all_examples,
    }
    
    if choice in examples_map:
        try:
            examples_map[choice]()
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Invalid choice")
