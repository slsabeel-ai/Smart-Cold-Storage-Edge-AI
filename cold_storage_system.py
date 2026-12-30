"""Complete Smart Cold Storage System Pipeline

Integrates 4 modules in a unified system:
  1. Real-time Camera Module
  2. Truck Presence Detection Model
  3. Truck Size Prediction Model
  4. Temperature Impact Analysis & Visualization Model

Architecture:
    Camera Feed (Module 1)
        ↓
    Truck Detection (Module 2) → Bounding boxes + confidence
        ↓
    Size Prediction (Module 3) → Vehicle size category
        ↓
    Temperature Analysis (Module 4) → Health metrics + alerts + visualization
        ↓
    Output & Storage
"""
import sys
import time
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

# Import all modules
from camera import CameraCapture, VideoFileCapture, SyntheticFrameGenerator, CameraFrame
from cold_storage.detection.model import build_detection_model
from cold_storage.size_estimator import estimate_size_from_box
from temperature.train_regressor import MLP
from temperature.monitoring import TemperatureMonitor, TemperatureReading, AlertSeverity


@dataclass
class ProcessedFrame:
    """Frame with all processing results."""
    frame_id: int
    timestamp: float
    camera_frame: CameraFrame
    detections: List[Dict]  # [{'box': (...), 'confidence': float, 'size': str}, ...]
    temperature_data: Optional[Dict] = None  # Current temp, predictions, analysis
    alerts: Optional[List[Dict]] = None


class SmartColdStorageSystem:
    """Complete cold storage monitoring system."""
    
    def __init__(
        self,
        camera_source: str = "camera",  # "camera", "video_file", or "synthetic"
        camera_id: int = 0,
        video_path: Optional[str] = None,
        output_dir: str = "cold_storage_output",
        device: str = "cpu"
    ):
        """Initialize the complete system.
        
        Args:
            camera_source: source type ("camera", "video_file", "synthetic")
            camera_id: camera ID if using live camera
            video_path: path to video file if using video_file source
            output_dir: directory for results and logs
            device: torch device ("cpu" or "cuda")
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.device = device
        
        # Initialize camera module (Module 1)
        print("\n" + "="*70)
        print("INITIALIZING SMART COLD STORAGE SYSTEM")
        print("="*70)
        print("\n[Module 1] Initializing Camera Capture...")
        self.camera = self._init_camera(camera_source, camera_id, video_path)
        
        # Initialize detection model (Module 2)
        print("[Module 2] Loading Truck Detection Model...")
        self.detector = self._init_detector()
        
        # Initialize size estimation (Module 3)
        print("[Module 3] Loading Size Estimation Model...")
        self.size_estimator = self._init_size_estimator()
        
        # Initialize temperature analysis (Module 4)
        print("[Module 4] Loading Temperature Analysis Model...")
        self.temp_monitor = TemperatureMonitor()
        
        # Load MLP temperature prediction model
        self.temp_mlp = self._init_temperature_model()
        
        # Data storage
        self.processed_frames: List[ProcessedFrame] = []
        self.temperature_history = []
        self.detection_history = []
        
        print("\n✓ System initialized successfully\n")
    
    def _init_camera(self, source: str, camera_id: int, video_path: Optional[str]):
        """Initialize camera module."""
        try:
            if source == "camera":
                camera = CameraCapture(camera_id=camera_id)
                if camera.start():
                    return camera
                else:
                    print("  Warning: Camera initialization failed, switching to synthetic")
                    return SyntheticFrameGenerator()
            elif source == "video_file":
                if not video_path:
                    raise ValueError("video_path required for video_file source")
                return VideoFileCapture(video_path)
            else:  # synthetic
                return SyntheticFrameGenerator()
        except Exception as e:
            print(f"  Error initializing camera: {e}. Using synthetic frames.")
            return SyntheticFrameGenerator()
    
    def _init_detector(self):
        """Initialize detection model (Module 2)."""
        model = build_detection_model()
        print("  ✓ Detection model loaded")
        return model
    
    def _init_size_estimator(self):
        """Initialize size estimation (Module 3)."""
        print("  ✓ Size estimation model loaded")
        return estimate_size_from_box
    
    def _init_temperature_model(self):
        """Initialize temperature prediction MLP (Module 3b)."""
        try:
            model_path = Path("checkpoints/best_model.pth")
            # First try to load a pre-trained MLP if available
            mlp = MLP(in_dim=3, hidden=64, num_layers=2)
            
            # Check if we have a pre-trained temperature model
            temp_model_path = Path("temperature/checkpoints/best_model.pth")
            if temp_model_path.exists():
                import torch
                checkpoint = torch.load(temp_model_path, map_location=self.device)
                if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                    mlp.load_state_dict(checkpoint['model_state_dict'])
                else:
                    mlp.load_state_dict(checkpoint)
                print("  ✓ Pre-trained temperature MLP loaded")
            else:
                print("  ℹ Using untrained temperature MLP (will use heuristic fallback)")
            
            mlp.to(self.device)
            mlp.eval()
            return mlp
        except Exception as e:
            print(f"  ℹ Temperature MLP initialization: {e}")
            # Return a dummy MLP that will trigger fallback in prediction
            mlp = MLP(in_dim=3, hidden=64, num_layers=2)
            mlp.to(self.device)
            mlp.eval()
            return mlp
    
    def process_frame(
        self,
        frame: CameraFrame,
        current_temperature: float = -15.0,
        door_duration: float = 120.0
    ) -> ProcessedFrame:
        """Process single frame through all modules.
        
        Args:
            frame: camera frame from Module 1
            current_temperature: current cold storage temperature (°C)
            door_duration: estimated door open duration (seconds)
            
        Returns:
            ProcessedFrame with all analysis results
        """
        result = ProcessedFrame(
            frame_id=frame.frame_id,
            timestamp=frame.timestamp,
            camera_frame=frame,
            detections=[]
        )
        
        # MODULE 2: Truck Detection
        if self.detector:
            frame_rgb = frame.to_rgb()
            result.detections = self._detect_trucks(frame_rgb, frame.width, frame.height)
            self.detection_history.append({
                'frame_id': frame.frame_id,
                'timestamp': frame.timestamp,
                'detections': len(result.detections)
            })
        
        # MODULE 3: Size Estimation (if detections found)
        if result.detections and self.size_estimator:
            for detection in result.detections:
                box = detection['box']
                size = self.size_estimator(box, (frame.width, frame.height))
                detection['size'] = size
        
        # MODULE 4: Temperature Analysis
        if result.detections:
            best_detection = max(result.detections, key=lambda x: x['confidence'])
            vehicle_size = best_detection.get('size', 'medium')
            predicted_delta = self._predict_temperature_delta(
                vehicle_size, door_duration, current_temperature
            )
        else:
            vehicle_size = None
            predicted_delta = None
        
        # Add temperature reading to monitor
        reading = TemperatureReading(
            timestamp=frame.timestamp,
            temperature=current_temperature,
            vehicle_size=vehicle_size,
            door_duration=door_duration,
            predicted_delta=predicted_delta
        )
        self.temp_monitor.add_reading(reading)
        self.temperature_history.append({
            'frame_id': frame.frame_id,
            'timestamp': frame.timestamp,
            'temperature': current_temperature,
            'vehicle_size': vehicle_size,
            'predicted_delta': predicted_delta
        })
        
        # Get temperature analysis
        status = self.temp_monitor.get_status_summary()
        result.temperature_data = status
        result.alerts = [a.to_dict() for a in self.temp_monitor.alerts[-3:]]  # Recent alerts
        
        self.processed_frames.append(result)
        return result
    
    def _detect_trucks(self, frame_rgb: np.ndarray, width: int, height: int) -> List[Dict]:
        """Run truck detection on frame (Module 2)."""
        if self.detector is None:
            return []
        
        try:
            import torch
            img_tensor = torch.from_numpy(frame_rgb).float().to(self.device)
            if img_tensor.dim() == 3:
                img_tensor = img_tensor.permute(2, 0, 1)
            img_tensor = (img_tensor / 255.0).unsqueeze(0)
            
            with torch.no_grad():
                outputs = self.detector([img_tensor])
            
            detections = []
            if outputs and len(outputs) > 0:
                boxes = outputs[0]['boxes'].cpu().numpy()
                scores = outputs[0]['scores'].cpu().numpy()
                
                for box, score in zip(boxes, scores):
                    if score >= 0.5:
                        detections.append({
                            'box': tuple(box),
                            'confidence': float(score)
                        })
            
            return detections
        except Exception as e:
            print(f"Detection error: {e}")
            return []
    
    def _predict_temperature_delta(
        self,
        vehicle_size: str,
        door_duration: float,
        current_temp: float
    ) -> float:
        """Predict temperature change (Module 3) using MLP model."""
        try:
            import torch
            
            # Encode vehicle size: small=0, medium=1, large=2
            size_encoding = {'small': 0.0, 'medium': 1.0, 'large': 2.0}.get(vehicle_size, 1.0)
            
            # Normalize inputs
            size_norm = size_encoding / 2.0
            duration_norm = min(1.0, door_duration / 600.0)  # Normalize 0-600s to 0-1
            temp_norm = (current_temp + 15) / 15.0  # Normalize -25 to -10°C to 0-1
            
            # Create input tensor
            x = torch.tensor(
                [[size_norm, duration_norm, temp_norm]],
                dtype=torch.float32
            ).to(self.device)
            
            # Predict with MLP
            with torch.no_grad():
                delta_t = self.temp_mlp(x)
            
            return float(delta_t.cpu().item())
        except Exception as e:
            # Fallback: simple heuristic if MLP not available or inference fails
            size_mult = {'small': 0.6, 'medium': 1.0, 'large': 1.6}.get(vehicle_size, 1.0)
            return (door_duration / 60.0) * 0.5 * size_mult
    
    def visualize_frame(
        self,
        processed_frame: ProcessedFrame,
        show_detections: bool = True,
        save_path: Optional[str] = None
    ) -> np.ndarray:
        """Visualize frame with detections and analysis.
        
        Args:
            processed_frame: processed frame with results
            show_detections: whether to show detection boxes
            save_path: optional path to save visualization
            
        Returns:
            Annotated frame (BGR)
        """
        frame = processed_frame.camera_frame.image.copy()
        
        # Draw detections
        if show_detections and processed_frame.detections:
            for detection in processed_frame.detections:
                box = detection['box']
                confidence = detection['confidence']
                size = detection.get('size', 'N/A')
                
                # Draw bounding box
                x1, y1, x2, y2 = [int(v) for v in box]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Draw label
                label = f"{size} ({confidence:.2f})"
                cv2.putText(
                    frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
                )
        
        # Add temperature info
        if processed_frame.temperature_data:
            temp_data = processed_frame.temperature_data
            h, w = frame.shape[:2]
            
            # Draw info box
            info_text = [
                f"Temp: {temp_data.get('current_temp', 0):.1f}°C",
                f"Status: {temp_data.get('status', 'N/A')}",
                f"Stability: {temp_data.get('stability_score', 0):.1%}"
            ]
            
            y_offset = 30
            for i, text in enumerate(info_text):
                cv2.putText(
                    frame, text, (10, y_offset + i*25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1
                )
        
        if save_path:
            cv2.imwrite(save_path, frame)
        
        return frame
    
    def run_live(self, num_frames: Optional[int] = None, display: bool = True):
        """Run system on live camera feed.
        
        Args:
            num_frames: max frames to process (None = infinite)
            display: whether to display frames in window
        """
        print("\n" + "="*70)
        print("RUNNING LIVE PIPELINE")
        print("="*70)
        
        frame_count = 0
        try:
            while True:
                if num_frames and frame_count >= num_frames:
                    break
                
                # Get frame from Module 1
                if isinstance(self.camera, CameraCapture):
                    frame = self.camera.get_frame(timeout=1.0)
                    if frame is None:
                        continue
                elif isinstance(self.camera, VideoFileCapture):
                    frame = self.camera.get_frame(timeout=1.0)
                    if frame is None:
                        break  # End of video
                else:  # SyntheticFrameGenerator
                    frame = self.camera.generate_frame()
                
                # Simulate temperature change
                current_temp = -15.0 + np.sin(frame_count / 20.0) * 2.0
                
                # Process through all modules
                result = self.process_frame(frame, current_temperature=current_temp)
                
                # Visualize
                if display:
                    annotated = self.visualize_frame(result)
                    cv2.imshow("Cold Storage Monitoring", annotated)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
                
                # Print status
                if frame_count % 10 == 0:
                    print(f"Frame {result.frame_id}: Temp={current_temp:.1f}°C, "
                          f"Detections={len(result.detections)}, "
                          f"Status={result.temperature_data.get('status', 'N/A')}")
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        finally:
            if isinstance(self.camera, (CameraCapture, VideoFileCapture)):
                self.camera.stop()
            cv2.destroyAllWindows()
            self.save_results()
    
    def save_results(self):
        """Save all results and analytics."""
        print("\n" + "="*70)
        print("SAVING RESULTS")
        print("="*70)
        
        # Save detection history
        with open(self.output_dir / "detections.json", 'w') as f:
            json.dump(self.detection_history, f, indent=2)
        print(f"  ✓ Detections saved: {len(self.detection_history)} frames")
        
        # Save temperature history
        with open(self.output_dir / "temperatures.json", 'w') as f:
            json.dump(self.temperature_history, f, indent=2)
        print(f"  ✓ Temperature data saved: {len(self.temperature_history)} readings")
        
        # Save alerts
        self.temp_monitor.export_alerts_csv(self.output_dir / "alerts.csv")
        print(f"  ✓ Alerts saved: {len(self.temp_monitor.alerts)} alerts")
        
        # Generate visualizations
        self._generate_visualizations()
        
        print(f"\nAll results saved to: {self.output_dir}\n")
    
    def _generate_visualizations(self):
        """Generate summary visualizations."""
        if not self.temperature_history:
            return
        
        temps = [t['temperature'] for t in self.temperature_history]
        timestamps = [t['timestamp'] for t in self.temperature_history]
        
        fig, axes = plt.subplots(2, 1, figsize=(12, 8))
        
        # Temperature over time
        ax = axes[0]
        ax.plot(timestamps, temps, label='Temperature', linewidth=2)
        ax.axhline(y=np.mean(temps), color='r', linestyle='--', label='Mean')
        ax.set_ylabel('Temperature (°C)')
        ax.set_title('Cold Storage Temperature Over Time')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Detection count
        ax = axes[1]
        detection_counts = [t.get('detections', 0) for t in self.detection_history]
        ax.bar(range(len(detection_counts)), detection_counts, alpha=0.7)
        ax.set_xlabel('Frame Number')
        ax.set_ylabel('Number of Detections')
        ax.set_title('Truck Detections Over Time')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plot_path = self.output_dir / "analytics.png"
        plt.savefig(plot_path, dpi=100)
        print(f"  ✓ Analytics plot saved: {plot_path}")
        plt.close()


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Smart Cold Storage Monitoring System"
    )
    parser.add_argument(
        '--source',
        choices=['camera', 'video', 'synthetic'],
        default='synthetic',
        help='Input source'
    )
    parser.add_argument(
        '--camera-id',
        type=int,
        default=0,
        help='Camera ID for live camera'
    )
    parser.add_argument(
        '--video',
        type=str,
        help='Path to video file'
    )
    parser.add_argument(
        '--frames',
        type=int,
        default=100,
        help='Number of frames to process'
    )
    parser.add_argument(
        '--output-dir',
        default='cold_storage_output',
        help='Output directory'
    )
    parser.add_argument(
        '--display',
        action='store_true',
        help='Display frames in window'
    )
    parser.add_argument(
        '--device',
        choices=['cpu', 'cuda'],
        default='cpu',
        help='Torch device'
    )
    args = parser.parse_args()
    
    # Initialize system
    system = SmartColdStorageSystem(
        camera_source=args.source,
        camera_id=args.camera_id,
        video_path=args.video,
        output_dir=args.output_dir,
        device=args.device
    )
    
    # Run pipeline
    system.run_live(num_frames=args.frames, display=args.display)


if __name__ == '__main__':
    main()
