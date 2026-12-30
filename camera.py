"""Module 1: Real-time Camera Module

Captures live video stream from a camera and provides frames
continuously to the AI pipeline.

Design decisions (brief):
- OpenCV (cv2) for camera capture — industry standard, cross-platform
- Frame buffering for smooth processing
- Configurable FPS, resolution, and camera selection
- Thread-safe queue for producer-consumer pattern
- Graceful error handling and fallback to synthetic frames for testing
"""
import cv2
import threading
import queue
import numpy as np
from typing import Optional, Tuple
from dataclasses import dataclass
from pathlib import Path
from datetime import datetime
import time


@dataclass
class CameraFrame:
    """Single frame from camera with metadata."""
    frame_id: int
    timestamp: float
    image: np.ndarray  # BGR format from OpenCV
    width: int
    height: int
    fps: float
    
    def to_rgb(self) -> np.ndarray:
        """Convert BGR to RGB for processing."""
        return cv2.cvtColor(self.image, cv2.COLOR_BGR2RGB)
    
    def copy(self) -> 'CameraFrame':
        """Create deep copy of frame."""
        return CameraFrame(
            frame_id=self.frame_id,
            timestamp=self.timestamp,
            image=self.image.copy(),
            width=self.width,
            height=self.height,
            fps=self.fps
        )


class CameraCapture:
    """Captures video frames from camera or video file.
    
    Features:
    - Real-time camera capture or video file playback
    - Frame buffering with configurable queue size
    - Automatic frame resizing to target resolution
    - FPS regulation for consistent frame rate
    - Thread-safe operation
    """
    
    def __init__(
        self,
        camera_id: int = 0,
        target_width: int = 640,
        target_height: int = 480,
        target_fps: float = 30.0,
        buffer_size: int = 5
    ):
        """Initialize camera capture.
        
        Args:
            camera_id: OpenCV camera ID (0 = default camera)
            target_width: target frame width in pixels
            target_height: target frame height in pixels
            target_fps: target frames per second
            buffer_size: frame buffer queue size
        """
        self.camera_id = camera_id
        self.target_width = target_width
        self.target_height = target_height
        self.target_fps = target_fps
        self.buffer_size = buffer_size
        
        self.cap = None
        self.frame_queue: queue.Queue = queue.Queue(maxsize=buffer_size)
        self.is_running = False
        self.capture_thread = None
        self.frame_count = 0
        self.actual_fps = 0.0
        
    def _get_capture_device(self) -> bool:
        """Initialize camera capture device.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_id)
            if not self.cap.isOpened():
                print(f"Warning: Could not open camera {self.camera_id}")
                return False
            
            # Set camera properties
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.target_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.target_height)
            self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            
            # Get actual properties
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            
            print(f"Camera initialized: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")
            return True
        except Exception as e:
            print(f"Error initializing camera: {e}")
            return False
    
    def _capture_loop(self):
        """Main capture loop (runs in separate thread)."""
        frame_times = []
        max_time_samples = 30  # Calculate FPS over last 30 frames
        
        while self.is_running:
            try:
                ret, frame = self.cap.read()
                if not ret:
                    print("Warning: Failed to read frame from camera")
                    break
                
                # Resize frame to target resolution
                if frame.shape[:2] != (self.target_height, self.target_width):
                    frame = cv2.resize(frame, (self.target_width, self.target_height))
                
                # Create frame object
                timestamp = time.time()
                camera_frame = CameraFrame(
                    frame_id=self.frame_count,
                    timestamp=timestamp,
                    image=frame,
                    width=self.target_width,
                    height=self.target_height,
                    fps=self.actual_fps
                )
                
                # Add to queue (drop oldest if full)
                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except queue.Empty:
                        pass
                
                self.frame_queue.put(camera_frame, block=False)
                
                # Calculate actual FPS
                frame_times.append(timestamp)
                if len(frame_times) > max_time_samples:
                    frame_times.pop(0)
                
                if len(frame_times) > 1:
                    time_diff = frame_times[-1] - frame_times[0]
                    self.actual_fps = (len(frame_times) - 1) / time_diff if time_diff > 0 else 0
                
                self.frame_count += 1
                
                # Sleep to maintain target FPS
                frame_time = 1.0 / self.target_fps
                time.sleep(max(0, frame_time - 0.001))
                
            except Exception as e:
                print(f"Error in capture loop: {e}")
                break
    
    def start(self) -> bool:
        """Start capturing frames.
        
        Returns:
            True if capture started successfully
        """
        if self.is_running:
            return True
        
        if not self._get_capture_device():
            return False
        
        self.is_running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()
        print(f"Camera capture started (target {self.target_fps} FPS)")
        return True
    
    def get_frame(self, timeout: float = 1.0) -> Optional[CameraFrame]:
        """Get next frame from queue.
        
        Args:
            timeout: max wait time in seconds
            
        Returns:
            CameraFrame or None if timeout
        """
        try:
            return self.frame_queue.get(timeout=timeout)
        except queue.Empty:
            return None
    
    def get_frame_nowait(self) -> Optional[CameraFrame]:
        """Get frame without blocking.
        
        Returns:
            CameraFrame or None if queue empty
        """
        try:
            return self.frame_queue.get_nowait()
        except queue.Empty:
            return None
    
    def stop(self):
        """Stop capturing frames."""
        self.is_running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=2.0)
        if self.cap:
            self.cap.release()
        print("Camera capture stopped")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.stop()


class VideoFileCapture(CameraCapture):
    """Capture from video file instead of live camera."""
    
    def __init__(
        self,
        video_path: str,
        target_width: int = 640,
        target_height: int = 480,
        buffer_size: int = 5
    ):
        """Initialize video file capture.
        
        Args:
            video_path: path to video file
            target_width: target frame width
            target_height: target frame height
            buffer_size: frame buffer size
        """
        super().__init__(
            camera_id=-1,  # Indicate file mode
            target_width=target_width,
            target_height=target_height,
            buffer_size=buffer_size
        )
        self.video_path = video_path
        self.target_fps = 30.0  # Default
    
    def _get_capture_device(self) -> bool:
        """Initialize video file capture."""
        try:
            self.cap = cv2.VideoCapture(self.video_path)
            if not self.cap.isOpened():
                print(f"Error: Could not open video file {self.video_path}")
                return False
            
            # Get video properties
            self.target_fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            
            print(f"Video loaded: {actual_width}x{actual_height}, {total_frames} frames @ {self.target_fps:.1f} FPS")
            return True
        except Exception as e:
            print(f"Error initializing video file: {e}")
            return False


class SyntheticFrameGenerator:
    """Generate synthetic frames for testing (when camera unavailable)."""
    
    def __init__(
        self,
        width: int = 640,
        height: int = 480,
        fps: float = 30.0
    ):
        """Initialize synthetic frame generator.
        
        Args:
            width: frame width
            height: frame height
            fps: frames per second
        """
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_count = 0
        self.start_time = time.time()
    
    def generate_frame(self) -> CameraFrame:
        """Generate synthetic test frame.
        
        Returns:
            Synthetic CameraFrame
        """
        # Create frame with gradients and shapes
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        
        # Add background gradient
        for i in range(self.height):
            frame[i, :] = [50 + i // 4, 50 + i // 4, 100]
        
        # Add moving rectangle (simulates truck)
        offset = (self.frame_count * 5) % self.width
        cv2.rectangle(frame, (offset, 100), (offset + 100, 300), (0, 255, 0), -1)
        
        # Add text
        timestamp_str = datetime.now().strftime("%H:%M:%S")
        cv2.putText(
            frame,
            f"Synthetic Frame #{self.frame_count} | {timestamp_str}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )
        
        camera_frame = CameraFrame(
            frame_id=self.frame_count,
            timestamp=time.time(),
            image=frame,
            width=self.width,
            height=self.height,
            fps=self.fps
        )
        
        self.frame_count += 1
        return camera_frame
    
    def generate_stream(self, num_frames: int):
        """Generator for stream of synthetic frames.
        
        Args:
            num_frames: number of frames to generate
            
        Yields:
            CameraFrame objects
        """
        for _ in range(num_frames):
            yield self.generate_frame()
            time.sleep(1.0 / self.fps)


__all__ = [
    "CameraCapture",
    "VideoFileCapture",
    "SyntheticFrameGenerator",
    "CameraFrame",
]
