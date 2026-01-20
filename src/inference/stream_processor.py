"""
FlockWatch AI - Real-time Stream Processor

High-performance video processing pipeline for live inference.
Simulates camera stream and logs metadata for analytics.
"""

import cv2
import time
import queue
import threading
import numpy as np
from pathlib import Path
from typing import Optional, Dict, List, Callable, Any
from dataclasses import dataclass, field
from datetime import datetime
import json
import csv

from .detector import ONNXDetector, Detection


@dataclass
class FrameResult:
    """Result from processing a single frame."""
    frame_id: int
    timestamp: datetime
    detections: List[Detection]
    bird_count: int
    avg_mask_area: float
    inference_time_ms: float
    frame: Optional[np.ndarray] = None


@dataclass
class StreamConfig:
    """Configuration for stream processing."""
    model_path: str
    source: str  # Video file or camera index (0, 1, etc.)
    conf_threshold: float = 0.25
    target_fps: int = 30
    buffer_size: int = 10
    save_annotated: bool = False
    output_dir: str = "output"
    log_path: str = "inference_log.csv"


class StreamProcessor:
    """
    Real-time video stream processor.
    
    Features:
    - Threaded frame reading for maximum throughput
    - Buffered processing to handle FPS variations
    - Structured logging for analytics
    - Movement tracking (basic)
    """
    
    def __init__(self, config: StreamConfig):
        self.config = config
        self.detector = None
        self.running = False
        
        # Frame buffer
        self.frame_queue = queue.Queue(maxsize=config.buffer_size)
        self.result_queue = queue.Queue(maxsize=config.buffer_size)
        
        # Stats
        self.frame_count = 0
        self.start_time = None
        self.results_history: List[FrameResult] = []
        
        # Previous frame for movement detection
        self.prev_gray = None
        self.movement_index = 0.0
        
        # Output setup
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.log_file = None
        self.csv_writer = None
    
    def initialize(self):
        """Initialize detector and logging."""
        print("[INFO] Initializing stream processor...")
        
        self.detector = ONNXDetector(
            model_path=self.config.model_path,
            conf_threshold=self.config.conf_threshold
        )
        
        # Setup CSV logging
        self.log_file = open(self.output_dir / self.config.log_path, 'w', newline='')
        self.csv_writer = csv.writer(self.log_file)
        self.csv_writer.writerow([
            'frame_id', 'timestamp', 'bird_count', 'avg_mask_area',
            'movement_index', 'inference_ms', 'detections'
        ])
        
        print("[SUCCESS] Stream processor initialized")
    
    def _read_frames(self, cap: cv2.VideoCapture):
        """Thread function for reading frames."""
        while self.running:
            ret, frame = cap.read()
            if not ret:
                # End of video - loop or stop
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Loop video
                continue
            
            try:
                self.frame_queue.put(frame, timeout=1.0)
            except queue.Full:
                pass  # Skip frame if buffer full
    
    def _process_frames(self):
        """Thread function for processing frames."""
        while self.running:
            try:
                frame = self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            
            # Run detection
            detections, inference_time = self.detector.detect(frame)
            
            # Calculate metrics
            bird_count = len(detections)
            avg_mask_area = self._calculate_avg_area(detections, frame.shape)
            movement_index = self._calculate_movement(frame)
            
            # Create result
            result = FrameResult(
                frame_id=self.frame_count,
                timestamp=datetime.now(),
                detections=detections,
                bird_count=bird_count,
                avg_mask_area=avg_mask_area,
                inference_time_ms=inference_time,
                frame=frame if self.config.save_annotated else None
            )
            
            self.frame_count += 1
            self.results_history.append(result)
            
            # Log to CSV
            self._log_result(result, movement_index)
            
            try:
                self.result_queue.put(result, timeout=0.5)
            except queue.Full:
                self.result_queue.get()  # Remove oldest
                self.result_queue.put(result)
    
    def _calculate_avg_area(
        self, 
        detections: List[Detection], 
        frame_shape: tuple
    ) -> float:
        """Calculate average bounding box area as fraction of frame."""
        if not detections:
            return 0.0
        
        frame_area = frame_shape[0] * frame_shape[1]
        total_area = 0
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            box_area = (x2 - x1) * (y2 - y1)
            total_area += box_area / frame_area
        
        return total_area / len(detections)
    
    def _calculate_movement(self, frame: np.ndarray) -> float:
        """Calculate movement index using optical flow."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (21, 21), 0)
        
        if self.prev_gray is None:
            self.prev_gray = gray
            return 0.0
        
        # Frame differencing for movement
        diff = cv2.absdiff(self.prev_gray, gray)
        _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
        
        movement = np.sum(thresh) / 255 / (frame.shape[0] * frame.shape[1])
        self.prev_gray = gray
        self.movement_index = movement
        
        return movement
    
    def _log_result(self, result: FrameResult, movement_index: float):
        """Log result to CSV."""
        det_summary = [
            {"class": d.class_name, "conf": round(d.confidence, 2)}
            for d in result.detections
        ]
        
        self.csv_writer.writerow([
            result.frame_id,
            result.timestamp.isoformat(),
            result.bird_count,
            round(result.avg_mask_area, 4),
            round(movement_index, 4),
            round(result.inference_time_ms, 2),
            json.dumps(det_summary)
        ])
        
        # Flush periodically
        if result.frame_id % 30 == 0:
            self.log_file.flush()
    
    def run(
        self,
        display: bool = True,
        on_frame: Optional[Callable[[FrameResult], None]] = None,
        max_frames: Optional[int] = None
    ):
        """
        Run the stream processor.
        
        Args:
            display: Show video with annotations
            on_frame: Callback for each processed frame
            max_frames: Maximum frames to process (None = infinite)
        """
        self.initialize()
        
        # Open video source
        source = self.config.source
        if source.isdigit():
            source = int(source)
        
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"[INFO] Source FPS: {fps}")
        
        self.running = True
        self.start_time = time.time()
        
        # Start threads
        read_thread = threading.Thread(target=self._read_frames, args=(cap,))
        process_thread = threading.Thread(target=self._process_frames)
        
        read_thread.start()
        process_thread.start()
        
        print("[INFO] Stream processing started. Press 'q' to quit.")
        
        try:
            while self.running:
                try:
                    result = self.result_queue.get(timeout=1.0)
                except queue.Empty:
                    continue
                
                if on_frame:
                    on_frame(result)
                
                if display:
                    frame = result.frame if result.frame is not None else \
                            cv2.imread(str(self.config.source))  # Fallback
                    
                    if frame is not None:
                        annotated = self.detector.draw_detections(
                            frame, result.detections
                        )
                        
                        # Add overlay info
                        self._draw_overlay(annotated, result)
                        
                        cv2.imshow("FlockWatch AI - Live", annotated)
                
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                
                if max_frames and self.frame_count >= max_frames:
                    break
                    
        except KeyboardInterrupt:
            print("\n[INFO] Interrupted by user")
        finally:
            self.stop()
            cap.release()
            cv2.destroyAllWindows()
            read_thread.join(timeout=2.0)
            process_thread.join(timeout=2.0)
    
    def _draw_overlay(self, frame: np.ndarray, result: FrameResult):
        """Draw stats overlay on frame."""
        fps = 1000 / result.inference_time_ms if result.inference_time_ms > 0 else 0
        
        overlay_text = [
            f"Birds: {result.bird_count}",
            f"FPS: {fps:.1f}",
            f"Avg Size: {result.avg_mask_area*100:.1f}%",
            f"Movement: {self.movement_index*100:.1f}%"
        ]
        
        y = 30
        for text in overlay_text:
            cv2.putText(
                frame, text, (10, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2
            )
            y += 30
    
    def stop(self):
        """Stop the processor."""
        self.running = False
        
        if self.log_file:
            self.log_file.close()
        
        elapsed = time.time() - self.start_time if self.start_time else 0
        print(f"\n[COMPLETE] Processed {self.frame_count} frames in {elapsed:.1f}s")
        print(f"  Average FPS: {self.frame_count / elapsed:.1f}" if elapsed > 0 else "")
        
        # Save summary
        self._save_summary()
    
    def _save_summary(self):
        """Save processing summary."""
        if not self.results_history:
            return
        
        summary = {
            "total_frames": self.frame_count,
            "processing_time_s": time.time() - self.start_time if self.start_time else 0,
            "avg_bird_count": np.mean([r.bird_count for r in self.results_history]),
            "max_bird_count": max(r.bird_count for r in self.results_history),
            "avg_inference_ms": np.mean([r.inference_time_ms for r in self.results_history]),
            "detector_stats": self.detector.get_stats()
        }
        
        summary_path = self.output_dir / "processing_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        
        print(f"[SUCCESS] Summary saved: {summary_path}")
    
    def get_latest_metrics(self) -> Dict[str, Any]:
        """Get latest metrics for dashboard."""
        if not self.results_history:
            return {}
        
        recent = self.results_history[-30:]  # Last 30 frames
        
        return {
            "current_count": recent[-1].bird_count if recent else 0,
            "avg_count_30f": np.mean([r.bird_count for r in recent]),
            "avg_size_30f": np.mean([r.avg_mask_area for r in recent]),
            "movement_index": self.movement_index,
            "fps": 1000 / recent[-1].inference_time_ms if recent and recent[-1].inference_time_ms > 0 else 0
        }


def main():
    """CLI entry point for stream processor."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FlockWatch AI Stream Processor")
    parser.add_argument("--model", required=True, help="Path to ONNX model")
    parser.add_argument("--source", required=True, help="Video file or camera index")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--output", default="output", help="Output directory")
    parser.add_argument("--no-display", action="store_true", help="Disable display")
    parser.add_argument("--max-frames", type=int, help="Maximum frames to process")
    
    args = parser.parse_args()
    
    config = StreamConfig(
        model_path=args.model,
        source=args.source,
        conf_threshold=args.conf,
        output_dir=args.output,
        save_annotated=True
    )
    
    processor = StreamProcessor(config)
    processor.run(
        display=not args.no_display,
        max_frames=args.max_frames
    )


if __name__ == "__main__":
    main()
