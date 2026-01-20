"""
FlockWatch AI - Preprocessing Module

Video frame extraction, image normalization, and data preparation pipeline.
Handles conversion of raw video into training-ready image datasets.
"""

import os
import cv2
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, List, Generator
from dataclasses import dataclass
from tqdm import tqdm


@dataclass
class FrameConfig:
    """Configuration for frame extraction."""
    target_size: Tuple[int, int] = (640, 640)  # YOLO default
    frame_interval: int = 5  # Extract every Nth frame
    normalize: bool = True
    output_format: str = "jpg"  # jpg or png
    quality: int = 95  # JPEG quality


class VideoProcessor:
    """
    Extracts and preprocesses frames from video files.
    Optimized for poultry monitoring footage.
    """
    
    def __init__(self, config: Optional[FrameConfig] = None):
        self.config = config or FrameConfig()
    
    def extract_frames(
        self, 
        video_path: str, 
        output_dir: str,
        max_frames: Optional[int] = None
    ) -> List[Path]:
        """
        Extract frames from video file.
        
        Args:
            video_path: Path to video file
            output_dir: Directory to save frames
            max_frames: Maximum number of frames to extract
            
        Returns:
            List of paths to extracted frames
        """
        video_path = Path(video_path)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")
        
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        print(f"[INFO] Video: {video_path.name}")
        print(f"[INFO] Total frames: {total_frames}, FPS: {fps:.2f}")
        
        extracted_paths = []
        frame_idx = 0
        saved_count = 0
        
        with tqdm(total=min(total_frames, max_frames or total_frames)) as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                if frame_idx % self.config.frame_interval == 0:
                    # Process frame
                    processed = self._process_frame(frame)
                    
                    # Save frame
                    filename = f"frame_{saved_count:06d}.{self.config.output_format}"
                    output_path = output_dir / filename
                    
                    if self.config.output_format == "jpg":
                        cv2.imwrite(str(output_path), processed, 
                                   [cv2.IMWRITE_JPEG_QUALITY, self.config.quality])
                    else:
                        cv2.imwrite(str(output_path), processed)
                    
                    extracted_paths.append(output_path)
                    saved_count += 1
                    pbar.update(1)
                    
                    if max_frames and saved_count >= max_frames:
                        break
                
                frame_idx += 1
        
        cap.release()
        print(f"[SUCCESS] Extracted {saved_count} frames to {output_dir}")
        return extracted_paths
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Apply preprocessing to a single frame.
        
        Args:
            frame: BGR image array
            
        Returns:
            Processed frame
        """
        # Resize with letterboxing (maintain aspect ratio)
        frame = self._letterbox_resize(frame, self.config.target_size)
        
        # Normalize if requested (for visualization, keep 0-255 for saving)
        # Actual normalization happens at inference time
        
        return frame
    
    def _letterbox_resize(
        self, 
        image: np.ndarray, 
        target_size: Tuple[int, int],
        color: Tuple[int, int, int] = (114, 114, 114)
    ) -> np.ndarray:
        """
        Resize image with letterboxing to maintain aspect ratio.
        Standard practice for YOLO models.
        
        Args:
            image: Input image
            target_size: (width, height)
            color: Padding color (gray by default)
            
        Returns:
            Letterboxed image
        """
        h, w = image.shape[:2]
        target_w, target_h = target_size
        
        # Calculate scaling factor
        scale = min(target_w / w, target_h / h)
        new_w, new_h = int(w * scale), int(h * scale)
        
        # Resize
        resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # Create canvas and center image
        canvas = np.full((target_h, target_w, 3), color, dtype=np.uint8)
        x_offset = (target_w - new_w) // 2
        y_offset = (target_h - new_h) // 2
        canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
        
        return canvas
    
    def frames_generator(
        self, 
        video_path: str,
        batch_size: int = 1
    ) -> Generator[np.ndarray, None, None]:
        """
        Generator that yields processed frames for real-time inference.
        Memory-efficient for large videos.
        
        Args:
            video_path: Path to video
            batch_size: Number of frames per batch
            
        Yields:
            Batch of processed frames
        """
        cap = cv2.VideoCapture(str(video_path))
        batch = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            processed = self._process_frame(frame)
            batch.append(processed)
            
            if len(batch) >= batch_size:
                yield np.array(batch)
                batch = []
        
        if batch:
            yield np.array(batch)
        
        cap.release()


class ImageNormalizer:
    """
    Handles image normalization for model input.
    Supports various normalization schemes.
    """
    
    @staticmethod
    def normalize_yolo(image: np.ndarray) -> np.ndarray:
        """
        Normalize for YOLO models (0-1 range, RGB).
        
        Args:
            image: BGR uint8 image
            
        Returns:
            RGB float32 image in [0, 1]
        """
        # BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Normalize to [0, 1]
        return image.astype(np.float32) / 255.0
    
    @staticmethod
    def normalize_imagenet(image: np.ndarray) -> np.ndarray:
        """
        Normalize using ImageNet statistics.
        
        Args:
            image: BGR uint8 image
            
        Returns:
            Normalized float32 image
        """
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = image.astype(np.float32) / 255.0
        image = (image - mean) / std
        
        return image
    
    @staticmethod
    def denormalize(image: np.ndarray, method: str = "yolo") -> np.ndarray:
        """
        Reverse normalization for visualization.
        
        Args:
            image: Normalized image
            method: Normalization method used
            
        Returns:
            uint8 image for display
        """
        if method == "yolo":
            return (image * 255).clip(0, 255).astype(np.uint8)
        elif method == "imagenet":
            mean = np.array([0.485, 0.456, 0.406])
            std = np.array([0.229, 0.224, 0.225])
            image = image * std + mean
            return (image * 255).clip(0, 255).astype(np.uint8)
        return image


def main():
    """CLI entry point for preprocessing."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FlockWatch AI Preprocessing")
    parser.add_argument("--video", required=True, help="Path to video file")
    parser.add_argument("--output", default="data/processed/frames", help="Output directory")
    parser.add_argument("--size", nargs=2, type=int, default=[640, 640], help="Target size")
    parser.add_argument("--interval", type=int, default=5, help="Frame extraction interval")
    parser.add_argument("--max-frames", type=int, help="Maximum frames to extract")
    
    args = parser.parse_args()
    
    config = FrameConfig(
        target_size=tuple(args.size),
        frame_interval=args.interval
    )
    
    processor = VideoProcessor(config)
    frames = processor.extract_frames(
        args.video, 
        args.output,
        max_frames=args.max_frames
    )
    
    print(f"\n[COMPLETE] Extracted {len(frames)} frames")


if __name__ == "__main__":
    main()
