"""
FlockWatch AI - ONNX Detector Module

High-performance inference using ONNX Runtime.
Implements manual preprocessing and postprocessing to demonstrate
deep CV pipeline understanding (vs just using model.predict()).
"""

import cv2
import numpy as np
import onnxruntime as ort
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import time


@dataclass
class Detection:
    """Single detection result."""
    class_id: int
    class_name: str
    confidence: float
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    mask: Optional[np.ndarray] = None
    mask_area: Optional[float] = None


class ONNXDetector:
    """
    ONNX Runtime based detector with manual pre/post processing.
    Optimized for real-time inference on poultry footage.
    """
    
    def __init__(
        self,
        model_path: str,
        class_names: List[str] = None,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: Tuple[int, int] = (640, 640)
    ):
        """
        Initialize ONNX detector.
        
        Args:
            model_path: Path to ONNX model
            class_names: List of class names
            conf_threshold: Confidence threshold
            iou_threshold: NMS IoU threshold
            input_size: Model input size (width, height)
        """
        self.model_path = Path(model_path)
        self.class_names = class_names or ["chicken"]
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        
        # Initialize ONNX Runtime session
        self.session = self._create_session()
        
        # Get model metadata
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]
        
        # Timing stats
        self.inference_times = []
    
    def _create_session(self) -> ort.InferenceSession:
        """Create optimized ONNX Runtime session."""
        # Configure providers (prefer GPU if available)
        providers = []
        
        # Check for CUDA
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            providers.append(('CUDAExecutionProvider', {
                'device_id': 0,
                'arena_extend_strategy': 'kSameAsRequested',
            }))
        
        # Check for CoreML (macOS)
        if 'CoreMLExecutionProvider' in ort.get_available_providers():
            providers.append('CoreMLExecutionProvider')
        
        # Fallback to CPU
        providers.append('CPUExecutionProvider')
        
        # Session options for optimization
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess_options.intra_op_num_threads = 4
        
        print(f"[INFO] Loading ONNX model: {self.model_path}")
        print(f"[INFO] Available providers: {providers}")
        
        return ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=providers
        )
    
    def preprocess(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Preprocess image for YOLO inference.
        
        Manual implementation to demonstrate CV expertise.
        
        Args:
            image: BGR image (HxWxC)
            
        Returns:
            Preprocessed tensor and metadata for postprocessing
        """
        original_shape = image.shape[:2]  # (H, W)
        
        # Letterbox resize
        img, ratio, (dw, dh) = self._letterbox(
            image, 
            new_shape=self.input_size,
            auto=False,
            scaleFill=False,
            scaleup=True
        )
        
        # BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # HWC to CHW
        img = img.transpose(2, 0, 1)
        
        # Normalize to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Add batch dimension
        img = np.expand_dims(img, axis=0)
        
        # Ensure contiguous memory
        img = np.ascontiguousarray(img)
        
        metadata = {
            "original_shape": original_shape,
            "ratio": ratio,
            "pad": (dw, dh)
        }
        
        return img, metadata
    
    def _letterbox(
        self,
        img: np.ndarray,
        new_shape: Tuple[int, int] = (640, 640),
        color: Tuple[int, int, int] = (114, 114, 114),
        auto: bool = True,
        scaleFill: bool = False,
        scaleup: bool = True
    ) -> Tuple[np.ndarray, float, Tuple[int, int]]:
        """
        Resize and pad image while maintaining aspect ratio.
        
        Args:
            img: Input image
            new_shape: Target size
            color: Padding color
            auto: Minimum rectangle
            scaleFill: Stretch to fill
            scaleup: Allow scaling up
            
        Returns:
            Resized image, scale ratio, padding (dw, dh)
        """
        shape = img.shape[:2]  # current shape [height, width]
        
        if isinstance(new_shape, int):
            new_shape = (new_shape, new_shape)
        
        # Scale ratio (new / old)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        if not scaleup:
            r = min(r, 1.0)
        
        # Compute padding
        ratio = r
        new_unpad = int(round(shape[1] * r)), int(round(shape[0] * r))
        dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
        
        if auto:
            dw, dh = np.mod(dw, 32), np.mod(dh, 32)
        elif scaleFill:
            dw, dh = 0.0, 0.0
            new_unpad = (new_shape[1], new_shape[0])
            ratio = new_shape[1] / shape[1], new_shape[0] / shape[0]
        
        dw /= 2
        dh /= 2
        
        if shape[::-1] != new_unpad:
            img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
        
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        img = cv2.copyMakeBorder(
            img, top, bottom, left, right, 
            cv2.BORDER_CONSTANT, value=color
        )
        
        return img, ratio, (dw, dh)
    
    def postprocess(
        self,
        outputs: List[np.ndarray],
        metadata: Dict
    ) -> List[Detection]:
        """
        Postprocess YOLO outputs.
        
        Manual NMS implementation to demonstrate understanding.
        
        Args:
            outputs: Raw model outputs
            metadata: Preprocessing metadata
            
        Returns:
            List of Detection objects
        """
        predictions = outputs[0]  # Shape: (1, num_classes+4, num_boxes) or (1, num_boxes, num_classes+4)
        
        # Handle different output formats
        if predictions.shape[1] < predictions.shape[2]:
            predictions = predictions.transpose(0, 2, 1)  # (1, num_boxes, num_classes+4)
        
        predictions = predictions[0]  # Remove batch dimension
        
        # Extract boxes and scores
        # YOLO format: [x_center, y_center, width, height, class_scores...]
        boxes = predictions[:, :4]
        scores = predictions[:, 4:]
        
        # Get class predictions
        class_ids = np.argmax(scores, axis=1)
        confidences = np.max(scores, axis=1)
        
        # Filter by confidence
        mask = confidences > self.conf_threshold
        boxes = boxes[mask]
        class_ids = class_ids[mask]
        confidences = confidences[mask]
        
        if len(boxes) == 0:
            return []
        
        # Convert to x1, y1, x2, y2 format
        boxes_xyxy = self._xywh_to_xyxy(boxes)
        
        # Apply NMS
        keep_indices = self._nms(boxes_xyxy, confidences, self.iou_threshold)
        
        # Scale boxes back to original image
        boxes_xyxy = boxes_xyxy[keep_indices]
        class_ids = class_ids[keep_indices]
        confidences = confidences[keep_indices]
        
        # Rescale to original image coordinates
        boxes_xyxy = self._rescale_boxes(
            boxes_xyxy,
            self.input_size,
            metadata["original_shape"],
            metadata["ratio"],
            metadata["pad"]
        )
        
        # Create Detection objects
        detections = []
        for i, (box, cls_id, conf) in enumerate(zip(boxes_xyxy, class_ids, confidences)):
            detections.append(Detection(
                class_id=int(cls_id),
                class_name=self.class_names[int(cls_id)] if int(cls_id) < len(self.class_names) else "unknown",
                confidence=float(conf),
                bbox=tuple(map(int, box))
            ))
        
        return detections
    
    def _xywh_to_xyxy(self, boxes: np.ndarray) -> np.ndarray:
        """Convert boxes from center format to corner format."""
        xyxy = np.zeros_like(boxes)
        xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2  # x1
        xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2  # y1
        xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2  # x2
        xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2  # y2
        return xyxy
    
    def _nms(
        self,
        boxes: np.ndarray,
        scores: np.ndarray,
        iou_threshold: float
    ) -> List[int]:
        """
        Non-Maximum Suppression.
        
        Manual implementation for educational purposes.
        """
        # Sort by score
        order = scores.argsort()[::-1]
        
        keep = []
        while len(order) > 0:
            i = order[0]
            keep.append(i)
            
            if len(order) == 1:
                break
            
            # Compute IoU with remaining boxes
            xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
            yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
            xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
            yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
            
            w = np.maximum(0, xx2 - xx1)
            h = np.maximum(0, yy2 - yy1)
            intersection = w * h
            
            area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
            area_others = (boxes[order[1:], 2] - boxes[order[1:], 0]) * \
                         (boxes[order[1:], 3] - boxes[order[1:], 1])
            union = area_i + area_others - intersection
            
            iou = intersection / (union + 1e-6)
            
            # Keep boxes with IoU below threshold
            inds = np.where(iou <= iou_threshold)[0]
            order = order[inds + 1]
        
        return keep
    
    def _rescale_boxes(
        self,
        boxes: np.ndarray,
        input_size: Tuple[int, int],
        original_shape: Tuple[int, int],
        ratio: float,
        pad: Tuple[float, float]
    ) -> np.ndarray:
        """Rescale boxes from model input to original image coordinates."""
        boxes[:, [0, 2]] -= pad[0]  # x padding
        boxes[:, [1, 3]] -= pad[1]  # y padding
        boxes[:, :4] /= ratio
        
        # Clip to image bounds
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, original_shape[1])
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, original_shape[0])
        
        return boxes
    
    def detect(self, image: np.ndarray) -> Tuple[List[Detection], float]:
        """
        Run detection on a single image.
        
        Args:
            image: BGR image
            
        Returns:
            List of detections and inference time
        """
        start_time = time.perf_counter()
        
        # Preprocess
        input_tensor, metadata = self.preprocess(image)
        
        # Inference
        outputs = self.session.run(self.output_names, {self.input_name: input_tensor})
        
        # Postprocess
        detections = self.postprocess(outputs, metadata)
        
        inference_time = (time.perf_counter() - start_time) * 1000  # ms
        self.inference_times.append(inference_time)
        
        return detections, inference_time
    
    def draw_detections(
        self,
        image: np.ndarray,
        detections: List[Detection],
        show_labels: bool = True,
        show_conf: bool = True
    ) -> np.ndarray:
        """Draw detection boxes on image."""
        img = image.copy()
        
        colors = {
            "chicken": (0, 255, 0),  # Green
        }
        default_color = (255, 128, 0)  # Orange
        
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = colors.get(det.class_name, default_color)
            
            # Draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            
            # Draw label
            if show_labels:
                label = det.class_name
                if show_conf:
                    label += f" {det.confidence:.2f}"
                
                (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                cv2.rectangle(img, (x1, y1 - 20), (x1 + w, y1), color, -1)
                cv2.putText(
                    img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
                )
        
        return img
    
    def get_stats(self) -> Dict[str, float]:
        """Get inference statistics."""
        if not self.inference_times:
            return {}
        
        times = np.array(self.inference_times)
        return {
            "avg_inference_ms": float(np.mean(times)),
            "min_inference_ms": float(np.min(times)),
            "max_inference_ms": float(np.max(times)),
            "fps": float(1000 / np.mean(times)) if np.mean(times) > 0 else 0,
            "total_inferences": len(times)
        }


def main():
    """Test the detector on a sample image/video."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FlockWatch AI ONNX Detector")
    parser.add_argument("--model", required=True, help="Path to ONNX model")
    parser.add_argument("--source", required=True, help="Image or video path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--output", help="Output path")
    
    args = parser.parse_args()
    
    detector = ONNXDetector(
        model_path=args.model,
        conf_threshold=args.conf
    )
    
    # Check if source is video or image
    source = Path(args.source)
    if source.suffix.lower() in ['.mp4', '.avi', '.mov', '.mkv']:
        # Video processing
        cap = cv2.VideoCapture(str(source))
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            detections, time_ms = detector.detect(frame)
            annotated = detector.draw_detections(frame, detections)
            
            # Add FPS overlay
            cv2.putText(
                annotated, f"FPS: {1000/time_ms:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
            )
            
            cv2.imshow("FlockWatch AI", annotated)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
    else:
        # Single image
        image = cv2.imread(str(source))
        detections, time_ms = detector.detect(image)
        annotated = detector.draw_detections(image, detections)
        
        print(f"[INFO] Found {len(detections)} detections in {time_ms:.1f}ms")
        for det in detections:
            print(f"  - {det.class_name}: {det.confidence:.2f}")
        
        if args.output:
            cv2.imwrite(args.output, annotated)
            print(f"[SUCCESS] Saved: {args.output}")
        else:
            cv2.imshow("FlockWatch AI", annotated)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
    
    # Print stats
    print("\n[STATS]")
    for key, value in detector.get_stats().items():
        print(f"  {key}: {value:.2f}")


if __name__ == "__main__":
    main()
