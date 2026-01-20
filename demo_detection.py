#!/usr/bin/env python3
"""
FlockWatch AI - Live Detection Demo
Clean visualization with boxes only (no per-box labels).

Usage:
    python demo_detection.py                    # Use test images
    python demo_detection.py --source 0        # Webcam
    python demo_detection.py --source video.mp4
"""

import argparse
import cv2
import time
import numpy as np
from pathlib import Path


def draw_clean_boxes(frame, boxes, color=(0, 255, 0), thickness=2):
    """Draw clean bounding boxes without labels."""
    annotated = frame.copy()
    for box in boxes:
        x1, y1, x2, y2 = map(int, box[:4])
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
    return annotated


def add_info_overlay(frame, count, inference_ms, show_help=True):
    """Add a clean info panel at the top."""
    h, w = frame.shape[:2]
    
    # Semi-transparent overlay bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 80), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.6, frame, 0.4, 0)
    
    # Info text
    fps = 1000 / inference_ms if inference_ms > 0 else 0
    cv2.putText(frame, f"Chickens Detected: {count}", (15, 35),
               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
    cv2.putText(frame, f"Speed: {inference_ms:.0f}ms | {fps:.0f} FPS", (15, 65),
               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1)
    
    if show_help:
        cv2.putText(frame, "Q=Quit | Any key=Next", (w - 200, 35),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    
    return frame


def run_detection(source, conf=0.4, use_yolo=True):
    """Run detection on video source with clean visualization."""
    
    if use_yolo:
        from ultralytics import YOLO
        model = YOLO('models/chicken_detect_yolo11/weights/best.pt')
        print(f"[INFO] Loaded YOLO11 model")
    else:
        from src.inference.detector import ONNXDetector
        model = ONNXDetector('models/chicken_detector.onnx', conf_threshold=conf)
        print(f"[INFO] Loaded ONNX model")
    
    # Determine source type
    if source is None:
        # Use test images as slideshow
        test_dir = Path('Chicken/test/images')
        if not test_dir.exists():
            print("[ERROR] No test images found!")
            return
        images = sorted(test_dir.glob('*.jpg'))[:20]
        print(f"[INFO] Running demo on {len(images)} test images")
        print("[INFO] Press any key for next image, 'q' to quit")
        
        for img_path in images:
            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            
            # Run inference
            start = time.time()
            if use_yolo:
                results = model.predict(frame, conf=conf, verbose=False)
                boxes = results[0].boxes.xyxy.cpu().numpy()
                num_detections = len(boxes)
            else:
                detections, _ = model.detect(frame)
                boxes = [d.bbox for d in detections]
                num_detections = len(detections)
            
            inference_time = (time.time() - start) * 1000
            
            # Draw clean boxes (no labels)
            annotated = draw_clean_boxes(frame, boxes, color=(0, 255, 0), thickness=2)
            annotated = add_info_overlay(annotated, num_detections, inference_time)
            
            # Display
            cv2.imshow('FlockWatch AI', annotated)
            key = cv2.waitKey(0)
            if key == ord('q'):
                break
    
    elif str(source).isdigit():
        # Webcam
        cap = cv2.VideoCapture(int(source))
        print(f"[INFO] Opening webcam {source}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            start = time.time()
            if use_yolo:
                results = model.predict(frame, conf=conf, verbose=False)
                boxes = results[0].boxes.xyxy.cpu().numpy()
                num_detections = len(boxes)
            else:
                detections, _ = model.detect(frame)
                boxes = [d.bbox for d in detections]
                num_detections = len(detections)
            
            inference_time = (time.time() - start) * 1000
            
            annotated = draw_clean_boxes(frame, boxes)
            annotated = add_info_overlay(annotated, num_detections, inference_time, show_help=False)
            
            cv2.imshow('FlockWatch AI', annotated)
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
    
    else:
        # Video file
        cap = cv2.VideoCapture(source)
        print(f"[INFO] Processing video: {source}")
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            start = time.time()
            if use_yolo:
                results = model.predict(frame, conf=conf, verbose=False)
                boxes = results[0].boxes.xyxy.cpu().numpy()
                num_detections = len(boxes)
            else:
                detections, _ = model.detect(frame)
                boxes = [d.bbox for d in detections]
                num_detections = len(detections)
            
            inference_time = (time.time() - start) * 1000
            
            annotated = draw_clean_boxes(frame, boxes)
            annotated = add_info_overlay(annotated, num_detections, inference_time, show_help=False)
            
            cv2.imshow('FlockWatch AI', annotated)
            if cv2.waitKey(1) == ord('q'):
                break
        
        cap.release()
    
    cv2.destroyAllWindows()
    print("[INFO] Detection demo finished")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='FlockWatch AI Live Detection')
    parser.add_argument('--source', type=str, default=None,
                       help='Video source (0 for webcam, path for video, None for test images)')
    parser.add_argument('--conf', type=float, default=0.4,
                       help='Confidence threshold (higher = fewer detections)')
    parser.add_argument('--onnx', action='store_true',
                       help='Use ONNX model instead of PyTorch')
    
    args = parser.parse_args()
    run_detection(args.source, conf=args.conf, use_yolo=not args.onnx)
