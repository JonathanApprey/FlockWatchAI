"""
FlockWatch AI - Model Evaluation Module

Generates precision-recall curves, confusion matrices, and mAP metrics.
"""

import os
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class DetectionResult:
    """Single detection result."""
    class_id: int
    confidence: float
    bbox: Tuple[float, float, float, float]  # x1, y1, x2, y2
    mask_area: Optional[float] = None


class Evaluator:
    """
    Model evaluation with precision-recall curves and mAP calculation.
    """
    
    def __init__(self, class_names: List[str], iou_threshold: float = 0.5):
        self.class_names = class_names
        self.iou_threshold = iou_threshold
        self.predictions = []
        self.ground_truths = []
    
    def add_prediction(
        self,
        image_id: str,
        detections: List[DetectionResult],
        ground_truth: List[DetectionResult]
    ):
        """Add predictions and ground truth for an image."""
        self.predictions.append({
            "image_id": image_id,
            "detections": detections
        })
        self.ground_truths.append({
            "image_id": image_id,
            "annotations": ground_truth
        })
    
    def compute_iou(
        self,
        box1: Tuple[float, float, float, float],
        box2: Tuple[float, float, float, float]
    ) -> float:
        """Compute IoU between two bounding boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def compute_precision_recall(
        self,
        class_id: Optional[int] = None
    ) -> Tuple[List[float], List[float], List[float]]:
        """
        Compute precision-recall curve.
        
        Args:
            class_id: Specific class to evaluate (None for all)
            
        Returns:
            (precisions, recalls, thresholds)
        """
        # Gather all predictions and sort by confidence
        all_preds = []
        total_gt = 0
        
        for pred, gt in zip(self.predictions, self.ground_truths):
            for det in pred["detections"]:
                if class_id is None or det.class_id == class_id:
                    all_preds.append({
                        "image_id": pred["image_id"],
                        "detection": det,
                        "matched": False
                    })
            
            for ann in gt["annotations"]:
                if class_id is None or ann.class_id == class_id:
                    total_gt += 1
        
        # Sort by confidence (descending)
        all_preds.sort(key=lambda x: x["detection"].confidence, reverse=True)
        
        # Compute precision/recall at each threshold
        precisions = []
        recalls = []
        thresholds = []
        
        tp = 0
        fp = 0
        
        for pred in all_preds:
            image_id = pred["image_id"]
            det = pred["detection"]
            
            # Find matching ground truth
            matched = False
            gt_entry = next(
                (gt for gt in self.ground_truths if gt["image_id"] == image_id),
                None
            )
            
            if gt_entry:
                for ann in gt_entry["annotations"]:
                    if (class_id is None or ann.class_id == class_id) and \
                       self.compute_iou(det.bbox, ann.bbox) >= self.iou_threshold:
                        if not getattr(ann, '_matched', False):
                            matched = True
                            ann._matched = True
                            break
            
            if matched:
                tp += 1
            else:
                fp += 1
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0
            recall = tp / total_gt if total_gt > 0 else 0
            
            precisions.append(precision)
            recalls.append(recall)
            thresholds.append(det.confidence)
        
        return precisions, recalls, thresholds
    
    def compute_ap(self, precisions: List[float], recalls: List[float]) -> float:
        """Compute Average Precision (area under PR curve)."""
        if not precisions or not recalls:
            return 0.0
        
        # Add sentinel values
        precisions = [0.0] + precisions + [0.0]
        recalls = [0.0] + recalls + [1.0]
        
        # Make precision monotonically decreasing
        for i in range(len(precisions) - 2, -1, -1):
            precisions[i] = max(precisions[i], precisions[i + 1])
        
        # Compute area under curve
        ap = 0.0
        for i in range(1, len(recalls)):
            ap += (recalls[i] - recalls[i - 1]) * precisions[i]
        
        return ap
    
    def compute_map(self, iou_thresholds: List[float] = None) -> Dict[str, float]:
        """
        Compute mAP at various IoU thresholds.
        
        Args:
            iou_thresholds: List of IoU thresholds (default: [0.5, 0.75])
            
        Returns:
            Dictionary with mAP values
        """
        if iou_thresholds is None:
            iou_thresholds = [0.5, 0.75]
        
        results = {}
        
        for iou_thresh in iou_thresholds:
            self.iou_threshold = iou_thresh
            
            aps = []
            for class_id in range(len(self.class_names)):
                # Reset matched status
                for gt in self.ground_truths:
                    for ann in gt["annotations"]:
                        ann._matched = False
                
                precisions, recalls, _ = self.compute_precision_recall(class_id)
                ap = self.compute_ap(precisions, recalls)
                aps.append(ap)
            
            results[f"mAP@{iou_thresh}"] = np.mean(aps) if aps else 0.0
        
        # mAP50-95 (COCO style)
        coco_thresholds = np.arange(0.5, 1.0, 0.05)
        coco_aps = []
        for iou_thresh in coco_thresholds:
            self.iou_threshold = iou_thresh
            for class_id in range(len(self.class_names)):
                for gt in self.ground_truths:
                    for ann in gt["annotations"]:
                        ann._matched = False
                precisions, recalls, _ = self.compute_precision_recall(class_id)
                coco_aps.append(self.compute_ap(precisions, recalls))
        
        results["mAP@0.5:0.95"] = np.mean(coco_aps) if coco_aps else 0.0
        
        return results
    
    def generate_report(self, output_dir: str) -> Dict:
        """
        Generate comprehensive evaluation report.
        
        Args:
            output_dir: Directory to save report and plots
            
        Returns:
            Full evaluation report
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        report = {
            "class_names": self.class_names,
            "metrics": self.compute_map(),
            "per_class": {}
        }
        
        # Per-class metrics
        for class_id, class_name in enumerate(self.class_names):
            for gt in self.ground_truths:
                for ann in gt["annotations"]:
                    ann._matched = False
            
            self.iou_threshold = 0.5
            precisions, recalls, thresholds = self.compute_precision_recall(class_id)
            
            report["per_class"][class_name] = {
                "AP@0.5": self.compute_ap(precisions, recalls),
                "num_predictions": sum(
                    1 for p in self.predictions 
                    for d in p["detections"] 
                    if d.class_id == class_id
                ),
                "num_ground_truth": sum(
                    1 for gt in self.ground_truths 
                    for a in gt["annotations"] 
                    if a.class_id == class_id
                )
            }
        
        # Save report
        report_path = output_dir / "evaluation_report.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"[SUCCESS] Evaluation report saved: {report_path}")
        return report


def evaluate_yolo_model(model_path: str, data_yaml: str, output_dir: str):
    """
    Evaluate a trained YOLO model.
    
    Args:
        model_path: Path to trained model
        data_yaml: Path to data.yaml
        output_dir: Output directory for results
    """
    from ultralytics import YOLO
    
    print(f"[INFO] Evaluating model: {model_path}")
    
    model = YOLO(model_path)
    results = model.val(data=data_yaml, save_json=True, plots=True)
    
    # Print results
    print("\n[EVALUATION RESULTS]")
    print(f"  mAP50: {results.box.map50:.4f}")
    print(f"  mAP50-95: {results.box.map:.4f}")
    print(f"  Precision: {results.box.mp:.4f}")
    print(f"  Recall: {results.box.mr:.4f}")
    
    return results


def main():
    """CLI entry point for evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FlockWatch AI Evaluation")
    parser.add_argument("--model", required=True, help="Path to model")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--output", default="evaluation", help="Output directory")
    
    args = parser.parse_args()
    
    evaluate_yolo_model(args.model, args.data, args.output)


if __name__ == "__main__":
    main()
