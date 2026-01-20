"""
FlockWatch AI - YOLO Training Module

Trains YOLO11 models for detection and segmentation on poultry data.
Exports trained models to ONNX for edge deployment.
"""

import os
import yaml
from pathlib import Path
from typing import Optional, Dict, Any
from datetime import datetime


class YOLOTrainer:
    """
    Wrapper for Ultralytics YOLO11 training.
    Supports both detection and segmentation tasks.
    """
    
    def __init__(
        self,
        model_size: str = "n",  # n, s, m, l, x
        task: str = "detect",   # detect or segment
        pretrained: bool = True
    ):
        """
        Initialize trainer.
        
        Args:
            model_size: Model size (n=nano, s=small, etc.)
            task: Task type (detect or segment)
            pretrained: Use pretrained weights
        """
        self.model_size = model_size
        self.task = task
        self.pretrained = pretrained
        self.model = None
        self.results = None
        
        # Determine model name (YOLO11)
        if task == "segment":
            self.model_name = f"yolo11{model_size}-seg.pt"
        else:
            self.model_name = f"yolo11{model_size}.pt"
    
    def load_model(self):
        """Load the YOLO model."""
        from ultralytics import YOLO
        
        print(f"[INFO] Loading model: {self.model_name}")
        self.model = YOLO(self.model_name)
        return self
    
    def train(
        self,
        data_yaml: str,
        epochs: int = 100,
        imgsz: int = 640,
        batch: int = 16,
        patience: int = 20,
        save_dir: str = "runs",
        project_name: str = "flockwatch",
        **kwargs
    ) -> Dict[str, Any]:
        """
        Train the model.
        
        Args:
            data_yaml: Path to data.yaml configuration
            epochs: Number of training epochs
            imgsz: Image size
            batch: Batch size
            patience: Early stopping patience
            save_dir: Directory to save results
            project_name: Project name for organization
            **kwargs: Additional YOLO training arguments
            
        Returns:
            Training results dictionary
        """
        if self.model is None:
            self.load_model()
        
        print(f"\n[INFO] Starting training...")
        print(f"  Data: {data_yaml}")
        print(f"  Epochs: {epochs}")
        print(f"  Image size: {imgsz}")
        print(f"  Batch size: {batch}")
        
        # Train
        self.results = self.model.train(
            data=data_yaml,
            epochs=epochs,
            imgsz=imgsz,
            batch=batch,
            patience=patience,
            project=save_dir,
            name=f"{project_name}_{self.task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            save=True,
            plots=True,
            **kwargs
        )
        
        return self._extract_metrics()
    
    def _extract_metrics(self) -> Dict[str, Any]:
        """Extract key metrics from training results."""
        if self.results is None:
            return {}
        
        metrics = {
            "epochs_completed": getattr(self.results, 'epoch', 0),
            "best_model_path": str(self.results.save_dir / "weights" / "best.pt"),
            "last_model_path": str(self.results.save_dir / "weights" / "last.pt"),
        }
        
        # Add mAP metrics if available
        if hasattr(self.results, 'results_dict'):
            rd = self.results.results_dict
            metrics.update({
                "mAP50": rd.get("metrics/mAP50(B)", None),
                "mAP50-95": rd.get("metrics/mAP50-95(B)", None),
                "precision": rd.get("metrics/precision(B)", None),
                "recall": rd.get("metrics/recall(B)", None),
            })
        
        return metrics
    
    def validate(self, data_yaml: Optional[str] = None) -> Dict[str, Any]:
        """
        Run validation on trained model.
        
        Args:
            data_yaml: Path to data.yaml (uses training data if not specified)
            
        Returns:
            Validation metrics
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")
        
        print("[INFO] Running validation...")
        results = self.model.val(data=data_yaml)
        
        return {
            "mAP50": results.box.map50,
            "mAP50-95": results.box.map,
            "precision": results.box.mp,
            "recall": results.box.mr,
        }
    
    def export_onnx(
        self,
        model_path: Optional[str] = None,
        imgsz: int = 640,
        simplify: bool = True,
        dynamic: bool = False,
        opset: int = 12
    ) -> str:
        """
        Export model to ONNX format.
        
        Args:
            model_path: Path to .pt model (uses best.pt if not specified)
            imgsz: Image size
            simplify: Simplify ONNX graph
            dynamic: Enable dynamic input shapes
            opset: ONNX opset version
            
        Returns:
            Path to exported ONNX model
        """
        from ultralytics import YOLO
        
        # Load specific model if path provided
        if model_path:
            model = YOLO(model_path)
        elif self.model:
            model = self.model
        else:
            raise RuntimeError("No model available for export")
        
        print(f"[INFO] Exporting to ONNX...")
        print(f"  Image size: {imgsz}")
        print(f"  Simplify: {simplify}")
        print(f"  Opset: {opset}")
        
        onnx_path = model.export(
            format="onnx",
            imgsz=imgsz,
            simplify=simplify,
            dynamic=dynamic,
            opset=opset
        )
        
        print(f"[SUCCESS] Exported: {onnx_path}")
        return str(onnx_path)


class TrainingPipeline:
    """
    End-to-end training pipeline for FlockWatch.
    Trains both detection and segmentation models.
    """
    
    def __init__(
        self,
        data_yaml: str,
        output_dir: str = "models",
        model_size: str = "n"
    ):
        self.data_yaml = data_yaml
        self.output_dir = Path(output_dir)
        self.model_size = model_size
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def run_full_pipeline(
        self,
        epochs: int = 100,
        batch_size: int = 16,
        train_seg: bool = True
    ) -> Dict[str, Any]:
        """
        Run complete training pipeline.
        
        Args:
            epochs: Training epochs
            batch_size: Batch size
            train_seg: Also train segmentation model
            
        Returns:
            Results for all trained models
        """
        results = {}
        
        # Train detection model
        print("\n" + "="*60)
        print("PHASE 1: Training Detection Model")
        print("="*60)
        
        det_trainer = YOLOTrainer(model_size=self.model_size, task="detect")
        det_metrics = det_trainer.train(
            data_yaml=self.data_yaml,
            epochs=epochs,
            batch=batch_size,
            save_dir=str(self.output_dir / "runs")
        )
        
        # Export detection model
        det_onnx = det_trainer.export_onnx()
        results["detection"] = {
            "metrics": det_metrics,
            "onnx_path": det_onnx
        }
        
        # Train segmentation model
        if train_seg:
            print("\n" + "="*60)
            print("PHASE 2: Training Segmentation Model")
            print("="*60)
            
            seg_trainer = YOLOTrainer(model_size=self.model_size, task="segment")
            seg_metrics = seg_trainer.train(
                data_yaml=self.data_yaml,
                epochs=epochs,
                batch=batch_size,
                save_dir=str(self.output_dir / "runs")
            )
            
            # Export segmentation model
            seg_onnx = seg_trainer.export_onnx()
            results["segmentation"] = {
                "metrics": seg_metrics,
                "onnx_path": seg_onnx
            }
        
        # Save pipeline report
        self._save_report(results)
        
        return results
    
    def _save_report(self, results: Dict):
        """Save training report to JSON."""
        import json
        
        report_path = self.output_dir / "training_report.json"
        with open(report_path, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"\n[SUCCESS] Training report saved: {report_path}")


def main():
    """CLI entry point for training."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FlockWatch AI Training")
    parser.add_argument("--data", required=True, help="Path to data.yaml")
    parser.add_argument("--epochs", type=int, default=100, help="Training epochs")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--model-size", default="n", choices=["n", "s", "m", "l", "x"])
    parser.add_argument("--output", default="models", help="Output directory")
    parser.add_argument("--task", default="both", choices=["detect", "segment", "both"])
    parser.add_argument("--export-only", help="Only export existing model to ONNX")
    
    args = parser.parse_args()
    
    if args.export_only:
        trainer = YOLOTrainer()
        trainer.export_onnx(model_path=args.export_only)
        return
    
    if args.task == "both":
        pipeline = TrainingPipeline(
            data_yaml=args.data,
            output_dir=args.output,
            model_size=args.model_size
        )
        results = pipeline.run_full_pipeline(
            epochs=args.epochs,
            batch_size=args.batch
        )
    else:
        trainer = YOLOTrainer(model_size=args.model_size, task=args.task)
        trainer.train(
            data_yaml=args.data,
            epochs=args.epochs,
            batch=args.batch
        )
        trainer.export_onnx()
    
    print("\n[COMPLETE] Training finished!")


if __name__ == "__main__":
    main()
