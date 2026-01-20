"""
FlockWatch AI - Data Preparation Module

Handles dataset splitting, label validation, and quality checks.
Implements auto-correction for label consistency (key feature for JD).
"""

import os
import shutil
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import yaml


class DatasetPreparer:
    """
    Prepares and validates datasets for YOLO training.
    Includes auto-correction and quality checks.
    """
    
    def __init__(self, dataset_dir: str):
        self.dataset_dir = Path(dataset_dir)
        self.class_names = ["chicken"]
    
    def split_dataset(
        self,
        source_images: str,
        source_labels: str,
        output_dir: str,
        train_ratio: float = 0.8,
        val_ratio: float = 0.15,
        test_ratio: float = 0.05,
        seed: int = 42
    ) -> Dict[str, int]:
        """
        Split dataset into train/val/test sets.
        
        Args:
            source_images: Directory containing images
            source_labels: Directory containing YOLO labels
            output_dir: Output directory for split dataset
            train_ratio: Training set ratio
            val_ratio: Validation set ratio
            test_ratio: Test set ratio
            seed: Random seed for reproducibility
            
        Returns:
            Dictionary with counts for each split
        """
        random.seed(seed)
        
        source_images = Path(source_images)
        source_labels = Path(source_labels)
        output_dir = Path(output_dir)
        
        # Get all image files
        image_files = list(source_images.glob("*.jpg")) + list(source_images.glob("*.png"))
        random.shuffle(image_files)
        
        # Calculate split indices
        n = len(image_files)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        splits = {
            "train": image_files[:train_end],
            "val": image_files[train_end:val_end],
            "test": image_files[val_end:]
        }
        
        stats = {}
        
        for split_name, files in splits.items():
            img_dir = output_dir / split_name / "images"
            lbl_dir = output_dir / split_name / "labels"
            img_dir.mkdir(parents=True, exist_ok=True)
            lbl_dir.mkdir(parents=True, exist_ok=True)
            
            for img_path in files:
                # Copy image
                shutil.copy(img_path, img_dir / img_path.name)
                
                # Copy label if exists
                label_name = img_path.with_suffix(".txt").name
                label_path = source_labels / label_name
                if label_path.exists():
                    shutil.copy(label_path, lbl_dir / label_name)
            
            stats[split_name] = len(files)
        
        # Create data.yaml
        self._create_data_yaml(output_dir)
        
        print(f"[SUCCESS] Dataset split complete:")
        for split, count in stats.items():
            print(f"  {split}: {count} images")
        
        return stats
    
    def _create_data_yaml(self, output_dir: Path):
        """Create YOLO data.yaml configuration."""
        data_config = {
            "path": str(output_dir.absolute()),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "names": {i: name for i, name in enumerate(self.class_names)},
            "nc": len(self.class_names)
        }
        
        with open(output_dir / "data.yaml", 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
    
    def validate_and_correct_labels(
        self,
        labels_dir: str,
        auto_correct: bool = True
    ) -> Dict:
        """
        Validate YOLO labels and optionally auto-correct issues.
        
        KEY FEATURE: Demonstrates "organize datasets... and improve data quality"
        from the job description.
        
        Args:
            labels_dir: Directory containing label files
            auto_correct: Whether to automatically fix issues
            
        Returns:
            Validation report
        """
        labels_dir = Path(labels_dir)
        
        report = {
            "total_files": 0,
            "valid_files": 0,
            "corrected_files": 0,
            "issues": defaultdict(list),
            "corrections": []
        }
        
        label_files = list(labels_dir.glob("*.txt"))
        report["total_files"] = len(label_files)
        
        for label_path in label_files:
            issues = []
            corrected_lines = []
            needs_correction = False
            
            with open(label_path, 'r') as f:
                lines = f.readlines()
            
            for line_num, line in enumerate(lines):
                line = line.strip()
                if not line:
                    continue
                
                parts = line.split()
                
                # Check format
                if len(parts) < 5:
                    issues.append(f"Line {line_num}: Invalid format (expected 5 values)")
                    continue
                
                try:
                    class_id = int(parts[0])
                    x_center = float(parts[1])
                    y_center = float(parts[2])
                    width = float(parts[3])
                    height = float(parts[4])
                except ValueError as e:
                    issues.append(f"Line {line_num}: Parse error - {e}")
                    continue
                
                # Validate class ID
                if class_id < 0 or class_id >= len(self.class_names):
                    issues.append(f"Line {line_num}: Invalid class ID {class_id}")
                    if auto_correct:
                        class_id = 0  # Default to first class
                        needs_correction = True
                
                # Validate and correct bounding box coordinates
                corrections = []
                
                if x_center < 0 or x_center > 1:
                    corrections.append(f"x_center {x_center} -> {max(0, min(1, x_center))}")
                    x_center = max(0, min(1, x_center))
                    needs_correction = True
                
                if y_center < 0 or y_center > 1:
                    corrections.append(f"y_center {y_center} -> {max(0, min(1, y_center))}")
                    y_center = max(0, min(1, y_center))
                    needs_correction = True
                
                if width <= 0 or width > 1:
                    corrections.append(f"width {width} -> {max(0.01, min(1, width))}")
                    width = max(0.01, min(1, width))
                    needs_correction = True
                
                if height <= 0 or height > 1:
                    corrections.append(f"height {height} -> {max(0.01, min(1, height))}")
                    height = max(0.01, min(1, height))
                    needs_correction = True
                
                # Check for boxes extending outside image
                x_min = x_center - width / 2
                x_max = x_center + width / 2
                y_min = y_center - height / 2
                y_max = y_center + height / 2
                
                if x_min < 0 or x_max > 1 or y_min < 0 or y_max > 1:
                    # Clip to image bounds
                    x_min = max(0, x_min)
                    x_max = min(1, x_max)
                    y_min = max(0, y_min)
                    y_max = min(1, y_max)
                    
                    width = x_max - x_min
                    height = y_max - y_min
                    x_center = x_min + width / 2
                    y_center = y_min + height / 2
                    
                    corrections.append("Clipped bbox to image bounds")
                    needs_correction = True
                
                if corrections:
                    issues.append(f"Line {line_num}: {', '.join(corrections)}")
                
                corrected_lines.append(
                    f"{class_id} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}"
                )
            
            # Record issues
            if issues:
                report["issues"][str(label_path.name)] = issues
            else:
                report["valid_files"] += 1
            
            # Apply corrections
            if auto_correct and needs_correction:
                with open(label_path, 'w') as f:
                    f.write('\n'.join(corrected_lines) + '\n')
                report["corrected_files"] += 1
                report["corrections"].append(str(label_path.name))
        
        return report
    
    def compute_dataset_statistics(self, dataset_dir: str) -> Dict:
        """
        Compute statistics about the dataset.
        
        Args:
            dataset_dir: Path to dataset
            
        Returns:
            Dictionary with statistics
        """
        dataset_dir = Path(dataset_dir)
        
        stats = {
            "total_images": 0,
            "total_annotations": 0,
            "class_distribution": defaultdict(int),
            "bbox_sizes": [],
            "images_per_split": {}
        }
        
        for split in ["train", "val", "test"]:
            images_dir = dataset_dir / split / "images"
            labels_dir = dataset_dir / split / "labels"
            
            if not images_dir.exists():
                continue
            
            image_count = len(list(images_dir.glob("*.jpg"))) + len(list(images_dir.glob("*.png")))
            stats["images_per_split"][split] = image_count
            stats["total_images"] += image_count
            
            # Analyze labels
            for label_path in labels_dir.glob("*.txt"):
                with open(label_path, 'r') as f:
                    for line in f:
                        parts = line.strip().split()
                        if len(parts) >= 5:
                            class_id = int(parts[0])
                            width = float(parts[3])
                            height = float(parts[4])
                            
                            stats["total_annotations"] += 1
                            stats["class_distribution"][class_id] += 1
                            stats["bbox_sizes"].append((width, height))
        
        # Compute bbox statistics
        if stats["bbox_sizes"]:
            widths = [s[0] for s in stats["bbox_sizes"]]
            heights = [s[1] for s in stats["bbox_sizes"]]
            stats["avg_bbox_width"] = sum(widths) / len(widths)
            stats["avg_bbox_height"] = sum(heights) / len(heights)
            stats["min_bbox_area"] = min(w * h for w, h in stats["bbox_sizes"])
            stats["max_bbox_area"] = max(w * h for w, h in stats["bbox_sizes"])
        
        # Clean up for JSON serialization
        stats["class_distribution"] = dict(stats["class_distribution"])
        del stats["bbox_sizes"]
        
        return stats


def main():
    """CLI entry point for data preparation."""
    import argparse
    import json
    
    parser = argparse.ArgumentParser(description="FlockWatch AI Data Preparation")
    subparsers = parser.add_subparsers(dest="command")
    
    # Split command
    split_parser = subparsers.add_parser("split", help="Split dataset")
    split_parser.add_argument("--images", required=True, help="Source images directory")
    split_parser.add_argument("--labels", required=True, help="Source labels directory")
    split_parser.add_argument("--output", required=True, help="Output directory")
    split_parser.add_argument("--train-ratio", type=float, default=0.8)
    split_parser.add_argument("--val-ratio", type=float, default=0.15)
    
    # Validate command
    validate_parser = subparsers.add_parser("validate", help="Validate and correct labels")
    validate_parser.add_argument("--labels", required=True, help="Labels directory")
    validate_parser.add_argument("--no-correct", action="store_true", help="Don't auto-correct")
    
    # Stats command
    stats_parser = subparsers.add_parser("stats", help="Compute dataset statistics")
    stats_parser.add_argument("--dataset", required=True, help="Dataset directory")
    
    args = parser.parse_args()
    
    preparer = DatasetPreparer(".")
    
    if args.command == "split":
        preparer.split_dataset(
            args.images, args.labels, args.output,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            test_ratio=1 - args.train_ratio - args.val_ratio
        )
    
    elif args.command == "validate":
        report = preparer.validate_and_correct_labels(
            args.labels,
            auto_correct=not args.no_correct
        )
        print(f"\n[VALIDATION REPORT]")
        print(f"  Total files: {report['total_files']}")
        print(f"  Valid files: {report['valid_files']}")
        print(f"  Corrected files: {report['corrected_files']}")
        if report['issues']:
            print(f"  Files with issues: {len(report['issues'])}")
    
    elif args.command == "stats":
        stats = preparer.compute_dataset_statistics(args.dataset)
        print("\n[DATASET STATISTICS]")
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
