"""
FlockWatch AI - Data Ingestion Module

Downloads and organizes poultry video/image datasets for training.
Supports multiple data sources including Roboflow, local files, and sample videos.
"""

import os
import json
import shutil
import requests
from pathlib import Path
from typing import Optional, Dict, List
from tqdm import tqdm


class DataIngestor:
    """
    Handles data acquisition from various sources.
    Supports: Local files, URLs, and Roboflow datasets.
    """
    
    def __init__(self, data_dir: str = "data"):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"
        self.processed_dir = self.data_dir / "processed"
        
        # Create directories
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
    
    def download_file(self, url: str, filename: str, chunk_size: int = 8192) -> Path:
        """
        Download a file from URL with progress bar.
        
        Args:
            url: Source URL
            filename: Target filename
            chunk_size: Download chunk size
            
        Returns:
            Path to downloaded file
        """
        filepath = self.raw_dir / filename
        
        if filepath.exists():
            print(f"[INFO] File already exists: {filepath}")
            return filepath
        
        print(f"[INFO] Downloading {filename}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        
        with open(filepath, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=chunk_size):
                    f.write(chunk)
                    pbar.update(len(chunk))
        
        print(f"[SUCCESS] Downloaded: {filepath}")
        return filepath
    
    def download_sample_poultry_video(self) -> Path:
        """
        Download a sample poultry/farm video for demonstration.
        Uses royalty-free sample video.
        """
        # Sample chicken farm video (royalty-free)
        sample_urls = [
            # Pexels free video - chickens in farm
            "https://videos.pexels.com/video-files/5029925/5029925-hd_1920_1080_25fps.mp4",
        ]
        
        for i, url in enumerate(sample_urls):
            try:
                return self.download_file(url, f"sample_poultry_{i}.mp4")
            except Exception as e:
                print(f"[WARN] Failed to download from {url}: {e}")
                continue
        
        raise RuntimeError("Failed to download sample video from all sources")
    
    def load_from_roboflow(
        self, 
        workspace: str, 
        project: str, 
        version: int,
        api_key: Optional[str] = None,
        format: str = "yolov8"
    ) -> Path:
        """
        Download dataset from Roboflow.
        
        Args:
            workspace: Roboflow workspace name
            project: Project name
            version: Dataset version
            api_key: Roboflow API key (or set ROBOFLOW_API_KEY env var)
            format: Export format (yolov8, coco, etc.)
            
        Returns:
            Path to downloaded dataset
        """
        api_key = api_key or os.environ.get("ROBOFLOW_API_KEY")
        
        if not api_key:
            print("[WARN] No Roboflow API key provided. Using sample data instead.")
            return self._create_sample_dataset()
        
        try:
            from roboflow import Roboflow
            rf = Roboflow(api_key=api_key)
            project = rf.workspace(workspace).project(project)
            dataset = project.version(version).download(format, location=str(self.raw_dir / "roboflow"))
            return Path(dataset.location)
        except ImportError:
            print("[WARN] roboflow package not installed. Run: pip install roboflow")
            return self._create_sample_dataset()
    
    def _create_sample_dataset(self) -> Path:
        """
        Create a minimal sample dataset structure for demonstration.
        This creates the YOLO format directory structure with placeholder metadata.
        """
        dataset_dir = self.raw_dir / "sample_dataset"
        
        for split in ["train", "val", "test"]:
            (dataset_dir / split / "images").mkdir(parents=True, exist_ok=True)
            (dataset_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        
        # Create data.yaml for YOLO
        data_yaml = {
            "path": str(dataset_dir),
            "train": "train/images",
            "val": "val/images",
            "test": "test/images",
            "names": {
                0: "chicken"
            },
            "nc": 1
        }
        
        import yaml
        with open(dataset_dir / "data.yaml", 'w') as f:
            yaml.dump(data_yaml, f, default_flow_style=False)
        
        print(f"[INFO] Created sample dataset structure at: {dataset_dir}")
        return dataset_dir
    
    def validate_dataset(self, dataset_path: Path) -> Dict:
        """
        Validate dataset integrity and return statistics.
        
        Args:
            dataset_path: Path to dataset
            
        Returns:
            Dictionary with validation results
        """
        stats = {
            "valid": True,
            "errors": [],
            "warnings": [],
            "train_images": 0,
            "val_images": 0,
            "test_images": 0,
            "total_labels": 0
        }
        
        for split in ["train", "val", "test"]:
            images_dir = dataset_path / split / "images"
            labels_dir = dataset_path / split / "labels"
            
            if images_dir.exists():
                image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
                stats[f"{split}_images"] = len(image_files)
                
                # Check for matching labels
                for img_path in image_files:
                    label_path = labels_dir / img_path.with_suffix(".txt").name
                    if not label_path.exists():
                        stats["warnings"].append(f"Missing label for: {img_path.name}")
                    else:
                        stats["total_labels"] += 1
        
        if stats["train_images"] == 0:
            stats["errors"].append("No training images found")
            stats["valid"] = False
        
        return stats


def main():
    """CLI entry point for data ingestion."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FlockWatch AI Data Ingestion")
    parser.add_argument("--source", choices=["sample", "roboflow", "url"], default="sample")
    parser.add_argument("--url", help="URL to download from")
    parser.add_argument("--roboflow-key", help="Roboflow API key")
    parser.add_argument("--workspace", help="Roboflow workspace")
    parser.add_argument("--project", help="Roboflow project")
    parser.add_argument("--version", type=int, default=1, help="Roboflow version")
    
    args = parser.parse_args()
    
    ingestor = DataIngestor()
    
    if args.source == "sample":
        print("[INFO] Creating sample dataset for demonstration...")
        dataset_path = ingestor._create_sample_dataset()
        video_path = ingestor.download_sample_poultry_video()
        print(f"[SUCCESS] Sample dataset: {dataset_path}")
        print(f"[SUCCESS] Sample video: {video_path}")
        
    elif args.source == "roboflow":
        dataset_path = ingestor.load_from_roboflow(
            workspace=args.workspace,
            project=args.project,
            version=args.version,
            api_key=args.roboflow_key
        )
        print(f"[SUCCESS] Downloaded: {dataset_path}")
        
    elif args.source == "url" and args.url:
        filepath = ingestor.download_file(args.url, "custom_data.mp4")
        print(f"[SUCCESS] Downloaded: {filepath}")
    
    # Validate
    if args.source in ["sample", "roboflow"]:
        stats = ingestor.validate_dataset(dataset_path)
        print(f"\n[VALIDATION] Dataset Statistics:")
        print(f"  Train images: {stats['train_images']}")
        print(f"  Val images: {stats['val_images']}")
        print(f"  Test images: {stats['test_images']}")
        if stats['warnings']:
            print(f"  Warnings: {len(stats['warnings'])}")


if __name__ == "__main__":
    main()
