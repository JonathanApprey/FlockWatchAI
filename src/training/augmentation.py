"""
FlockWatch AI - Data Augmentation Pipeline

Robust augmentation for poultry imagery using Albumentations.
Handles varying lighting conditions typical in barn environments.
"""

import cv2
import numpy as np
import albumentations as A
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
from dataclasses import dataclass
import json


@dataclass
class AugmentationConfig:
    """Configuration for augmentation pipeline."""
    # Geometric
    enable_flip: bool = True
    enable_rotation: bool = True
    rotation_limit: int = 15
    
    # Color / Lighting (critical for barn environments)
    enable_brightness: bool = True
    brightness_limit: float = 0.3
    enable_contrast: bool = True
    contrast_limit: float = 0.3
    enable_hue_saturation: bool = True
    
    # Noise / Blur (simulates camera quality)
    enable_blur: bool = True
    enable_noise: bool = True
    
    # Advanced
    enable_random_shadow: bool = True  # Simulates barn shadows
    enable_random_fog: bool = True      # Dust/haze in barns


class PoultryAugmentor:
    """
    Custom augmentation pipeline optimized for poultry monitoring.
    Addresses common challenges in farm camera footage:
    - Variable lighting (day/night, shadows)
    - Dust and fog
    - Camera angle variations
    """
    
    def __init__(self, config: Optional[AugmentationConfig] = None):
        self.config = config or AugmentationConfig()
        self.transform = self._build_pipeline()
    
    def _build_pipeline(self) -> A.Compose:
        """Build the augmentation pipeline based on config."""
        transforms = []
        
        # Geometric transforms
        if self.config.enable_flip:
            transforms.append(A.HorizontalFlip(p=0.5))
        
        if self.config.enable_rotation:
            transforms.append(A.Rotate(
                limit=self.config.rotation_limit,
                border_mode=cv2.BORDER_CONSTANT,
                value=(114, 114, 114),  # YOLO gray
                p=0.5
            ))
        
        # Affine for slight perspective changes
        transforms.append(A.Affine(
            scale=(0.9, 1.1),
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
            shear=(-5, 5),
            mode=cv2.BORDER_CONSTANT,
            cval=(114, 114, 114),
            p=0.3
        ))
        
        # Color/Lighting transforms (critical for barns)
        if self.config.enable_brightness:
            transforms.append(A.RandomBrightnessContrast(
                brightness_limit=self.config.brightness_limit,
                contrast_limit=self.config.contrast_limit if self.config.enable_contrast else 0,
                p=0.7
            ))
        
        if self.config.enable_hue_saturation:
            transforms.append(A.HueSaturationValue(
                hue_shift_limit=10,
                sat_shift_limit=20,
                val_shift_limit=15,
                p=0.5
            ))
        
        # Simulate barn lighting conditions
        transforms.append(A.OneOf([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=1),
            A.ToGray(p=1),  # Simulate IR camera
            A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=1),  # Low light enhancement
        ], p=0.3))
        
        # Random shadows (common in barns)
        if self.config.enable_random_shadow:
            transforms.append(A.RandomShadow(
                shadow_roi=(0, 0.5, 1, 1),
                num_shadows_lower=1,
                num_shadows_upper=3,
                shadow_dimension=5,
                p=0.3
            ))
        
        # Dust/fog simulation
        if self.config.enable_random_fog:
            transforms.append(A.RandomFog(
                fog_coef_lower=0.1,
                fog_coef_upper=0.3,
                alpha_coef=0.1,
                p=0.2
            ))
        
        # Noise/blur (camera quality simulation)
        if self.config.enable_blur:
            transforms.append(A.OneOf([
                A.MotionBlur(blur_limit=5, p=1),
                A.GaussianBlur(blur_limit=(3, 5), p=1),
            ], p=0.2))
        
        if self.config.enable_noise:
            transforms.append(A.OneOf([
                A.GaussNoise(var_limit=(10, 50), p=1),
                A.ISONoise(color_shift=(0.01, 0.05), intensity=(0.1, 0.5), p=1),
            ], p=0.2))
        
        return A.Compose(
            transforms,
            bbox_params=A.BboxParams(
                format='yolo',
                label_fields=['class_labels'],
                min_visibility=0.3
            )
        )
    
    def augment(
        self, 
        image: np.ndarray, 
        bboxes: List[List[float]] = None,
        class_labels: List[int] = None
    ) -> Dict[str, Any]:
        """
        Apply augmentation to image and bounding boxes.
        
        Args:
            image: BGR image array
            bboxes: List of YOLO format bboxes [x_center, y_center, width, height]
            class_labels: List of class ids
            
        Returns:
            Dictionary with augmented image, bboxes, and labels
        """
        bboxes = bboxes or []
        class_labels = class_labels or []
        
        result = self.transform(
            image=image,
            bboxes=bboxes,
            class_labels=class_labels
        )
        
        return {
            "image": result["image"],
            "bboxes": result["bboxes"],
            "class_labels": result["class_labels"]
        }
    
    def augment_batch(
        self, 
        images: List[np.ndarray],
        all_bboxes: List[List[List[float]]] = None,
        all_labels: List[List[int]] = None,
        multiplier: int = 3
    ) -> Tuple[List[np.ndarray], List[List[List[float]]], List[List[int]]]:
        """
        Augment a batch of images multiple times.
        
        Args:
            images: List of images
            all_bboxes: Bboxes for each image
            all_labels: Labels for each image
            multiplier: Number of augmentations per image
            
        Returns:
            Augmented images, bboxes, and labels
        """
        all_bboxes = all_bboxes or [[] for _ in images]
        all_labels = all_labels or [[] for _ in images]
        
        aug_images = []
        aug_bboxes = []
        aug_labels = []
        
        for img, bboxes, labels in zip(images, all_bboxes, all_labels):
            for _ in range(multiplier):
                result = self.augment(img, bboxes, labels)
                aug_images.append(result["image"])
                aug_bboxes.append(result["bboxes"])
                aug_labels.append(result["class_labels"])
        
        return aug_images, aug_bboxes, aug_labels


class DatasetAugmentor:
    """
    Augments an entire YOLO-format dataset.
    """
    
    def __init__(
        self, 
        input_dir: str, 
        output_dir: str,
        augmentor: Optional[PoultryAugmentor] = None
    ):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.augmentor = augmentor or PoultryAugmentor()
    
    def augment_dataset(
        self, 
        splits: List[str] = ["train"],
        multiplier: int = 3
    ) -> Dict[str, int]:
        """
        Augment specified dataset splits.
        
        Args:
            splits: Which splits to augment (usually just train)
            multiplier: Number of augmented versions per image
            
        Returns:
            Statistics about augmentation
        """
        stats = {}
        
        for split in splits:
            images_dir = self.input_dir / split / "images"
            labels_dir = self.input_dir / split / "labels"
            
            out_images_dir = self.output_dir / split / "images"
            out_labels_dir = self.output_dir / split / "labels"
            out_images_dir.mkdir(parents=True, exist_ok=True)
            out_labels_dir.mkdir(parents=True, exist_ok=True)
            
            image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
            count = 0
            
            for img_path in image_files:
                image = cv2.imread(str(img_path))
                if image is None:
                    continue
                
                # Load labels
                label_path = labels_dir / img_path.with_suffix(".txt").name
                bboxes, class_labels = self._load_yolo_labels(label_path)
                
                # Generate augmentations
                for i in range(multiplier):
                    result = self.augmentor.augment(image, bboxes, class_labels)
                    
                    # Save augmented image
                    aug_name = f"{img_path.stem}_aug{i}{img_path.suffix}"
                    cv2.imwrite(str(out_images_dir / aug_name), result["image"])
                    
                    # Save augmented labels
                    label_name = f"{img_path.stem}_aug{i}.txt"
                    self._save_yolo_labels(
                        out_labels_dir / label_name,
                        result["bboxes"],
                        result["class_labels"]
                    )
                    count += 1
            
            stats[split] = count
        
        return stats
    
    def _load_yolo_labels(self, label_path: Path) -> Tuple[List[List[float]], List[int]]:
        """Load YOLO format labels from file."""
        bboxes = []
        class_labels = []
        
        if not label_path.exists():
            return bboxes, class_labels
        
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    bbox = [float(x) for x in parts[1:5]]
                    class_labels.append(class_id)
                    bboxes.append(bbox)
        
        return bboxes, class_labels
    
    def _save_yolo_labels(
        self, 
        label_path: Path, 
        bboxes: List[List[float]], 
        class_labels: List[int]
    ):
        """Save YOLO format labels to file."""
        with open(label_path, 'w') as f:
            for cls_id, bbox in zip(class_labels, bboxes):
                # Ensure values are within bounds
                bbox = [max(0, min(1, x)) for x in bbox]
                line = f"{cls_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f}\n"
                f.write(line)


def main():
    """CLI entry point for augmentation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="FlockWatch AI Data Augmentation")
    parser.add_argument("--input", required=True, help="Input dataset directory")
    parser.add_argument("--output", required=True, help="Output directory")
    parser.add_argument("--multiplier", type=int, default=3, help="Augmentation multiplier")
    parser.add_argument("--splits", nargs="+", default=["train"], help="Splits to augment")
    
    args = parser.parse_args()
    
    augmentor = DatasetAugmentor(args.input, args.output)
    stats = augmentor.augment_dataset(args.splits, args.multiplier)
    
    print("\n[COMPLETE] Augmentation Statistics:")
    for split, count in stats.items():
        print(f"  {split}: {count} augmented images")


if __name__ == "__main__":
    main()
