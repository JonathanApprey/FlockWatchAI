"""
FlockWatch AI - Data Pipeline Tests

Tests for data ingestion, preprocessing, and augmentation.
"""

import pytest
import numpy as np
from pathlib import Path
import tempfile
import shutil
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestDataIngestor:
    """Test data ingestion functionality."""
    
    def test_sample_dataset_creation(self):
        """Test that sample dataset structure is created correctly."""
        from training.data_ingest import DataIngestor
        
        with tempfile.TemporaryDirectory() as tmpdir:
            ingestor = DataIngestor(data_dir=tmpdir)
            dataset_path = ingestor._create_sample_dataset()
            
            # Check structure
            assert (dataset_path / "train" / "images").exists()
            assert (dataset_path / "train" / "labels").exists()
            assert (dataset_path / "val" / "images").exists()
            assert (dataset_path / "val" / "labels").exists()
            assert (dataset_path / "data.yaml").exists()
    
    def test_dataset_validation(self):
        """Test dataset validation functionality."""
        from training.data_ingest import DataIngestor
        
        with tempfile.TemporaryDirectory() as tmpdir:
            ingestor = DataIngestor(data_dir=tmpdir)
            dataset_path = ingestor._create_sample_dataset()
            
            stats = ingestor.validate_dataset(dataset_path)
            
            assert "valid" in stats
            assert "train_images" in stats
            assert "val_images" in stats


class TestPreprocessing:
    """Test video preprocessing functionality."""
    
    def test_frame_config_defaults(self):
        """Test that frame config has sensible defaults."""
        from training.preprocessing import FrameConfig
        
        config = FrameConfig()
        
        assert config.target_size == (640, 640)
        assert config.frame_interval >= 1
        assert config.quality <= 100
    
    def test_video_processor_initialization(self):
        """Test video processor creates without error."""
        from training.preprocessing import VideoProcessor
        
        processor = VideoProcessor()
        assert processor.config is not None


class TestAugmentation:
    """Test data augmentation pipeline."""
    
    def test_augmentor_applies_transforms(self):
        """Test that augmentation modifies images."""
        from training.augmentation import PoultryAugmentor
        
        augmentor = PoultryAugmentor()
        
        # Create dummy image and bbox
        image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        bboxes = [[0.5, 0.5, 0.2, 0.2]]  # Center, YOLO format
        labels = [0]
        
        result = augmentor.augment(image, bboxes, labels)
        
        assert "image" in result
        assert result["image"].shape == image.shape
    
    def test_augmentation_preserves_labels(self):
        """Test that augmentation keeps valid labels."""
        from training.augmentation import PoultryAugmentor
        
        augmentor = PoultryAugmentor()
        
        image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        bboxes = [[0.5, 0.5, 0.3, 0.3]]  # Centered bbox
        labels = [0]
        
        # Run multiple times (augmentation is stochastic)
        for _ in range(5):
            result = augmentor.augment(image, bboxes, labels)
            
            # Labels should still be valid if bbox is visible
            for bbox in result["bboxes"]:
                assert all(0 <= v <= 1 for v in bbox), f"Invalid bbox: {bbox}"


class TestDataPreparation:
    """Test data preparation and validation."""
    
    def test_label_validation(self):
        """Test that label validation catches errors."""
        from training.prepare_data import DatasetPreparer
        
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_dir = Path(tmpdir)
            
            # Create valid label file
            valid_label = labels_dir / "valid.txt"
            valid_label.write_text("0 0.5 0.5 0.2 0.2\n")
            
            # Create invalid label file (out of bounds)
            invalid_label = labels_dir / "invalid.txt"
            invalid_label.write_text("0 1.5 0.5 0.2 0.2\n")  # x > 1
            
            preparer = DatasetPreparer(tmpdir)
            report = preparer.validate_and_correct_labels(tmpdir, auto_correct=True)
            
            assert report["total_files"] == 2
            assert report["corrected_files"] >= 1
    
    def test_label_correction(self):
        """Test that auto-correction fixes invalid values."""
        from training.prepare_data import DatasetPreparer
        
        with tempfile.TemporaryDirectory() as tmpdir:
            labels_dir = Path(tmpdir)
            
            # Create label with out-of-bounds values
            label_file = labels_dir / "test.txt"
            label_file.write_text("0 1.2 -0.1 0.3 0.3\n")
            
            preparer = DatasetPreparer(tmpdir)
            preparer.validate_and_correct_labels(tmpdir, auto_correct=True)
            
            # Read corrected file
            corrected = label_file.read_text()
            parts = corrected.strip().split()
            
            x_center = float(parts[1])
            y_center = float(parts[2])
            
            # Should be clipped to valid range
            assert 0 <= x_center <= 1
            assert 0 <= y_center <= 1


class TestDataStatistics:
    """Test dataset statistics computation."""
    
    def test_stats_computation(self):
        """Test that statistics are computed correctly."""
        from training.prepare_data import DatasetPreparer
        from training.data_ingest import DataIngestor
        
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create sample dataset
            ingestor = DataIngestor(data_dir=tmpdir)
            dataset_path = ingestor._create_sample_dataset()
            
            # Add some labels
            train_labels = dataset_path / "train" / "labels"
            (train_labels / "test1.txt").write_text("0 0.5 0.5 0.2 0.2\n0 0.3 0.3 0.15 0.15\n")
            (train_labels / "test2.txt").write_text("0 0.7 0.7 0.25 0.25\n")
            
            # Add corresponding images
            train_images = dataset_path / "train" / "images"
            for name in ["test1.jpg", "test2.jpg"]:
                # Create dummy image file
                (train_images / name).write_bytes(b"dummy")
            
            preparer = DatasetPreparer(str(dataset_path))
            stats = preparer.compute_dataset_statistics(str(dataset_path))
            
            assert stats["total_annotations"] == 3
            assert stats["class_distribution"][0] == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
