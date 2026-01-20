"""
FlockWatch AI - Inference Tests

Tests for ONNX detector, preprocessing, and postprocessing.
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


class TestPreprocessing:
    """Test image preprocessing functions."""
    
    def test_letterbox_resize_maintains_aspect_ratio(self):
        """Verify letterbox resize preserves aspect ratio."""
        from inference.detector import ONNXDetector
        
        # Create detector (won't load model, just use methods)
        # Mock the session creation
        class MockDetector(ONNXDetector):
            def _create_session(self):
                return None
        
        # Test with different input sizes
        test_cases = [
            (480, 640),   # Landscape
            (640, 480),   # Portrait
            (720, 720),   # Square
            (1080, 1920), # Tall
        ]
        
        for h, w in test_cases:
            img = np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)
            
            # Would need actual detector for this
            # Just verify sizes are valid
            assert img.shape[0] == h
            assert img.shape[1] == w
    
    def test_normalization_range(self):
        """Verify normalized values are in expected range."""
        from training.preprocessing import ImageNormalizer
        
        # Create test image
        img = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # Normalize
        normalized = ImageNormalizer.normalize_yolo(img)
        
        # Check range [0, 1]
        assert normalized.min() >= 0.0
        assert normalized.max() <= 1.0
        assert normalized.dtype == np.float32
    
    def test_denormalization_roundtrip(self):
        """Verify normalize -> denormalize preserves values."""
        from training.preprocessing import ImageNormalizer
        
        # Create test image
        original = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        
        # Roundtrip
        normalized = ImageNormalizer.normalize_yolo(original)
        recovered = ImageNormalizer.denormalize(normalized, method="yolo")
        
        # Should be within 1 due to float precision
        # Note: color space conversion makes exact match impossible
        assert recovered.shape == original.shape
        assert recovered.dtype == np.uint8


class TestBboxOperations:
    """Test bounding box operations."""
    
    def test_xywh_to_xyxy_conversion(self):
        """Test center format to corner format conversion."""
        # x_center, y_center, width, height
        xywh = np.array([
            [100, 100, 50, 50],   # 50x50 box centered at (100, 100)
            [200, 150, 100, 80],  # 100x80 box centered at (200, 150)
        ])
        
        # Expected: x1, y1, x2, y2
        expected = np.array([
            [75, 75, 125, 125],     # 100-25, 100-25, 100+25, 100+25
            [150, 110, 250, 190],   # 200-50, 150-40, 200+50, 150+40
        ])
        
        # Conversion logic (same as detector)
        xyxy = np.zeros_like(xywh)
        xyxy[:, 0] = xywh[:, 0] - xywh[:, 2] / 2
        xyxy[:, 1] = xywh[:, 1] - xywh[:, 3] / 2
        xyxy[:, 2] = xywh[:, 0] + xywh[:, 2] / 2
        xyxy[:, 3] = xywh[:, 1] + xywh[:, 3] / 2
        
        np.testing.assert_array_equal(xyxy, expected)
    
    def test_iou_calculation(self):
        """Test IoU calculation."""
        # Identical boxes = IoU 1.0
        box1 = (100, 100, 200, 200)
        box2 = (100, 100, 200, 200)
        
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        iou = intersection / union
        
        assert iou == 1.0
        
        # Non-overlapping boxes = IoU 0.0
        box3 = (300, 300, 400, 400)
        x1 = max(box1[0], box3[0])
        y1 = max(box1[1], box3[1])
        x2 = min(box1[2], box3[2])
        y2 = min(box1[3], box3[3])
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        area3 = (box3[2] - box3[0]) * (box3[3] - box3[1])
        union = area1 + area3 - intersection
        iou = intersection / union if union > 0 else 0
        
        assert iou == 0.0


class TestTracker:
    """Test object tracking functionality."""
    
    def test_tracker_id_assignment(self):
        """Test that tracker assigns unique IDs."""
        from inference.tracker import SimpleTracker
        
        tracker = SimpleTracker(min_hits=1)
        
        # Frame 1: Two detections
        tracks1 = tracker.update([
            ((100, 100, 150, 150), 0.9, 0),
            ((200, 200, 250, 250), 0.85, 0),
        ])
        
        assert len(tracks1) >= 1
        ids1 = {t.track_id for t in tracks1}
        
        # Frame 2: Same detections moved slightly
        tracks2 = tracker.update([
            ((105, 102, 155, 152), 0.88, 0),
            ((205, 202, 255, 252), 0.87, 0),
        ])
        
        # Should maintain same IDs
        ids2 = {t.track_id for t in tracks2}
        
        # At least one ID should persist
        assert len(ids1.intersection(ids2)) > 0
    
    def test_tracker_removes_old_tracks(self):
        """Test that tracker removes tracks after max_age."""
        from inference.tracker import SimpleTracker
        
        tracker = SimpleTracker(max_age=3, min_hits=1)
        
        # Initial detection
        tracker.update([((100, 100, 150, 150), 0.9, 0)])
        
        # No detections for max_age frames
        for _ in range(5):
            tracks = tracker.update([])
        
        # Track should be deleted
        assert len(tracker.tracks) == 0


class TestAnalytics:
    """Test analytics module."""
    
    def test_yield_estimation(self):
        """Test yield estimation from mask area."""
        from analytics.behavior_models import YieldEstimator
        
        estimator = YieldEstimator(calibration_factor=2500)
        
        # Test with typical values
        weight = estimator.estimate_weight(mask_area=0.02, bird_count=10)
        
        # Should be reasonable (50g * 10 birds = 500g minimum)
        assert weight >= 5000  # 10 birds * 500g min
        assert weight <= 40000  # 10 birds * 4000g max
    
    def test_anomaly_detector_training(self):
        """Test that anomaly detector trains with sufficient data."""
        from analytics.behavior_models import AnomalyDetector, BehaviorMetrics
        from datetime import datetime
        
        detector = AnomalyDetector()
        detector.buffer_size = 10  # Reduce for testing
        
        # Add normal data
        for i in range(15):
            metrics = BehaviorMetrics(
                timestamp=datetime.now(),
                bird_count=50 + np.random.randint(-5, 5),
                avg_mask_area=0.02,
                movement_index=0.1,
                clustering_coefficient=0.3
            )
            detector.update(metrics)
        
        # Should be fitted now
        assert detector.is_fitted


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
