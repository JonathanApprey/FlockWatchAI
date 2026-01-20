"""
FlockWatch AI - Behavior Analytics Module

Implements yield estimation and anomaly detection models.
Uses Isolation Forest for behavioral anomaly detection.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from datetime import datetime
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import pickle
import json


@dataclass
class BehaviorMetrics:
    """Metrics for a single observation window."""
    timestamp: datetime
    bird_count: int
    avg_mask_area: float
    movement_index: float
    clustering_coefficient: float
    estimated_yield: float = 0.0
    is_anomaly: bool = False
    anomaly_score: float = 0.0


class YieldEstimator:
    """
    Estimates flock yield/weight from segmentation mask areas.
    
    The model assumes a linear relationship between mask area
    (as fraction of frame) and bird weight. In production,
    this would be calibrated with actual weight measurements.
    """
    
    def __init__(
        self,
        calibration_factor: float = 2500.0,  # grams per unit area
        min_weight: float = 500.0,            # minimum bird weight (g)
        max_weight: float = 4000.0,           # maximum bird weight (g)
        typical_bird_area: float = 0.02       # typical area fraction
    ):
        """
        Initialize yield estimator.
        
        Args:
            calibration_factor: Weight (g) = area * factor
            min_weight: Minimum realistic bird weight
            max_weight: Maximum realistic bird weight
            typical_bird_area: Typical bird area as frame fraction
        """
        self.calibration_factor = calibration_factor
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.typical_bird_area = typical_bird_area
        
        # Historical data for trend analysis
        self.weight_history: List[Tuple[datetime, float, float]] = []  # (time, weight, count)
    
    def estimate_weight(
        self,
        mask_area: float,
        bird_count: int = 1
    ) -> float:
        """
        Estimate weight from mask area.
        
        Args:
            mask_area: Average mask area (as fraction of frame)
            bird_count: Number of birds detected
            
        Returns:
            Estimated total flock weight in grams
        """
        if bird_count == 0 or mask_area <= 0:
            return 0.0
        
        # Estimate individual bird weight
        individual_weight = mask_area * self.calibration_factor
        individual_weight = np.clip(individual_weight, self.min_weight, self.max_weight)
        
        # Total flock weight
        total_weight = individual_weight * bird_count
        
        # Record for trend analysis
        self.weight_history.append((datetime.now(), total_weight, bird_count))
        
        return total_weight
    
    def get_growth_rate(self, window_hours: float = 24.0) -> float:
        """
        Calculate growth rate over time window.
        
        Args:
            window_hours: Look-back window
            
        Returns:
            Growth rate in grams/hour
        """
        if len(self.weight_history) < 2:
            return 0.0
        
        now = datetime.now()
        cutoff = now.timestamp() - (window_hours * 3600)
        
        recent = [(t, w, c) for t, w, c in self.weight_history if t.timestamp() > cutoff]
        
        if len(recent) < 2:
            return 0.0
        
        # Simple linear regression
        times = [(t.timestamp() - recent[0][0].timestamp()) / 3600 for t, w, c in recent]
        weights = [w for t, w, c in recent]
        
        if len(set(times)) < 2:
            return 0.0
        
        # Least squares
        n = len(times)
        sum_x = sum(times)
        sum_y = sum(weights)
        sum_xy = sum(t * w for t, w in zip(times, weights))
        sum_xx = sum(t * t for t in times)
        
        slope = (n * sum_xy - sum_x * sum_y) / (n * sum_xx - sum_x * sum_x + 1e-9)
        
        return slope
    
    def estimate_days_to_target(
        self,
        current_avg_weight: float,
        target_weight: float = 2500.0
    ) -> Optional[float]:
        """
        Estimate days until birds reach target weight.
        
        Args:
            current_avg_weight: Current average bird weight
            target_weight: Target weight per bird
            
        Returns:
            Estimated days, or None if not achievable
        """
        growth_rate = self.get_growth_rate()
        
        if growth_rate <= 0:
            return None
        
        weight_needed = target_weight - current_avg_weight
        if weight_needed <= 0:
            return 0.0
        
        hours_needed = weight_needed / growth_rate
        return hours_needed / 24


class AnomalyDetector:
    """
    Detects behavioral anomalies in poultry flocks.
    
    Uses Isolation Forest on multiple features:
    - Bird count variations
    - Movement patterns
    - Clustering behavior
    
    Anomalies can indicate:
    - Piling/overcrowding (stress, temperature issues)
    - Low movement (health issues)
    - Sudden count changes (mortality, escape)
    """
    
    def __init__(
        self,
        contamination: float = 0.05,  # Expected anomaly rate
        n_estimators: int = 100,
        random_state: int = 42
    ):
        """
        Initialize anomaly detector.
        
        Args:
            contamination: Expected proportion of anomalies
            n_estimators: Number of trees in forest
            random_state: Random seed
        """
        self.contamination = contamination
        self.n_estimators = n_estimators
        self.random_state = random_state
        
        self.model: Optional[IsolationForest] = None
        self.scaler = StandardScaler()
        self.is_fitted = False
        
        # Feature history for fitting
        self.feature_buffer: List[List[float]] = []
        self.buffer_size = 500  # Minimum samples before fitting
        
        # Anomaly log
        self.anomaly_log: List[Dict] = []
    
    def _extract_features(self, metrics: BehaviorMetrics) -> List[float]:
        """Extract features from metrics for anomaly detection."""
        return [
            metrics.bird_count,
            metrics.avg_mask_area * 100,  # Scale up for better separation
            metrics.movement_index * 100,
            metrics.clustering_coefficient
        ]
    
    def update(self, metrics: BehaviorMetrics) -> Tuple[bool, float]:
        """
        Update detector with new observation.
        
        Args:
            metrics: Current behavioral metrics
            
        Returns:
            (is_anomaly, anomaly_score)
        """
        features = self._extract_features(metrics)
        self.feature_buffer.append(features)
        
        # Keep buffer limited
        if len(self.feature_buffer) > self.buffer_size * 2:
            self.feature_buffer = self.feature_buffer[-self.buffer_size:]
        
        # Fit if we have enough data
        if not self.is_fitted and len(self.feature_buffer) >= self.buffer_size:
            self._fit()
        
        if not self.is_fitted:
            return False, 0.0
        
        # Predict
        features_scaled = self.scaler.transform([features])
        prediction = self.model.predict(features_scaled)[0]
        score = -self.model.score_samples(features_scaled)[0]  # Higher = more anomalous
        
        is_anomaly = prediction == -1
        
        if is_anomaly:
            self._log_anomaly(metrics, score)
        
        return is_anomaly, float(score)
    
    def _fit(self):
        """Fit the anomaly detector on buffered data."""
        X = np.array(self.feature_buffer)
        
        self.scaler.fit(X)
        X_scaled = self.scaler.transform(X)
        
        self.model = IsolationForest(
            contamination=self.contamination,
            n_estimators=self.n_estimators,
            random_state=self.random_state
        )
        self.model.fit(X_scaled)
        self.is_fitted = True
        
        print(f"[INFO] Anomaly detector fitted on {len(X)} samples")
    
    def _log_anomaly(self, metrics: BehaviorMetrics, score: float):
        """Log detected anomaly."""
        anomaly_type = self._classify_anomaly(metrics)
        
        log_entry = {
            "timestamp": metrics.timestamp.isoformat(),
            "type": anomaly_type,
            "score": round(score, 3),
            "bird_count": metrics.bird_count,
            "movement": round(metrics.movement_index, 4),
            "clustering": round(metrics.clustering_coefficient, 4)
        }
        
        self.anomaly_log.append(log_entry)
        print(f"[ALERT] Anomaly detected: {anomaly_type} (score: {score:.2f})")
    
    def _classify_anomaly(self, metrics: BehaviorMetrics) -> str:
        """Classify the type of anomaly."""
        if metrics.clustering_coefficient > 0.7:
            return "HIGH_CLUSTERING_PILING"
        elif metrics.movement_index < 0.01:
            return "LOW_MOVEMENT_LETHARGY"
        elif metrics.movement_index > 0.3:
            return "HIGH_MOVEMENT_PANIC"
        elif metrics.bird_count == 0:
            return "NO_BIRDS_DETECTED"
        else:
            return "GENERAL_ANOMALY"
    
    def get_anomaly_summary(self) -> Dict[str, Any]:
        """Get summary of detected anomalies."""
        if not self.anomaly_log:
            return {"total": 0, "by_type": {}}
        
        by_type = {}
        for entry in self.anomaly_log:
            t = entry["type"]
            by_type[t] = by_type.get(t, 0) + 1
        
        return {
            "total": len(self.anomaly_log),
            "by_type": by_type,
            "recent": self.anomaly_log[-10:]
        }
    
    def save(self, filepath: str):
        """Save fitted model."""
        if not self.is_fitted:
            print("[WARN] Model not fitted, nothing to save")
            return
        
        data = {
            "model": self.model,
            "scaler": self.scaler,
            "contamination": self.contamination
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        
        print(f"[SUCCESS] Model saved: {filepath}")
    
    def load(self, filepath: str):
        """Load fitted model."""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
        
        self.model = data["model"]
        self.scaler = data["scaler"]
        self.contamination = data["contamination"]
        self.is_fitted = True
        
        print(f"[SUCCESS] Model loaded: {filepath}")


class BehaviorAnalyzer:
    """
    Main analyzer combining yield estimation and anomaly detection.
    """
    
    def __init__(self):
        self.yield_estimator = YieldEstimator()
        self.anomaly_detector = AnomalyDetector()
        self.metrics_history: List[BehaviorMetrics] = []
    
    def analyze(
        self,
        bird_count: int,
        avg_mask_area: float,
        movement_index: float,
        clustering_coefficient: float = 0.0
    ) -> BehaviorMetrics:
        """
        Analyze current flock behavior.
        
        Args:
            bird_count: Number of birds detected
            avg_mask_area: Average mask area fraction
            movement_index: Movement index (0-1)
            clustering_coefficient: Clustering coefficient (0-1)
            
        Returns:
            Complete behavior metrics
        """
        timestamp = datetime.now()
        
        # Estimate yield
        estimated_yield = self.yield_estimator.estimate_weight(
            avg_mask_area, bird_count
        )
        
        # Create metrics
        metrics = BehaviorMetrics(
            timestamp=timestamp,
            bird_count=bird_count,
            avg_mask_area=avg_mask_area,
            movement_index=movement_index,
            clustering_coefficient=clustering_coefficient,
            estimated_yield=estimated_yield
        )
        
        # Check for anomalies
        is_anomaly, score = self.anomaly_detector.update(metrics)
        metrics.is_anomaly = is_anomaly
        metrics.anomaly_score = score
        
        self.metrics_history.append(metrics)
        
        return metrics
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get data formatted for dashboard display."""
        if not self.metrics_history:
            return {}
        
        recent = self.metrics_history[-100:]  # Last 100 observations
        
        return {
            "current": {
                "bird_count": recent[-1].bird_count,
                "estimated_yield_kg": recent[-1].estimated_yield / 1000,
                "movement_index": recent[-1].movement_index,
                "is_anomaly": recent[-1].is_anomaly
            },
            "trends": {
                "bird_counts": [m.bird_count for m in recent],
                "yields": [m.estimated_yield / 1000 for m in recent],
                "movement": [m.movement_index for m in recent],
                "timestamps": [m.timestamp.isoformat() for m in recent]
            },
            "anomalies": self.anomaly_detector.get_anomaly_summary(),
            "growth_rate_per_hour": self.yield_estimator.get_growth_rate()
        }
    
    def export_metrics(self, filepath: str):
        """Export metrics history to CSV."""
        if not self.metrics_history:
            return
        
        df = pd.DataFrame([
            {
                "timestamp": m.timestamp,
                "bird_count": m.bird_count,
                "avg_mask_area": m.avg_mask_area,
                "movement_index": m.movement_index,
                "clustering": m.clustering_coefficient,
                "estimated_yield": m.estimated_yield,
                "is_anomaly": m.is_anomaly,
                "anomaly_score": m.anomaly_score
            }
            for m in self.metrics_history
        ])
        
        df.to_csv(filepath, index=False)
        print(f"[SUCCESS] Metrics exported: {filepath}")


def main():
    """Test the behavior analyzer."""
    analyzer = BehaviorAnalyzer()
    
    # Simulate data stream
    np.random.seed(42)
    
    for i in range(600):  # 600 frames
        # Normal behavior with some variation
        bird_count = int(np.random.normal(50, 5))
        avg_mask_area = np.random.normal(0.02, 0.003)
        movement_index = np.random.normal(0.1, 0.02)
        clustering = np.random.uniform(0.2, 0.4)
        
        # Inject anomalies
        if i == 300:  # Panic event
            movement_index = 0.5
        if i == 400:  # Piling event
            clustering = 0.85
        if i == 450:  # Lethargy
            movement_index = 0.005
        
        metrics = analyzer.analyze(bird_count, avg_mask_area, movement_index, clustering)
        
        if i % 100 == 0:
            print(f"Frame {i}: count={bird_count}, yield={metrics.estimated_yield:.0f}g")
    
    # Summary
    print("\n" + "="*50)
    print("ANALYSIS SUMMARY")
    print("="*50)
    
    data = analyzer.get_dashboard_data()
    print(f"Final bird count: {data['current']['bird_count']}")
    print(f"Estimated yield: {data['current']['estimated_yield_kg']:.2f} kg")
    print(f"Anomalies detected: {data['anomalies']['total']}")
    print(f"Anomaly types: {data['anomalies'].get('by_type', {})}")


if __name__ == "__main__":
    main()
