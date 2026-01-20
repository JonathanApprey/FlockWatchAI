"""
FlockWatch AI - Simple Object Tracker (ByteTrack-inspired)

Basic multi-object tracking for monitoring individual bird movement.
Bonus feature for the portfolio project.
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass, field
from collections import defaultdict


@dataclass
class Track:
    """Single tracked object."""
    track_id: int
    bbox: Tuple[int, int, int, int]  # x1, y1, x2, y2
    confidence: float
    class_id: int
    age: int = 0
    hits: int = 1
    time_since_update: int = 0
    history: List[Tuple[int, int]] = field(default_factory=list)  # Center positions
    
    @property
    def center(self) -> Tuple[int, int]:
        x1, y1, x2, y2 = self.bbox
        return ((x1 + x2) // 2, (y1 + y2) // 2)
    
    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return (x2 - x1) * (y2 - y1)


class SimpleTracker:
    """
    Simple IoU-based multi-object tracker.
    
    Inspired by ByteTrack but simplified for demonstration.
    """
    
    def __init__(
        self,
        max_age: int = 30,           # Frames before track is deleted
        min_hits: int = 3,           # Minimum detections to confirm track
        iou_threshold: float = 0.3,  # IoU threshold for matching
        max_tracks: int = 100        # Maximum concurrent tracks
    ):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.max_tracks = max_tracks
        
        self.tracks: List[Track] = []
        self.next_id = 1
        self.frame_count = 0
        
        # Statistics
        self.total_tracks = 0
        self.active_tracks_history = []
    
    def update(
        self, 
        detections: List[Tuple[Tuple[int, int, int, int], float, int]]
    ) -> List[Track]:
        """
        Update tracker with new detections.
        
        Args:
            detections: List of (bbox, confidence, class_id)
            
        Returns:
            List of confirmed tracks
        """
        self.frame_count += 1
        
        # Predict track positions (simple - no motion model)
        for track in self.tracks:
            track.time_since_update += 1
        
        # Match detections to tracks
        if detections:
            matched, unmatched_dets, unmatched_tracks = self._match(detections)
            
            # Update matched tracks
            for track_idx, det_idx in matched:
                bbox, conf, cls_id = detections[det_idx]
                track = self.tracks[track_idx]
                track.bbox = bbox
                track.confidence = conf
                track.hits += 1
                track.time_since_update = 0
                track.history.append(track.center)
                
                # Keep history limited
                if len(track.history) > 50:
                    track.history = track.history[-50:]
            
            # Create new tracks for unmatched detections
            for det_idx in unmatched_dets:
                if len(self.tracks) < self.max_tracks:
                    bbox, conf, cls_id = detections[det_idx]
                    new_track = Track(
                        track_id=self.next_id,
                        bbox=bbox,
                        confidence=conf,
                        class_id=cls_id
                    )
                    new_track.history.append(new_track.center)
                    self.tracks.append(new_track)
                    self.next_id += 1
                    self.total_tracks += 1
        
        # Age tracks
        for track in self.tracks:
            track.age += 1
        
        # Remove dead tracks
        self.tracks = [
            t for t in self.tracks 
            if t.time_since_update <= self.max_age
        ]
        
        # Get confirmed tracks
        confirmed = [t for t in self.tracks if t.hits >= self.min_hits]
        
        self.active_tracks_history.append(len(confirmed))
        
        return confirmed
    
    def _match(
        self, 
        detections: List[Tuple[Tuple[int, int, int, int], float, int]]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        Match detections to existing tracks using IoU.
        
        Returns:
            (matched pairs, unmatched detection indices, unmatched track indices)
        """
        if not self.tracks or not detections:
            return [], list(range(len(detections))), list(range(len(self.tracks)))
        
        # Compute IoU matrix
        iou_matrix = np.zeros((len(self.tracks), len(detections)))
        
        for i, track in enumerate(self.tracks):
            for j, (det_bbox, _, _) in enumerate(detections):
                iou_matrix[i, j] = self._iou(track.bbox, det_bbox)
        
        # Greedy matching
        matched = []
        unmatched_dets = set(range(len(detections)))
        unmatched_tracks = set(range(len(self.tracks)))
        
        # Sort by IoU descending
        while True:
            if iou_matrix.size == 0:
                break
            
            max_iou = np.max(iou_matrix)
            if max_iou < self.iou_threshold:
                break
            
            i, j = np.unravel_index(np.argmax(iou_matrix), iou_matrix.shape)
            
            matched.append((i, j))
            unmatched_dets.discard(j)
            unmatched_tracks.discard(i)
            
            # Remove matched row and column
            iou_matrix[i, :] = 0
            iou_matrix[:, j] = 0
        
        return matched, list(unmatched_dets), list(unmatched_tracks)
    
    def _iou(
        self, 
        box1: Tuple[int, int, int, int], 
        box2: Tuple[int, int, int, int]
    ) -> float:
        """Compute IoU between two boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        intersection = max(0, x2 - x1) * max(0, y2 - y1)
        
        area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
        area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union = area1 + area2 - intersection
        
        return intersection / union if union > 0 else 0
    
    def get_track_stats(self) -> Dict:
        """Get tracking statistics."""
        return {
            "total_tracks_created": self.total_tracks,
            "current_active_tracks": len([t for t in self.tracks if t.hits >= self.min_hits]),
            "avg_active_tracks": np.mean(self.active_tracks_history) if self.active_tracks_history else 0,
            "frames_processed": self.frame_count
        }
    
    def get_movement_vectors(self) -> List[Tuple[int, float, float]]:
        """
        Get movement vectors for all confirmed tracks.
        
        Returns:
            List of (track_id, dx, dy) for last movement
        """
        vectors = []
        
        for track in self.tracks:
            if track.hits >= self.min_hits and len(track.history) >= 2:
                p1 = track.history[-2]
                p2 = track.history[-1]
                dx = p2[0] - p1[0]
                dy = p2[1] - p1[1]
                vectors.append((track.track_id, dx, dy))
        
        return vectors
    
    def calculate_clustering_coefficient(self) -> float:
        """
        Calculate how clustered the birds are.
        High value = birds are grouped together (potential piling).
        """
        confirmed = [t for t in self.tracks if t.hits >= self.min_hits]
        
        if len(confirmed) < 2:
            return 0.0
        
        # Calculate pairwise distances
        centers = [t.center for t in confirmed]
        distances = []
        
        for i in range(len(centers)):
            for j in range(i + 1, len(centers)):
                dx = centers[i][0] - centers[j][0]
                dy = centers[i][1] - centers[j][1]
                distances.append(np.sqrt(dx**2 + dy**2))
        
        if not distances:
            return 0.0
        
        # Normalize: lower distance = higher clustering
        avg_distance = np.mean(distances)
        max_reasonable_distance = 500  # Adjust based on frame size
        
        clustering = 1.0 - min(avg_distance / max_reasonable_distance, 1.0)
        return clustering


def main():
    """Test the tracker."""
    tracker = SimpleTracker()
    
    # Simulate detections over multiple frames
    test_detections = [
        # Frame 1
        [((100, 100, 150, 150), 0.9, 0)],
        # Frame 2
        [((105, 102, 155, 152), 0.88, 0)],
        # Frame 3
        [((110, 105, 160, 155), 0.91, 0), ((200, 200, 250, 250), 0.85, 0)],
        # Frame 4
        [((115, 107, 165, 157), 0.89, 0), ((205, 202, 255, 252), 0.87, 0)],
    ]
    
    for frame_idx, dets in enumerate(test_detections):
        tracks = tracker.update(dets)
        print(f"Frame {frame_idx + 1}: {len(tracks)} confirmed tracks")
        for t in tracks:
            print(f"  ID {t.track_id}: {t.center}, hits={t.hits}")
    
    print("\nStats:", tracker.get_track_stats())
    print("Clustering:", tracker.calculate_clustering_coefficient())


if __name__ == "__main__":
    main()
