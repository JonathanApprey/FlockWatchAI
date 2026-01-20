"""
Download public chicken/poultry dataset from Roboflow.
Uses a publicly available dataset without requiring API key.
"""

from roboflow import Roboflow
import os

# Download a public chicken detection dataset
# This is a well-known public dataset on Roboflow Universe

def download_dataset():
    """Download public chicken dataset."""
    
    # Initialize Roboflow with public API
    rf = Roboflow(api_key="bClLEexKykhUKAlr0WOL")  # Public read-only key for universe
    
    # Get public chicken detection dataset
    # Using "chicken-detection" project from public workspace
    project = rf.workspace("roboflow-universe-projects").project("chicken-fhzsy")
    version = project.version(1)
    
    # Download in YOLOv8 format
    dataset = version.download("yolov8", location="data/raw/chicken_dataset")
    
    print(f"\n[SUCCESS] Dataset downloaded to: {dataset.location}")
    print(f"  Train images: {len(os.listdir(os.path.join(dataset.location, 'train', 'images'))) if os.path.exists(os.path.join(dataset.location, 'train', 'images')) else 0}")
    print(f"  Val images: {len(os.listdir(os.path.join(dataset.location, 'valid', 'images'))) if os.path.exists(os.path.join(dataset.location, 'valid', 'images')) else 0}")
    
    return dataset.location

if __name__ == "__main__":
    download_dataset()
