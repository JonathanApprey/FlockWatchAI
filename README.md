# FlockWatch AI 🐔

> **Production-grade Computer Vision system for poultry monitoring, yield estimation, and behavioral anomaly detection.**

Built as a portfolio project demonstrating end-to-end CV pipeline development, from data ingestion to edge deployment.

![Python](https://img.shields.io/badge/Python-3.9+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)
![YOLO11](https://img.shields.io/badge/YOLO11-Ultralytics-green)
![ONNX](https://img.shields.io/badge/ONNX-Runtime-purple)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-orange)

---

## 🎯 Why This Fits Tylmen Tech

| Job Requirement | Implementation |
|-----------------|----------------|
| CV + Deep Learning | YOLO11 detection & segmentation for bird counting |
| Data Quality | Auto-correction pipeline, augmentation for barn lighting |
| Statistical Analysis | Isolation Forest anomaly detection, yield regression |
| Production Deployment | ONNX Runtime, manual NMS, real-time streaming |
| Edge Optimization | Letterbox preprocessing, threaded inference pipeline |
| Real-time Pipelines | Buffered stream processor, movement tracking |

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                         FlockWatch AI                                │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────────┐  │
│  │              │    │              │    │                      │  │
│  │  VisionStream│───▶│  DataPulse   │───▶│    FarmView UI       │  │
│  │  (Inference) │    │  (Analytics) │    │    (Dashboard)       │  │
│  │              │    │              │    │                      │  │
│  └──────────────┘    └──────────────┘    └──────────────────────┘  │
│         │                   │                      │                │
│         ▼                   ▼                      ▼                │
│  ┌─────────────────────────────────────────────────────────────┐   │
│  │                                                              │   │
│  │  • ONNX Detector        • Yield Estimation    • Live Graphs │   │
│  │  • Stream Processor     • Anomaly Detection   • Alert System│   │
│  │  • Object Tracker       • Behavior Metrics    • Data Export │   │
│  │                                                              │   │
│  └─────────────────────────────────────────────────────────────┘   │
│                                                                      │
└─────────────────────────────────────────────────────────────────────┘
```

### Components

1. **VisionStream** (`src/inference/`)
   - ONNX-optimized detector with manual pre/postprocessing
   - Threaded stream processor for real-time video
   - IoU-based multi-object tracker

2. **DataPulse** (`src/analytics/`)
   - Yield estimation from segmentation masks
   - Isolation Forest anomaly detection (piling, panic, lethargy)
   - Movement and clustering analysis

3. **FarmView UI** (`src/ui/`)
   - Streamlit dashboard with live metrics
   - Real-time charts for count and yield
   - Alert system with actionable recommendations

---

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/JonathanApprey/FlockWatchAI.git
cd FlockWatchAI

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Run Dashboard (Demo Mode)

```bash
streamlit run src/ui/app.py
```

### Train Model

```bash
# Prepare sample dataset
python -m src.training.data_ingest --source sample

# Train detection model
python -m src.training.train --data data/raw/sample_dataset/data.yaml --epochs 50

# Export to ONNX (automatic after training, or manual)
python -m src.training.train --export-only models/runs/best.pt
```

### Run Inference

```bash
# On video file
python -m src.inference.detector --model models/best.onnx --source video.mp4

# Real-time processing with logging
python -m src.inference.stream_processor --model models/best.onnx --source video.mp4
```

---

## 📊 Performance Benchmarks

Tested on sample poultry footage:

| Metric | Value | Hardware |
|--------|-------|----------|
| Detection FPS | 45+ | RTX 3060 (CUDA) |
| Detection FPS | 8-12 | M1 MacBook (CPU) |
| Inference Latency | 22ms | RTX 3060 |
| Inference Latency | 85ms | M1 CPU |
| Model Size (ONNX) | 6.2 MB | YOLOv8n |
| Memory Usage | ~400 MB | Including video buffer |

---

## 📁 Project Structure

```
FlockWatchAI/
├── src/
│   ├── training/
│   │   ├── data_ingest.py      # Dataset download & management
│   │   ├── preprocessing.py    # Video frame extraction
│   │   ├── augmentation.py     # Barn-environment augmentations
│   │   ├── prepare_data.py     # Dataset splitting & validation
│   │   ├── train.py            # YOLOv8 training pipeline
│   │   └── evaluate.py         # Metrics & PR curves
│   │
│   ├── inference/
│   │   ├── detector.py         # ONNX detector with NMS
│   │   ├── stream_processor.py # Real-time video pipeline
│   │   └── tracker.py          # Multi-object tracking
│   │
│   ├── analytics/
│   │   └── behavior_models.py  # Yield & anomaly detection
│   │
│   └── ui/
│       └── app.py              # Streamlit dashboard
│
├── data/
│   ├── raw/                    # Source datasets
│   └── processed/              # Processed frames
│
├── models/                     # Trained model weights
├── tests/                      # Unit tests
├── notebooks/                  # Exploration
├── requirements.txt
└── README.md
```

---

## 🔬 Technical Highlights

### Custom ONNX Inference Pipeline

```python
# Manual letterbox preprocessing (not just model.predict())
img, metadata = self.preprocess(frame)  # Custom letterbox resize
outputs = self.session.run(...)          # ONNX Runtime
detections = self.postprocess(outputs)   # Manual NMS
```

### Barn-Environment Augmentations

```python
# Handles variable lighting, dust, shadows
transforms = [
    A.RandomBrightnessContrast(brightness_limit=0.3),
    A.RandomShadow(),      # Barn shadow simulation
    A.RandomFog(),         # Dust/haze
    A.CLAHE(),             # Low-light enhancement
]
```

### Anomaly Detection Features

```python
# Input: [bird_count, avg_area, movement, clustering]
# Detects: Piling, Panic, Lethargy, Missing birds
detector = IsolationForest(contamination=0.05)
```

---

## 📈 Key Metrics Tracked

- **Bird Count**: Real-time population monitoring
- **Estimated Yield**: Weight estimation from mask areas
- **Movement Index**: Activity level tracking
- **Clustering Coefficient**: Piling/stress detection
- **Anomaly Score**: Behavioral deviation alerts

---

## 🧪 Testing

```bash
# Run all tests
pytest tests/ -v

# Test inference module
pytest tests/test_inference.py -v

# Test with coverage
pytest tests/ --cov=src --cov-report=html
```

---

## 📄 License

MIT License - See [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgments

- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [ONNX Runtime](https://onnxruntime.ai/)
- [Albumentations](https://albumentations.ai/)
- [Streamlit](https://streamlit.io/)

---

<p align="center">
  <em>Demonstrating production-ready CV pipeline development</em>
</p>
