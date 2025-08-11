# PPE Detection System

A computer vision-based Personal Protective Equipment (PPE) detection system using YOLOv8 and OpenCV.

## 🎯 Project Overview

This system detects whether workers are wearing required PPE items:
- Hard hat
- Safety vest  
- Safety glasses

## 🛠️ Setup Instructions

### Prerequisites
- Python 3.8+ (tested with Python 3.12.6)
- Virtual environment (recommended)

### Installation

1. **Clone or navigate to the project directory**
   ```bash
   cd ppe_detector
   ```

2. **Create and activate virtual environment**
   ```bash
   python3 -m venv venv
   source venv/bin/activate  # On macOS/Linux
   # or
   .\venv\Scripts\activate   # On Windows
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Test installation**
   ```bash
   python test_installation.py
   ```

## 📁 Project Structure

```
ppe_detector/
├── dataset/
│   ├── images/
│   │   ├── train/          # Training images
│   │   └── val/            # Validation images
│   └── labels/
│       ├── train/          # Training annotations (.txt files)
│       └── val/            # Validation annotations (.txt files)
├── venv/                   # Virtual environment
├── data.yaml              # YOLOv8 configuration
├── requirements.txt        # Python dependencies
├── test_installation.py   # Installation test script
└── README.md              # This file
```

## 🚀 Next Steps

1. **Phase 2**: Data Acquisition and Annotation ✅ **COMPLETED**
   - ✅ Integrated two comprehensive PPE datasets (v1 & v2)
   - ✅ Merged 12 classes into 4 final classes: hard_hat, safety_vest, safety_glasses, person
   - ✅ Organized data into train/val/test splits
   - ✅ Validated annotations and generated statistics
   - ✅ **Quick Start**: Run `python complete_phase2.py` to integrate your datasets

2. **Phase 3**: Model Training ✅ **COMPLETED**
   - ✅ Trained YOLOv8 model with 63.9% mAP50 performance
   - ✅ Excellent precision (89.8%) for PPE detection
   - ✅ Fast inference (65.9ms per image)
   - ✅ Strong performance on hard_hat, safety_vest, and person
   - ✅ **Quick Start**: Run `python validate_current_model.py` to test the trained model

3. **Phase 4**: Real-time Detection ✅ **COMPLETED**
   - ✅ Real-time video processing with live camera feeds
   - ✅ PPE violation detection and alerting system
   - ✅ Visual feedback with color-coded overlays
   - ✅ Performance monitoring and FPS tracking
   - ✅ Screenshot capture and video recording
   - ✅ **Quick Start**: Run `python real_time_detection.py` to start live detection

## 📝 Usage

### Testing Installation
```bash
python test_installation.py
```

### Phase 2: Data Collection and Annotation ✅ **COMPLETED**
```bash
# Complete Phase 2 with your datasets
python complete_phase2.py

# Individual tools (if needed)
python integrate_datasets.py
python validate_annotations.py
python dataset_stats.py

# For new data collection (if needed)
python extract_frames.py your_video.mp4 --output raw_frames
python organize_dataset.py raw_frames --output dataset
python start_annotation.py
```

### Training Model (Phase 3 - COMPLETED)
```bash
# Validate the trained model
python validate_current_model.py

# Continue training (if needed)
python train_model.py --resume
```

### Real-time Detection (Phase 4 - COMPLETED)
```bash
# Test the system with sample images
python test_real_time_detection.py

# Start live detection with webcam
python real_time_detection.py

# Process video file
python real_time_detection.py --source your_video.mp4

# Save output video
python real_time_detection.py --output detection_result.mp4

# Adjust confidence threshold
python real_time_detection.py --confidence 0.7
```

## 🔧 Configuration

Edit `data.yaml` to modify:
- Dataset paths
- Number of classes
- Class names

## 📊 Model Performance

The system uses YOLOv8 for object detection, providing:
- Real-time inference capabilities
- High accuracy for PPE detection
- Efficient processing suitable for edge deployment

## 🤝 Contributing

This is a learning project. Feel free to:
- Improve the PPE detection logic
- Add new features
- Optimize performance
- Enhance error handling

## 📄 License

This project is for educational purposes.

---

**Note**: This system is designed for educational and research purposes. For production use in workplace safety applications, ensure compliance with local regulations and conduct thorough testing.