# Phase 2: Data Collection and Annotation - Complete Setup

## 🎉 Phase 2 is Ready!

Your PPE detection system is now fully equipped with comprehensive data collection and annotation tools.

## 📋 Available Tools

### 1. **Complete Workflow** (`phase2_workflow.py`)
- **Guided workflow** through all Phase 2 steps
- **Interactive prompts** for each stage
- **Automatic validation** and progress tracking
- **Usage**: `python phase2_workflow.py`

### 2. **Frame Extraction** (`extract_frames.py`)
- Extract frames from video files at specified intervals
- **Usage**: `python extract_frames.py video.mp4 --output frames --interval 30`
- **Features**: Progress tracking, customizable intervals, batch processing

### 3. **Dataset Organization** (`organize_dataset.py`)
- Organize raw images into train/validation splits
- **Usage**: `python organize_dataset.py raw_frames --output dataset --train-ratio 0.8`
- **Features**: Random shuffling, configurable splits, automatic label copying

### 4. **Annotation Validation** (`validate_annotations.py`)
- Validate YOLO annotation quality and consistency
- **Usage**: `python validate_annotations.py dataset`
- **Features**: Format validation, coordinate checking, issue reporting

### 5. **Dataset Statistics** (`dataset_stats.py`)
- Generate comprehensive dataset statistics and visualizations
- **Usage**: `python dataset_stats.py dataset --output stats`
- **Features**: Class distribution plots, image size analysis, JSON export

### 6. **Quick Annotation Start** (`start_annotation.py`)
- Quick setup and launch of LabelImg for annotation
- **Usage**: `python start_annotation.py`
- **Features**: Environment checking, directory setup, LabelImg configuration

## 🚀 Quick Start Guide

### Option 1: Complete Guided Workflow
```bash
cd ppe_detector
source venv/bin/activate
python phase2_workflow.py
```

### Option 2: Step-by-Step Process
```bash
# 1. Extract frames from video
python extract_frames.py your_video.mp4 --output raw_frames

# 2. Organize into train/val splits
python organize_dataset.py raw_frames --output dataset

# 3. Start annotation
python start_annotation.py

# 4. Validate annotations
python validate_annotations.py dataset

# 5. Generate statistics
python dataset_stats.py dataset
```

## 📊 Current Status

Your dataset structure is ready:
```
ppe_detector/dataset/
├── images/
│   ├── train/          # Training images (80%)
│   └── val/            # Validation images (20%)
└── labels/
    ├── train/          # Training annotations
    └── val/            # Validation annotations
```

## 🎯 Next Steps

1. **Collect Data**: Gather warehouse/construction site videos or images
2. **Extract Frames**: Use `extract_frames.py` to create image dataset
3. **Organize Data**: Use `organize_dataset.py` to split into train/val
4. **Annotate**: Use LabelImg to create YOLO annotations
5. **Validate**: Use `validate_annotations.py` to check quality
6. **Monitor Progress**: Use `dataset_stats.py` to track statistics

## 📋 Annotation Guidelines

### Class Names
- `hard_hat` - Safety helmets
- `safety_vest` - High-visibility vests
- `safety_glasses` - Protective eyewear
- `person` - Full person (for context)

### Quality Standards
- **Minimum**: 500+ training images
- **Per Class**: 50+ annotations minimum
- **Variety**: Different angles, lighting, distances
- **Consistency**: Uniform annotation style

## 🔧 LabelImg Configuration

1. **Format**: Set to YOLO (View → Auto Save Mode)
2. **Save Directory**: `dataset/labels/train/` or `dataset/labels/val/`
3. **Image Directory**: `dataset/images/train/` or `dataset/images/val/`
4. **Keyboard Shortcuts**:
   - `W` - Create bounding box
   - `D` - Next image
   - `A` - Previous image
   - `Ctrl+S` - Save

## 📈 Progress Tracking

Use these commands to monitor your progress:

```bash
# Check annotation quality
python validate_annotations.py dataset

# Generate statistics and plots
python dataset_stats.py dataset

# View current dataset status
ls -la dataset/images/train/ | wc -l
ls -la dataset/labels/train/ | wc -l
```

## ⚠️ Important Notes

- **Backup**: Always backup your original data
- **Consistency**: Use consistent annotation standards
- **Quality**: Validate annotations regularly
- **Balance**: Aim for balanced class distribution
- **Licensing**: Keep track of data sources and licensing

## 🎉 Ready for Phase 3

Once you have:
- ✅ 500+ training images
- ✅ Good quality annotations
- ✅ Balanced class distribution
- ✅ Validated dataset

You'll be ready to proceed to **Phase 3: Model Training**!

---

**Need Help?** Check the `data_collection_guide.md` for detailed instructions and troubleshooting tips. 