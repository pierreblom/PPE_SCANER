# Safety Glasses Data Collection Strategy 👓

## 🎯 Current Situation
- **Only 6 safety glasses instances** in the entire dataset
- **Critical class imbalance** causing 0% recall
- **Urgent need** for 100+ additional safety glasses images

## 📊 Target Data Collection Goals

### Minimum Requirements
- **100+ safety glasses instances** (vs current 6)
- **Diverse scenarios** (indoor/outdoor, different lighting)
- **Various safety glasses types** (clear, tinted, goggles, etc.)
- **Different angles and poses**

### Quality Guidelines
- **High resolution** (minimum 640x640)
- **Clear visibility** of safety glasses
- **Good lighting** conditions
- **Minimal occlusion** of glasses area

## 🔍 Data Collection Sources

### 1. Stock Photography Websites
**Free Sources:**
- Unsplash.com - Search "safety glasses", "construction worker glasses"
- Pexels.com - "safety goggles", "industrial worker"
- Pixabay.com - "protective eyewear", "PPE glasses"

**Paid Sources:**
- Shutterstock.com
- Getty Images
- Adobe Stock

**Search Terms:**
```
"safety glasses"
"safety goggles" 
"protective eyewear"
"construction worker glasses"
"industrial safety glasses"
"clear safety glasses"
"tinted safety glasses"
"wraparound safety glasses"
"safety specs"
"workplace eye protection"
```

### 2. Video Frame Extraction
Extract frames from safety training videos:
- YouTube construction safety videos
- Industrial training content
- Workplace safety demonstrations

### 3. Manual Photography
**Indoor Scenarios:**
- Workshop environments
- Office/indoor construction
- Manufacturing floors
- Laboratory settings

**Outdoor Scenarios:**
- Construction sites
- Road work
- Landscaping/maintenance
- Solar installation

### 4. Synthetic Data Generation
- Use AI image generators (DALL-E, Midjourney, Stable Diffusion)
- Generate "construction worker wearing safety glasses"
- Create variations in poses, environments, lighting

## 📝 Annotation Guidelines

### Bounding Box Requirements
- **Class ID: 2** (safety_glasses)
- **Tight bounding boxes** around the glasses frame
- **Include lens area** but exclude excessive background
- **YOLO format**: `2 x_center y_center width height`

### Quality Checklist
- [ ] Glasses clearly visible
- [ ] Proper class ID (2)
- [ ] Tight, accurate bounding box
- [ ] No significant occlusion
- [ ] Good image quality

## 🛠 Data Processing Workflow

### 1. Collection Phase
```bash
# Create collection directory
mkdir -p /Users/pierre/Johan\ Nl\ PPE/ppe_detector/new_safety_glasses_data
cd /Users/pierre/Johan\ Nl\ PPE/ppe_detector/new_safety_glasses_data

# Organize by source
mkdir stock_photos
mkdir video_frames  
mkdir manual_photos
mkdir synthetic_data
```

### 2. Annotation Phase
**Tools:**
- LabelImg (recommended)
- Roboflow (online)
- CVAT (Computer Vision Annotation Tool)

**Process:**
1. Load images into annotation tool
2. Create bounding box around safety glasses
3. Assign class "safety_glasses" (ID: 2)
4. Export in YOLO format
5. Validate annotations

### 3. Integration Phase
```bash
# Run the improvement script
cd /Users/pierre/Johan\ Nl\ PPE/ppe_detector
python improve_safety_glasses_detection.py

# Add new manually collected data
python integrate_new_glasses_data.py
```

## 📈 Expected Improvement Timeline

### Phase 1: Quick Wins (1-2 days)
- [ ] Run augmentation script (creates ~200 instances)
- [ ] Collect 20-30 stock photos
- [ ] Basic annotation of new images
- [ ] Retrain model with enhanced dataset

**Expected Results:**
- Increase from 6 to ~250 instances
- Improve recall from 0% to 20-40%
- Reduce class imbalance significantly

### Phase 2: Substantial Improvement (1 week)
- [ ] Collect 100+ high-quality images
- [ ] Professional annotation
- [ ] Implement weighted loss training
- [ ] Extended training (100+ epochs)

**Expected Results:**
- 350+ total instances
- Recall: 60-80%
- mAP50: 40-60%
- Production-ready performance

### Phase 3: Professional Grade (2-4 weeks)
- [ ] 500+ diverse safety glasses images
- [ ] Multi-environment coverage
- [ ] Advanced augmentation techniques
- [ ] Model optimization

**Expected Results:**
- Recall: 80-90%
- mAP50: 70-85%
- Industrial deployment ready

## 🎯 Specific Collection Targets

### Safety Glasses Types to Include
1. **Clear safety glasses** (most common)
2. **Tinted/sunglasses style**
3. **Wraparound safety glasses**
4. **Safety goggles** (full coverage)
5. **Prescription safety glasses**
6. **Side-shield glasses**

### Scenarios to Cover
1. **Direct front view** (person facing camera)
2. **Profile view** (side angle)
3. **3/4 angle** (most common real-world angle)
4. **Slight head tilt/movement**
5. **Various lighting conditions**
6. **Multiple distances** (close-up to medium distance)

### Environmental Diversity
1. **Indoor workshops**
2. **Outdoor construction**
3. **Well-lit environments**
4. **Shadowy/challenging lighting**
5. **Different backgrounds**

## 🔧 Quick Start Commands

```bash
# 1. Run the improvement script
cd "/Users/pierre/Johan Nl PPE/ppe_detector"
python improve_safety_glasses_detection.py

# 2. Start collecting images
mkdir new_safety_glasses_data
cd new_safety_glasses_data

# 3. Download stock photos (example)
# Use browser or wget for specific images

# 4. Annotate with LabelImg
pip install labelImg
labelImg

# 5. Integrate new data
python integrate_new_glasses_data.py

# 6. Retrain model
cd dataset_glasses_enhanced
python train_weighted.py
```

## 📊 Success Metrics

### Short-term Goals (After Phase 1)
- [ ] Recall > 20%
- [ ] mAP50 > 10%
- [ ] Model actually detects safety glasses

### Medium-term Goals (After Phase 2)  
- [ ] Recall > 60%
- [ ] mAP50 > 40%
- [ ] Precision > 70%

### Long-term Goals (After Phase 3)
- [ ] Recall > 80%
- [ ] mAP50 > 70%
- [ ] Production deployment ready

## 🚨 Critical Action Items

### Immediate (Today)
1. **Run the improvement script** to create augmented data
2. **Start collecting stock photos** (target: 20-30 images)
3. **Set up annotation workflow**

### This Week
1. **Collect 100+ safety glasses images**
2. **Annotate all new data**
3. **Retrain model with enhanced dataset**
4. **Validate improvement in metrics**

### This Month
1. **Scale to 500+ instances**
2. **Optimize training pipeline**
3. **Deploy improved model**
4. **Monitor real-world performance**

---

**Remember**: The safety glasses detection failure is entirely due to insufficient training data. With proper data collection and the implemented improvements, we can achieve excellent performance comparable to the other PPE classes!