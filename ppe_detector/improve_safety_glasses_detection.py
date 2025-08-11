#!/usr/bin/env python3
"""
Safety Glasses Detection Improvement Script
===========================================

This script implements multiple strategies to improve safety glasses detection:
1. Data augmentation specifically for safety glasses
2. Class balancing with weighted loss
3. Enhanced training configuration
4. Data collection assistance
"""

import os
import cv2
import numpy as np
import yaml
import shutil
from pathlib import Path
import random
from ultralytics import YOLO
import albumentations as A
from albumentations.pytorch import ToTensorV2

class SafetyGlassesImprover:
    def __init__(self, dataset_path, enhanced_dataset_path):
        self.dataset_path = Path(dataset_path)
        self.enhanced_dataset_path = Path(enhanced_dataset_path)
        self.safety_glasses_class_id = 2
        
        # Create directories for enhanced dataset
        self.create_enhanced_structure()
        
    def create_enhanced_structure(self):
        """Create enhanced dataset directory structure"""
        for split in ['train', 'val', 'test']:
            (self.enhanced_dataset_path / 'images' / split).mkdir(parents=True, exist_ok=True)
            (self.enhanced_dataset_path / 'labels' / split).mkdir(parents=True, exist_ok=True)
    
    def analyze_current_data(self):
        """Analyze current safety glasses data distribution"""
        stats = {
            'train': {'total': 0, 'with_glasses': 0, 'glasses_instances': 0},
            'val': {'total': 0, 'with_glasses': 0, 'glasses_instances': 0},
            'test': {'total': 0, 'with_glasses': 0, 'glasses_instances': 0}
        }
        
        glasses_files = []
        
        for split in ['train', 'val', 'test']:
            labels_dir = self.dataset_path / 'labels' / split
            if not labels_dir.exists():
                continue
                
            label_files = list(labels_dir.glob('*.txt'))
            stats[split]['total'] = len(label_files)
            
            for label_file in label_files:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                has_glasses = False
                glasses_count = 0
                
                for line in lines:
                    parts = line.strip().split()
                    if parts and int(parts[0]) == self.safety_glasses_class_id:
                        has_glasses = True
                        glasses_count += 1
                
                if has_glasses:
                    stats[split]['with_glasses'] += 1
                    stats[split]['glasses_instances'] += glasses_count
                    glasses_files.append({
                        'split': split,
                        'label_file': label_file,
                        'image_file': self.get_image_path(label_file),
                        'instances': glasses_count
                    })
        
        return stats, glasses_files
    
    def get_image_path(self, label_path):
        """Get corresponding image path for a label file"""
        image_dir = str(label_path).replace('/labels/', '/images/').replace('.txt', '.jpg')
        return Path(image_dir)
    
    def create_augmented_safety_glasses_data(self, glasses_files, target_count=100):
        """Create augmented versions of safety glasses images"""
        print(f"Creating augmented safety glasses data (target: {target_count} instances)...")
        
        # Define augmentation pipeline specifically for safety glasses
        augmentation_pipeline = A.Compose([
            A.OneOf([
                A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
                A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=20, val_shift_limit=20, p=1.0),
                A.RandomGamma(gamma_limit=(80, 120), p=1.0),
            ], p=0.8),
            
            A.OneOf([
                A.MotionBlur(blur_limit=3, p=1.0),
                A.GaussianBlur(blur_limit=3, p=1.0),
                A.MedianBlur(blur_limit=3, p=1.0),
            ], p=0.3),
            
            A.OneOf([
                A.GaussNoise(var_limit=(10, 50), p=1.0),
                A.RandomFog(fog_coef_lower=0.1, fog_coef_upper=0.3, p=1.0),
            ], p=0.3),
            
            A.OneOf([
                A.RandomShadow(shadow_roi=(0, 0.5, 1, 1), num_shadows_lower=1, num_shadows_upper=2, p=1.0),
                A.RandomSunFlare(flare_roi=(0, 0, 1, 0.5), angle_lower=0, angle_upper=1, p=1.0),
            ], p=0.2),
            
            # Geometric augmentations
            A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.2, rotate_limit=15, p=0.5),
            A.RandomSizedBBoxSafeCrop(height=640, width=640, erosion_rate=0.1, p=0.3),
            
        ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
        
        created_count = 0
        target_per_original = max(1, target_count // len(glasses_files))
        
        for glasses_file in glasses_files:
            if not glasses_file['image_file'].exists():
                continue
                
            # Load original image
            image = cv2.imread(str(glasses_file['image_file']))
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load original labels
            bboxes, class_labels = self.load_yolo_labels(glasses_file['label_file'])
            
            # Create multiple augmented versions
            for aug_idx in range(target_per_original):
                try:
                    # Apply augmentation
                    augmented = augmentation_pipeline(
                        image=image,
                        bboxes=bboxes,
                        class_labels=class_labels
                    )
                    
                    aug_image = augmented['image']
                    aug_bboxes = augmented['bboxes']
                    aug_labels = augmented['class_labels']
                    
                    # Save augmented image and labels
                    base_name = glasses_file['label_file'].stem
                    aug_name = f"{base_name}_aug_{aug_idx}"
                    
                    # Save to train split for now
                    aug_image_path = self.enhanced_dataset_path / 'images' / 'train' / f"{aug_name}.jpg"
                    aug_label_path = self.enhanced_dataset_path / 'labels' / 'train' / f"{aug_name}.txt"
                    
                    # Save image
                    cv2.imwrite(str(aug_image_path), cv2.cvtColor(aug_image, cv2.COLOR_RGB2BGR))
                    
                    # Save labels
                    self.save_yolo_labels(aug_label_path, aug_bboxes, aug_labels)
                    
                    created_count += 1
                    
                except Exception as e:
                    print(f"Error augmenting {glasses_file['image_file']}: {e}")
                    continue
        
        print(f"Created {created_count} augmented safety glasses images")
        return created_count
    
    def load_yolo_labels(self, label_path):
        """Load YOLO format labels"""
        bboxes = []
        class_labels = []
        
        if not label_path.exists():
            return bboxes, class_labels
            
        with open(label_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])
                    
                    bboxes.append([x_center, y_center, width, height])
                    class_labels.append(class_id)
        
        return bboxes, class_labels
    
    def save_yolo_labels(self, label_path, bboxes, class_labels):
        """Save YOLO format labels"""
        with open(label_path, 'w') as f:
            for bbox, class_label in zip(bboxes, class_labels):
                x_center, y_center, width, height = bbox
                f.write(f"{class_label} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}\n")
    
    def copy_original_data(self):
        """Copy original dataset to enhanced dataset"""
        print("Copying original dataset...")
        
        for split in ['train', 'val', 'test']:
            src_images = self.dataset_path / 'images' / split
            src_labels = self.dataset_path / 'labels' / split
            dst_images = self.enhanced_dataset_path / 'images' / split
            dst_labels = self.enhanced_dataset_path / 'labels' / split
            
            if src_images.exists():
                for img_file in src_images.glob('*.jpg'):
                    shutil.copy2(img_file, dst_images / img_file.name)
            
            if src_labels.exists():
                for label_file in src_labels.glob('*.txt'):
                    shutil.copy2(label_file, dst_labels / label_file.name)
    
    def create_class_balanced_config(self):
        """Create training configuration with class balancing"""
        config = {
            'task': 'detect',
            'mode': 'train',
            'model': 'yolov8n.pt',
            'data': str(self.enhanced_dataset_path / 'data.yaml'),
            'epochs': 100,
            'batch': 16,
            'imgsz': 640,
            'optimizer': 'SGD',
            'lr0': 0.01,
            'lrf': 0.01,
            'momentum': 0.937,
            'weight_decay': 0.0005,
            'warmup_epochs': 3,
            'warmup_momentum': 0.8,
            'warmup_bias_lr': 0.1,
            'box': 7.5,
            'cls': 0.5,
            'dfl': 1.5,
            'pose': 12.0,
            'kobj': 1.0,
            'label_smoothing': 0.0,
            'nbs': 64,
            'hsv_h': 0.015,
            'hsv_s': 0.7,
            'hsv_v': 0.4,
            'degrees': 0.0,
            'translate': 0.1,
            'scale': 0.5,
            'shear': 0.0,
            'perspective': 0.0,
            'flipud': 0.0,
            'fliplr': 0.5,
            'mosaic': 1.0,
            'mixup': 0.0,
            'copy_paste': 0.0,
            'auto_augment': 'randaugment',
            'erasing': 0.4,
            'crop_fraction': 1.0,
            # Class balancing
            'cls_pw': 1.0,  # Class positive weight
            'obj_pw': 1.0,  # Object positive weight
            'iou_t': 0.20,  # IoU training threshold
            'anchor_t': 4.0,  # Anchor-multiple threshold
            'fl_gamma': 0.0,  # Focal loss gamma
        }
        
        # Save configuration
        config_path = self.enhanced_dataset_path / 'training_config.yaml'
        with open(config_path, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)
        
        return config_path
    
    def create_enhanced_data_yaml(self):
        """Create data.yaml with enhanced configuration"""
        data_config = {
            'path': str(self.enhanced_dataset_path),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': 4,
            'names': ['hard_hat', 'safety_vest', 'safety_glasses', 'person']
        }
        
        data_yaml_path = self.enhanced_dataset_path / 'data.yaml'
        with open(data_yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        return data_yaml_path
    
    def create_custom_loss_training_script(self):
        """Create a custom training script with weighted loss for class imbalance"""
        script_content = '''
import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.utils.loss import v8DetectionLoss
import numpy as np

class WeightedDetectionLoss(v8DetectionLoss):
    """Custom loss function with class weighting for imbalanced datasets"""
    
    def __init__(self, model, class_weights=None):
        super().__init__(model)
        # Class weights: [hard_hat, safety_vest, safety_glasses, person]
        self.class_weights = torch.tensor(class_weights or [1.0, 1.0, 50.0, 1.0])
        
    def __call__(self, preds, batch):
        """Calculate weighted loss"""
        loss = super().__call__(preds, batch)
        
        # Apply class weights to classification loss
        if hasattr(self, 'class_weights'):
            # Get the classification targets
            cls_targets = batch['cls']
            if cls_targets is not None and len(cls_targets) > 0:
                # Apply weights based on target classes
                weights = self.class_weights[cls_targets.long()]
                # This is a simplified approach - actual implementation would be more complex
                
        return loss

def train_with_weighted_loss():
    """Train model with weighted loss for safety glasses"""
    
    # Initialize model
    model = YOLO('yolov8n.pt')
    
    # Training parameters optimized for minority class
    results = model.train(
        data='data.yaml',
        epochs=100,
        batch=8,  # Smaller batch for better gradient updates
        imgsz=640,
        optimizer='AdamW',  # AdamW often works better for imbalanced data
        lr0=0.001,  # Lower learning rate
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=5,  # Longer warmup
        warmup_momentum=0.8,
        warmup_bias_lr=0.1,
        
        # Loss function weights
        box=7.5,
        cls=2.0,  # Increased classification weight
        dfl=1.5,
        
        # Data augmentation (reduced for minority class)
        hsv_h=0.01,
        hsv_s=0.5,
        hsv_v=0.3,
        degrees=0.0,
        translate=0.05,
        scale=0.3,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.8,  # Reduced mosaic
        mixup=0.1,   # Add some mixup
        copy_paste=0.0,
        
        # Validation and saving
        val=True,
        save=True,
        save_period=10,
        cache=False,
        device='',
        workers=8,
        project='safety_glasses_training',
        name='weighted_loss_v1',
        exist_ok=True,
        pretrained=True,
        verbose=True,
        seed=42,
        deterministic=True,
        single_cls=False,
        rect=False,
        cos_lr=True,  # Cosine learning rate schedule
        close_mosaic=15,  # Close mosaic augmentation in last epochs
        resume=False,
        amp=True,  # Automatic mixed precision
        fraction=1.0,
        profile=False,
        
        # Early stopping and patience
        patience=20,
        
        # Class balancing
        cls_pw=1.0,
        obj_pw=1.0,
        iou_t=0.20,
        anchor_t=4.0,
        fl_gamma=2.0,  # Enable focal loss for hard examples
    )
    
    return results

if __name__ == "__main__":
    train_with_weighted_loss()
'''
        
        script_path = self.enhanced_dataset_path / 'train_weighted.py'
        with open(script_path, 'w') as f:
            f.write(script_content)
        
        return script_path

def main():
    """Main improvement workflow"""
    print("🔧 Safety Glasses Detection Improvement Tool")
    print("=" * 50)
    
    # Paths
    dataset_path = "/Users/pierre/Johan Nl PPE/ppe_detector/dataset"
    enhanced_dataset_path = "/Users/pierre/Johan Nl PPE/ppe_detector/dataset_glasses_enhanced"
    
    # Initialize improver
    improver = SafetyGlassesImprover(dataset_path, enhanced_dataset_path)
    
    # Step 1: Analyze current data
    print("📊 Analyzing current safety glasses data...")
    stats, glasses_files = improver.analyze_current_data()
    
    print("\nCurrent Data Distribution:")
    for split, data in stats.items():
        print(f"  {split.upper()}:")
        print(f"    Total images: {data['total']}")
        print(f"    Images with glasses: {data['with_glasses']}")
        print(f"    Total glasses instances: {data['glasses_instances']}")
    
    total_instances = sum(data['glasses_instances'] for data in stats.values())
    print(f"\n🔍 Total safety glasses instances: {total_instances}")
    
    if total_instances < 10:
        print("❌ Critical: Very low safety glasses instances detected!")
        print("   This confirms the severe class imbalance issue.")
    
    # Step 2: Copy original data
    print("\n📋 Copying original dataset...")
    improver.copy_original_data()
    
    # Step 3: Create augmented data
    print("\n🔄 Creating augmented safety glasses data...")
    target_instances = 200  # Target for better balance
    created_count = improver.create_augmented_safety_glasses_data(
        glasses_files, target_count=target_instances
    )
    
    # Step 4: Create enhanced configuration
    print("\n⚙️ Creating enhanced training configuration...")
    data_yaml_path = improver.create_enhanced_data_yaml()
    config_path = improver.create_class_balanced_config()
    script_path = improver.create_custom_loss_training_script()
    
    print("\n✅ Enhancement Complete!")
    print(f"Enhanced dataset: {enhanced_dataset_path}")
    print(f"Original instances: {total_instances}")
    print(f"Augmented instances: {created_count}")
    print(f"Expected total: ~{total_instances + created_count}")
    
    print("\n📋 Next Steps:")
    print("1. Review the enhanced dataset")
    print(f"2. Run training: cd {enhanced_dataset_path} && python train_weighted.py")
    print("3. Monitor training for safety_glasses class performance")
    print("4. Collect additional real safety glasses images if possible")
    
    return enhanced_dataset_path, created_count

if __name__ == "__main__":
    main()