#!/usr/bin/env python3
"""
Validate YOLO annotations for quality and consistency
"""

import os
import cv2
import numpy as np
from pathlib import Path
import argparse
from collections import defaultdict

def validate_annotations(dataset_path, classes=None):
    """
    Validate YOLO annotations for quality and consistency
    
    Args:
        dataset_path (str): Path to dataset folder
        classes (list): List of class names
    """
    
    if classes is None:
        classes = ['hard_hat', 'safety_vest', 'safety_glasses', 'person']
    
    # Define class colors for visualization
    colors = [
        (255, 0, 0),    # Red for hard_hat
        (0, 255, 0),    # Green for safety_vest
        (0, 0, 255),    # Blue for safety_glasses
        (255, 255, 0),  # Yellow for person
    ]
    
    # Statistics
    stats = {
        'total_images': 0,
        'total_annotations': 0,
        'class_counts': defaultdict(int),
        'empty_images': 0,
        'issues': []
    }
    
    # Check train and validation sets
    for split in ['train', 'val']:
        images_dir = os.path.join(dataset_path, 'images', split)
        labels_dir = os.path.join(dataset_path, 'labels', split)
        
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            print(f"⚠️  {split} directory not found, skipping...")
            continue
        
        print(f"\n🔍 Validating {split} set...")
        
        # Get all image files
        image_files = [f for f in os.listdir(images_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for image_file in image_files:
            image_path = os.path.join(images_dir, image_file)
            label_file = Path(image_file).stem + '.txt'
            label_path = os.path.join(labels_dir, label_file)
            
            stats['total_images'] += 1
            
            # Read image
            img = cv2.imread(image_path)
            if img is None:
                stats['issues'].append(f"Could not read image: {image_path}")
                continue
            
            height, width = img.shape[:2]
            
            # Read annotations
            annotations = []
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        
                        try:
                            parts = line.split()
                            if len(parts) != 5:
                                stats['issues'].append(f"Invalid annotation format in {label_path}:{line_num}")
                                continue
                            
                            class_id = int(parts[0])
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            w = float(parts[3])
                            h = float(parts[4])
                            
                            # Validate coordinates
                            if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
                                stats['issues'].append(f"Invalid coordinates in {label_path}:{line_num}")
                                continue
                            
                            # Check if class_id is valid
                            if class_id >= len(classes):
                                stats['issues'].append(f"Invalid class_id {class_id} in {label_path}:{line_num}")
                                continue
                            
                            annotations.append((class_id, x_center, y_center, w, h))
                            stats['total_annotations'] += 1
                            stats['class_counts'][classes[class_id]] += 1
                            
                        except ValueError as e:
                            stats['issues'].append(f"Parse error in {label_path}:{line_num} - {e}")
                            continue
            else:
                stats['empty_images'] += 1
            
            # Validate annotation count
            if len(annotations) == 0:
                stats['issues'].append(f"No annotations found for {image_file}")
    
    # Print statistics
    print(f"\n📊 Dataset Statistics:")
    print(f"   Total images: {stats['total_images']}")
    print(f"   Total annotations: {stats['total_annotations']}")
    print(f"   Empty images: {stats['empty_images']}")
    print(f"   Issues found: {len(stats['issues'])}")
    
    print(f"\n📈 Class Distribution:")
    for class_name in classes:
        count = stats['class_counts'][class_name]
        percentage = (count / stats['total_annotations'] * 100) if stats['total_annotations'] > 0 else 0
        print(f"   {class_name}: {count} ({percentage:.1f}%)")
    
    if stats['issues']:
        print(f"\n⚠️  Issues Found:")
        for issue in stats['issues'][:10]:  # Show first 10 issues
            print(f"   - {issue}")
        if len(stats['issues']) > 10:
            print(f"   ... and {len(stats['issues']) - 10} more issues")
    
    # Recommendations
    print(f"\n💡 Recommendations:")
    if stats['empty_images'] > stats['total_images'] * 0.1:
        print(f"   ⚠️  High number of empty images ({stats['empty_images']}). Consider adding annotations.")
    
    if len(stats['issues']) > 0:
        print(f"   ⚠️  Found {len(stats['issues'])} issues. Please review and fix annotations.")
    
    min_annotations_per_class = 50
    for class_name in classes:
        count = stats['class_counts'][class_name]
        if count < min_annotations_per_class:
            print(f"   ⚠️  Low annotation count for {class_name} ({count}). Consider adding more examples.")
    
    if stats['total_annotations'] == 0:
        print(f"   ❌ No annotations found. Please annotate your images using LabelImg.")
    else:
        print(f"   ✅ Dataset validation complete!")

def main():
    parser = argparse.ArgumentParser(description='Validate YOLO annotations')
    parser.add_argument('dataset_path', help='Path to dataset folder')
    parser.add_argument('--classes', nargs='+', 
                       default=['hard_hat', 'safety_vest', 'safety_glasses', 'person'],
                       help='Class names (default: hard_hat safety_vest safety_glasses person)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.dataset_path):
        print(f"❌ Dataset path not found: {args.dataset_path}")
        return
    
    validate_annotations(args.dataset_path, args.classes)

if __name__ == "__main__":
    main() 