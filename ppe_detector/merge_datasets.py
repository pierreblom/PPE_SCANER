#!/usr/bin/env python3
"""
Merge additional PPE datasets (v1 and v2) with current dataset
Maps classes appropriately and creates an enhanced training dataset
"""

import os
import shutil
import logging
from pathlib import Path
from typing import Dict, List
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# Class mapping from external datasets to our format
CLASS_MAPPINGS = {
    'v1': {
        'Boots': None,  # Not used in our model
        'Helmet': 'hard_hat',
        'Person': 'person', 
        'Vest': 'safety_vest'
    },
    'v2': {
        'Boots': None,  # Not used
        'Ear-protection': None,  # Not used
        'Glass': 'safety_glasses',  # This will help fix safety_glasses recall!
        'Glove': None,  # Not used
        'Helmet': 'hard_hat',
        'Mask': None,  # Not used  
        'Person': 'person',
        'Vest': 'safety_vest'
    }
}

# Our target classes
TARGET_CLASSES = ['hard_hat', 'safety_vest', 'safety_glasses', 'person']

def convert_label_file(input_file: Path, output_file: Path, class_mapping: Dict[str, str], 
                       source_classes: List[str]) -> bool:
    """Convert a label file with class mapping"""
    try:
        with open(input_file, 'r') as f:
            lines = f.readlines()
        
        converted_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
                
            old_class_id = int(parts[0])
            if old_class_id >= len(source_classes):
                continue
                
            old_class_name = source_classes[old_class_id]
            new_class_name = class_mapping.get(old_class_name)
            
            # Skip classes we don't use
            if new_class_name is None:
                continue
                
            # Get new class ID
            new_class_id = TARGET_CLASSES.index(new_class_name)
            
            # Keep the bounding box coordinates
            converted_line = f"{new_class_id} {' '.join(parts[1:])}\n"
            converted_lines.append(converted_line)
        
        # Only write if we have valid annotations
        if converted_lines:
            output_file.parent.mkdir(parents=True, exist_ok=True)
            with open(output_file, 'w') as f:
                f.writelines(converted_lines)
            return True
        return False
        
    except Exception as e:
        logger.warning(f"Failed to convert {input_file}: {e}")
        return False

def merge_dataset(source_dir: Path, target_dir: Path, dataset_version: str, 
                  class_mapping: Dict[str, str], source_classes: List[str]):
    """Merge a dataset into our target directory structure"""
    
    logger.info(f"🔄 Merging {dataset_version} dataset from {source_dir}")
    
    splits = ['train', 'valid', 'test']
    target_splits = {'train': 'train', 'valid': 'val', 'test': 'test'}
    
    stats = {'images': 0, 'labels': 0, 'skipped': 0}
    
    for split in splits:
        source_img_dir = source_dir / split / 'images'
        source_lbl_dir = source_dir / split / 'labels'
        
        target_split = target_splits[split]
        target_img_dir = target_dir / 'images' / target_split
        target_lbl_dir = target_dir / 'labels' / target_split
        
        if not source_img_dir.exists():
            logger.warning(f"Source directory not found: {source_img_dir}")
            continue
            
        # Create target directories
        target_img_dir.mkdir(parents=True, exist_ok=True)
        target_lbl_dir.mkdir(parents=True, exist_ok=True)
        
        # Process images and labels
        for img_file in source_img_dir.glob('*.jpg'):
            label_file = source_lbl_dir / f"{img_file.stem}.txt"
            
            if not label_file.exists():
                logger.warning(f"Label not found for {img_file.name}")
                stats['skipped'] += 1
                continue
            
            # Create unique filename with dataset version prefix
            new_name = f"{dataset_version}_{img_file.name}"
            target_img_file = target_img_dir / new_name
            target_lbl_file = target_lbl_dir / f"{dataset_version}_{img_file.stem}.txt"
            
            # Convert and save label
            if convert_label_file(label_file, target_lbl_file, class_mapping, source_classes):
                # Copy image
                shutil.copy2(img_file, target_img_file)
                stats['images'] += 1
                stats['labels'] += 1
            else:
                stats['skipped'] += 1
    
    logger.info(f"✅ {dataset_version}: {stats['images']} images, {stats['labels']} labels, {stats['skipped']} skipped")
    return stats

def create_enhanced_data_yaml(output_dir: Path):
    """Create data.yaml for the enhanced dataset"""
    data_yaml_content = f"""# Enhanced PPE Dataset (merged from multiple sources)
names:
- hard_hat
- safety_vest  
- safety_glasses
- person
nc: 4
path: {output_dir.absolute()}
test: images/test
train: images/train
val: images/val
"""
    
    with open(output_dir / 'data.yaml', 'w') as f:
        f.write(data_yaml_content)
    
    logger.info(f"📝 Created enhanced data.yaml")

def main():
    parser = argparse.ArgumentParser(description="Merge PPE datasets")
    parser.add_argument("--output", type=str, default="dataset_enhanced", 
                       help="Output directory for merged dataset")
    parser.add_argument("--v1_path", type=str, default="/Users/pierre/Downloads/PPE.v1i.yolov8 2",
                       help="Path to v1 dataset")
    parser.add_argument("--v2_path", type=str, default="/Users/pierre/Downloads/PPE.v2i.yolov8", 
                       help="Path to v2 dataset")
    parser.add_argument("--include_current", action="store_true", default=True,
                       help="Include current dataset in merge")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)
    
    logger.info("🚀 Starting dataset merge...")
    
    total_stats = {'images': 0, 'labels': 0, 'skipped': 0}
    
    # Copy current dataset if requested
    if args.include_current:
        logger.info("📂 Copying current dataset...")
        current_dataset = Path("dataset")
        if current_dataset.exists():
            shutil.copytree(current_dataset, output_dir, dirs_exist_ok=True)
            
            # Count current files
            for split in ['train', 'val', 'test']:
                img_count = len(list((output_dir / 'images' / split).glob('*.jpg')))
                total_stats['images'] += img_count
                total_stats['labels'] += img_count
            
            logger.info(f"✅ Current dataset copied: {total_stats['images']} images")
    
    # Merge v1 dataset  
    v1_path = Path(args.v1_path)
    if v1_path.exists():
        v1_classes = ['Boots', 'Helmet', 'Person', 'Vest']
        v1_stats = merge_dataset(v1_path, output_dir, 'v1', CLASS_MAPPINGS['v1'], v1_classes)
        for key in total_stats:
            total_stats[key] += v1_stats[key]
    else:
        logger.warning(f"V1 dataset not found: {v1_path}")
    
    # Merge v2 dataset
    v2_path = Path(args.v2_path) 
    if v2_path.exists():
        v2_classes = ['Boots', 'Ear-protection', 'Glass', 'Glove', 'Helmet', 'Mask', 'Person', 'Vest']
        v2_stats = merge_dataset(v2_path, output_dir, 'v2', CLASS_MAPPINGS['v2'], v2_classes)
        for key in total_stats:
            total_stats[key] += v2_stats[key]
    else:
        logger.warning(f"V2 dataset not found: {v2_path}")
    
    # Create enhanced data.yaml
    create_enhanced_data_yaml(output_dir)
    
    logger.info("🎉 Dataset merge completed!")
    logger.info(f"📊 Final totals: {total_stats['images']} images, {total_stats['labels']} labels, {total_stats['skipped']} skipped")
    
    # Print split breakdown
    for split in ['train', 'val', 'test']:
        split_count = len(list((output_dir / 'images' / split).glob('*.jpg')))
        logger.info(f"   {split}: {split_count} images")
    
    return 0

if __name__ == "__main__":
    exit(main())