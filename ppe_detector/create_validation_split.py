#!/usr/bin/env python3
"""
Create validation split for PPE dataset
Splits training data into train/validation sets for proper model evaluation
"""

import os
import shutil
import random
from pathlib import Path
import argparse
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_validation_split(dataset_path, val_split=0.2, seed=42):
    """
    Create validation split from training data
    
    Args:
        dataset_path (str): Path to dataset directory
        val_split (float): Fraction of data to use for validation (0.0-1.0)
        seed (int): Random seed for reproducibility
    """
    dataset_path = Path(dataset_path)
    
    # Set random seed
    random.seed(seed)
    
    # Define paths
    train_images_path = dataset_path / 'images' / 'train'
    train_labels_path = dataset_path / 'labels' / 'train'
    val_images_path = dataset_path / 'images' / 'val'
    val_labels_path = dataset_path / 'labels' / 'val'
    
    # Create validation directories if they don't exist
    val_images_path.mkdir(parents=True, exist_ok=True)
    val_labels_path.mkdir(parents=True, exist_ok=True)
    
    # Get all training images
    train_images = list(train_images_path.glob('*.jpg')) + list(train_images_path.glob('*.jpeg')) + list(train_images_path.glob('*.png'))
    
    if not train_images:
        logger.error(f"No training images found in {train_images_path}")
        return False
        
    logger.info(f"Found {len(train_images)} training images")
    
    # Calculate number of validation samples
    num_val = int(len(train_images) * val_split)
    num_train = len(train_images) - num_val
    
    logger.info(f"Splitting into {num_train} training and {num_val} validation images")
    
    # Randomly select validation images
    val_images = random.sample(train_images, num_val)
    
    # Move images and corresponding labels to validation
    moved_count = 0
    for img_path in val_images:
        # Get corresponding label path
        label_path = train_labels_path / f"{img_path.stem}.txt"
        
        if label_path.exists():
            # Move image
            shutil.move(str(img_path), str(val_images_path / img_path.name))
            # Move label
            shutil.move(str(label_path), str(val_labels_path / label_path.name))
            moved_count += 1
        else:
            logger.warning(f"No label found for {img_path.name}")
    
    logger.info(f"✅ Successfully moved {moved_count} image-label pairs to validation set")
    
    # Verify final counts
    final_train_images = len(list(train_images_path.glob('*.jpg'))) + len(list(train_images_path.glob('*.jpeg'))) + len(list(train_images_path.glob('*.png')))
    final_val_images = len(list(val_images_path.glob('*.jpg'))) + len(list(val_images_path.glob('*.jpeg'))) + len(list(val_images_path.glob('*.png')))
    
    logger.info(f"Final counts:")
    logger.info(f"  Training images: {final_train_images}")
    logger.info(f"  Validation images: {final_val_images}")
    logger.info(f"  Total: {final_train_images + final_val_images}")
    
    return True

def main():
    parser = argparse.ArgumentParser(description='Create validation split for PPE dataset')
    parser.add_argument('--dataset-path', default='dataset', help='Path to dataset directory')
    parser.add_argument('--val-split', type=float, default=0.2, help='Fraction of data for validation (0.0-1.0)')
    parser.add_argument('--seed', type=int, default=42, help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    try:
        success = create_validation_split(
            dataset_path=args.dataset_path,
            val_split=args.val_split,
            seed=args.seed
        )
        
        if success:
            logger.info("🎉 Validation split created successfully!")
        else:
            logger.error("❌ Failed to create validation split")
            return 1
            
    except Exception as e:
        logger.error(f"❌ Error creating validation split: {e}")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main()) 