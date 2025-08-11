#!/usr/bin/env python3
"""
Organize collected images into train/validation splits for YOLO training
"""

import os
import shutil
import random
from pathlib import Path
import argparse

def organize_dataset(input_folder, output_base="dataset", train_ratio=0.8, seed=42):
    """
    Organize images into train/validation splits
    
    Args:
        input_folder (str): Folder containing raw images
        output_base (str): Base folder for organized dataset
        train_ratio (float): Ratio of images for training (default: 0.8)
        seed (int): Random seed for reproducibility
    """
    
    # Set random seed for reproducibility
    random.seed(seed)
    
    # Create output directories
    train_images_dir = os.path.join(output_base, "images", "train")
    val_images_dir = os.path.join(output_base, "images", "val")
    train_labels_dir = os.path.join(output_base, "labels", "train")
    val_labels_dir = os.path.join(output_base, "labels", "val")
    
    for dir_path in [train_images_dir, val_images_dir, train_labels_dir, val_labels_dir]:
        os.makedirs(dir_path, exist_ok=True)
    
    # Get all image files
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    image_files = []
    
    for file in os.listdir(input_folder):
        if Path(file).suffix.lower() in image_extensions:
            image_files.append(file)
    
    if not image_files:
        print(f"❌ No image files found in {input_folder}")
        return
    
    print(f"📁 Found {len(image_files)} images in {input_folder}")
    
    # Shuffle and split
    random.shuffle(image_files)
    split_index = int(len(image_files) * train_ratio)
    train_files = image_files[:split_index]
    val_files = image_files[split_index:]
    
    print(f"📊 Split: {len(train_files)} training, {len(val_files)} validation")
    
    # Copy files to appropriate directories
    def copy_files(file_list, images_dir, labels_dir):
        for filename in file_list:
            # Copy image
            src_image = os.path.join(input_folder, filename)
            dst_image = os.path.join(images_dir, filename)
            shutil.copy2(src_image, dst_image)
            
            # Copy corresponding label file if it exists
            label_filename = Path(filename).stem + '.txt'
            src_label = os.path.join(input_folder, label_filename)
            if os.path.exists(src_label):
                dst_label = os.path.join(labels_dir, label_filename)
                shutil.copy2(src_label, dst_label)
    
    # Copy training files
    print("📁 Copying training files...")
    copy_files(train_files, train_images_dir, train_labels_dir)
    
    # Copy validation files
    print("📁 Copying validation files...")
    copy_files(val_files, val_images_dir, val_labels_dir)
    
    print(f"✅ Dataset organized successfully!")
    print(f"   Training images: {len(train_files)}")
    print(f"   Validation images: {len(val_files)}")
    print(f"   Output directory: {output_base}")

def main():
    parser = argparse.ArgumentParser(description='Organize dataset into train/validation splits')
    parser.add_argument('input_folder', help='Folder containing raw images')
    parser.add_argument('--output', '-o', default='dataset', help='Output base folder (default: dataset)')
    parser.add_argument('--train-ratio', '-r', type=float, default=0.8, 
                       help='Ratio of images for training (default: 0.8)')
    parser.add_argument('--seed', '-s', type=int, default=42, 
                       help='Random seed for reproducibility (default: 42)')
    
    args = parser.parse_args()
    
    # Check if input folder exists
    if not os.path.exists(args.input_folder):
        print(f"❌ Input folder not found: {args.input_folder}")
        return
    
    # Organize dataset
    organize_dataset(args.input_folder, args.output, args.train_ratio, args.seed)

if __name__ == "__main__":
    main() 