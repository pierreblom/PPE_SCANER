#!/usr/bin/env python3
"""
Phase 2: Complete Data Collection and Annotation Workflow
"""

import os
import sys
import subprocess
from pathlib import Path

def print_header():
    """Print workflow header"""
    print("🎯 Phase 2: Data Collection and Annotation Workflow")
    print("=" * 60)
    print("This workflow will guide you through:")
    print("1. Data collection and frame extraction")
    print("2. Dataset organization")
    print("3. Annotation with LabelImg")
    print("4. Validation and statistics")
    print("=" * 60)

def check_prerequisites():
    """Check if all prerequisites are met"""
    print("🔍 Checking prerequisites...")
    
    # Check if we're in the right directory
    if not os.path.exists('dataset'):
        print("❌ Dataset directory not found. Please run this script from the ppe_detector directory.")
        return False
    
    # Check if virtual environment is activated
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("❌ Virtual environment not detected. Please activate it first:")
        print("   source venv/bin/activate")
        return False
    
    # Check required packages
    required_packages = ['cv2', 'labelImg', 'matplotlib']
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'labelImg':
                import labelImg
            elif package == 'matplotlib':
                import matplotlib
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print(f"❌ Missing packages: {', '.join(missing_packages)}")
        print("Please install missing packages:")
        print("   pip install opencv-python labelImg matplotlib")
        return False
    
    print("✅ All prerequisites met!")
    return True

def step1_data_collection():
    """Step 1: Data collection guidance"""
    print("\n📹 Step 1: Data Collection")
    print("-" * 30)
    
    print("You need to collect data for your PPE detection system.")
    print("\n📋 Data Sources:")
    print("• Warehouse/construction site videos")
    print("• Safety training materials")
    print("• Stock photos of workers")
    print("• Real workplace footage")
    
    print("\n📊 Requirements:")
    print("• Clear visibility of workers")
    print("• Various lighting conditions")
    print("• Different angles and distances")
    print("• Both positive and negative examples")
    
    print("\n🔧 Frame Extraction:")
    print("Once you have videos, use extract_frames.py:")
    print("   python extract_frames.py your_video.mp4 --output raw_frames --interval 30")
    
    input("\nPress Enter when you have collected your data and extracted frames...")

def step2_organization():
    """Step 2: Dataset organization"""
    print("\n📁 Step 2: Dataset Organization")
    print("-" * 30)
    
    # Check if there are raw frames to organize
    raw_frames_dirs = ['raw_frames', 'frames', 'extracted_frames']
    found_frames = None
    
    for dir_name in raw_frames_dirs:
        if os.path.exists(dir_name):
            frame_count = len([f for f in os.listdir(dir_name) 
                             if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
            if frame_count > 0:
                found_frames = (dir_name, frame_count)
                break
    
    if found_frames:
        dir_name, frame_count = found_frames
        print(f"✅ Found {frame_count} frames in {dir_name}/")
        
        response = input(f"Organize frames from {dir_name}/ into train/val splits? (y/n): ").lower().strip()
        if response in ['y', 'yes']:
            print(f"Running organize_dataset.py...")
            try:
                subprocess.run(['python', 'organize_dataset.py', dir_name, '--output', 'dataset'], check=True)
                print("✅ Dataset organized successfully!")
            except subprocess.CalledProcessError:
                print("❌ Failed to organize dataset")
        else:
            print("Skipping organization step.")
    else:
        print("⚠️  No raw frames found. Please:")
        print("1. Extract frames from videos using extract_frames.py")
        print("2. Or copy images to a folder (e.g., raw_frames/)")
        print("3. Then run this workflow again")
        
        response = input("Continue without organizing? (y/n): ").lower().strip()
        if response not in ['y', 'yes']:
            return False
    
    return True

def step3_annotation():
    """Step 3: Annotation with LabelImg"""
    print("\n🏷️  Step 3: Annotation with LabelImg")
    print("-" * 30)
    
    # Check if there are images to annotate
    train_images = len([f for f in os.listdir('dataset/images/train') 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    val_images = len([f for f in os.listdir('dataset/images/val') 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    
    print(f"📊 Dataset status:")
    print(f"   Training images: {train_images}")
    print(f"   Validation images: {val_images}")
    
    if train_images == 0:
        print("❌ No training images found!")
        print("Please complete Step 2 first.")
        return False
    
    print("\n📋 Annotation Guidelines:")
    print("• Use class names: hard_hat, safety_vest, safety_glasses, person")
    print("• Draw tight bounding boxes around objects")
    print("• Be consistent with annotation style")
    print("• Aim for at least 50 annotations per class")
    
    print("\n🔧 LabelImg Configuration:")
    print("1. Set format to YOLO: View → Auto Save Mode")
    print("2. Set save directory to: dataset/labels/train/")
    print("3. Set image directory to: dataset/images/train/")
    
    response = input("\nStart LabelImg for annotation? (y/n): ").lower().strip()
    if response in ['y', 'yes']:
        try:
            print("🚀 Starting LabelImg...")
            subprocess.run(['labelimg'], check=True)
            print("✅ LabelImg closed")
        except subprocess.CalledProcessError:
            print("❌ Failed to start LabelImg")
        except FileNotFoundError:
            print("❌ LabelImg not found in PATH")
    
    return True

def step4_validation():
    """Step 4: Validation and statistics"""
    print("\n✅ Step 4: Validation and Statistics")
    print("-" * 30)
    
    # Check if there are annotations
    train_labels = len([f for f in os.listdir('dataset/labels/train') 
                       if f.endswith('.txt')])
    val_labels = len([f for f in os.listdir('dataset/labels/val') 
                     if f.endswith('.txt')])
    
    print(f"📊 Annotation status:")
    print(f"   Training labels: {train_labels}")
    print(f"   Validation labels: {val_labels}")
    
    if train_labels == 0:
        print("⚠️  No annotations found. Please complete Step 3 first.")
        return True
    
    response = input("\nValidate annotations and generate statistics? (y/n): ").lower().strip()
    if response in ['y', 'yes']:
        print("🔍 Validating annotations...")
        try:
            subprocess.run(['python', 'validate_annotations.py', 'dataset'], check=True)
        except subprocess.CalledProcessError:
            print("❌ Validation failed")
        
        print("\n📊 Generating statistics...")
        try:
            subprocess.run(['python', 'dataset_stats.py', 'dataset'], check=True)
        except subprocess.CalledProcessError:
            print("❌ Statistics generation failed")
    
    return True

def main():
    """Main workflow function"""
    print_header()
    
    # Check prerequisites
    if not check_prerequisites():
        return
    
    # Run workflow steps
    step1_data_collection()
    
    if not step2_organization():
        return
    
    if not step3_annotation():
        return
    
    step4_validation()
    
    print("\n🎉 Phase 2 Complete!")
    print("=" * 60)
    print("Next steps:")
    print("1. Review your annotations")
    print("2. Add more data if needed")
    print("3. Proceed to Phase 3: Model Training")
    print("\n💡 Tips:")
    print("• Use validate_annotations.py to check quality")
    print("• Use dataset_stats.py to monitor progress")
    print("• Aim for 500+ training images with good annotations")

if __name__ == "__main__":
    main() 