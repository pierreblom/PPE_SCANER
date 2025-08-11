#!/usr/bin/env python3
"""
Quick start script for PPE annotation process
"""

import os
import subprocess
import sys
from pathlib import Path

def check_environment():
    """Check if the environment is properly set up"""
    print("🔍 Checking environment...")
    
    # Check if we're in the right directory
    if not os.path.exists('dataset'):
        print("❌ Dataset directory not found. Please run this script from the ppe_detector directory.")
        return False
    
    # Check if virtual environment is activated
    if not hasattr(sys, 'real_prefix') and not (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix):
        print("⚠️  Virtual environment not detected. Please activate it first:")
        print("   source venv/bin/activate")
        return False
    
    # Check if LabelImg is available
    try:
        import labelImg
        print("✅ LabelImg is available")
    except ImportError:
        print("❌ LabelImg not found. Please install it:")
        print("   pip install labelImg")
        return False
    
    return True

def setup_annotation_directories():
    """Set up directories for annotation"""
    print("📁 Setting up annotation directories...")
    
    # Create directories if they don't exist
    dirs = [
        'dataset/images/train',
        'dataset/images/val',
        'dataset/labels/train',
        'dataset/labels/val'
    ]
    
    for dir_path in dirs:
        os.makedirs(dir_path, exist_ok=True)
        print(f"   ✅ {dir_path}")
    
    return True

def start_labelimg():
    """Start LabelImg with proper configuration"""
    print("🚀 Starting LabelImg...")
    print("\n📋 LabelImg Configuration:")
    print("1. Set format to YOLO: View → Auto Save Mode")
    print("2. Set save directory to: dataset/labels/train/")
    print("3. Set image directory to: dataset/images/train/")
    print("4. Use these class names:")
    print("   - hard_hat")
    print("   - safety_vest")
    print("   - safety_glasses")
    print("   - person")
    print("\n💡 Tips:")
    print("- Press 'W' to create a box")
    print("- Press 'D' to go to next image")
    print("- Press 'A' to go to previous image")
    print("- Press 'Ctrl+S' to save")
    
    try:
        # Start LabelImg
        subprocess.run(['labelimg'], check=True)
    except subprocess.CalledProcessError:
        print("❌ Failed to start LabelImg")
        return False
    except FileNotFoundError:
        print("❌ LabelImg not found in PATH")
        return False
    
    return True

def main():
    print("🎯 PPE Annotation Quick Start")
    print("=" * 40)
    
    # Check environment
    if not check_environment():
        return
    
    # Setup directories
    if not setup_annotation_directories():
        return
    
    # Check if there are images to annotate
    train_images = len([f for f in os.listdir('dataset/images/train') 
                       if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    val_images = len([f for f in os.listdir('dataset/images/val') 
                     if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))])
    
    print(f"\n📊 Current dataset status:")
    print(f"   Training images: {train_images}")
    print(f"   Validation images: {val_images}")
    
    if train_images == 0:
        print("\n⚠️  No training images found!")
        print("Please add images to dataset/images/train/ before starting annotation.")
        print("\nYou can:")
        print("1. Use extract_frames.py to extract frames from videos")
        print("2. Copy existing images to the dataset directory")
        print("3. Use organize_dataset.py to organize your data")
        return
    
    # Ask user if they want to start annotation
    response = input(f"\n🚀 Start LabelImg for annotation? (y/n): ").lower().strip()
    if response in ['y', 'yes']:
        start_labelimg()
    else:
        print("👋 Annotation cancelled. You can run this script again when ready.")

if __name__ == "__main__":
    main() 