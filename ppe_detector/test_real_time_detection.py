#!/usr/bin/env python3
"""
Test script for real-time PPE detection system
Tests the system with sample images before live video
"""

import os
import sys
import cv2
import numpy as np
import logging
from pathlib import Path
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def test_with_sample_images():
    """Test the real-time detection system with sample images"""
    try:
        from real_time_detection import PPEDetector, find_latest_model
        
        # Find the model
        model_path = find_latest_model()
        if not model_path:
            logger.error("❌ No trained model found")
            return False
        
        logger.info(f"📦 Using model: {model_path}")
        
        # Initialize detector
        detector = PPEDetector(model_path, confidence_threshold=0.5)
        
        # Test with validation images
        val_images_dir = Path("dataset/images/val")
        if not val_images_dir.exists():
            logger.error("❌ Validation images directory not found")
            return False
        
        # Get a few sample images
        sample_images = list(val_images_dir.glob("*.jpg"))[:5]
        
        if not sample_images:
            logger.error("❌ No sample images found")
            return False
        
        logger.info(f"🧪 Testing with {len(sample_images)} sample images...")
        
        for i, img_path in enumerate(sample_images):
            logger.info(f"📸 Processing image {i+1}/{len(sample_images)}: {img_path.name}")
            
            # Load image
            frame = cv2.imread(str(img_path))
            if frame is None:
                logger.warning(f"⚠️ Could not load image: {img_path}")
                continue
            
            # Detect PPE
            detections = detector.detect_ppe(frame)
            
            # Analyze violations
            violations = detector.analyze_violations(detections)
            
            # Draw results
            annotated_frame = detector.draw_detections(frame, detections, violations)
            
            # Save result
            output_path = f"test_result_{i+1}_{img_path.stem}.jpg"
            cv2.imwrite(output_path, annotated_frame)
            
            # Log results
            detection_count = sum(len(dets) for dets in detections.values())
            logger.info(f"   Detections: {detection_count}")
            logger.info(f"   Status: {violations['status']}")
            if violations['missing_ppe']:
                logger.info(f"   Missing PPE: {violations['missing_ppe']}")
            if violations['warnings']:
                logger.info(f"   Warnings: {violations['warnings']}")
            logger.info(f"   Saved: {output_path}")
        
        logger.info("✅ Sample image testing completed!")
        return True
        
    except Exception as e:
        logger.error(f"❌ Sample image testing failed: {e}")
        return False

def test_video_file(video_path: str):
    """Test with a video file if available"""
    if not os.path.exists(video_path):
        logger.warning(f"⚠️ Video file not found: {video_path}")
        return False
    
    try:
        from real_time_detection import PPEDetector, find_latest_model
        
        # Find the model
        model_path = find_latest_model()
        if not model_path:
            logger.error("❌ No trained model found")
            return False
        
        logger.info(f"📦 Using model: {model_path}")
        
        # Initialize detector
        detector = PPEDetector(model_path, confidence_threshold=0.5)
        
        # Process video
        output_path = f"test_video_output_{Path(video_path).stem}.mp4"
        detector.process_video_stream(video_path, output_path)
        
        logger.info(f"✅ Video testing completed! Output: {output_path}")
        return True
        
    except Exception as e:
        logger.error(f"❌ Video testing failed: {e}")
        return False

def main():
    """Main test function"""
    parser = argparse.ArgumentParser(description="Test Real-time PPE Detection System")
    parser.add_argument("--video", type=str, default=None,
                       help="Test with video file (optional)")
    
    args = parser.parse_args()
    
    logger.info("🧪 Starting real-time detection system tests...")
    
    # Test with sample images
    success = test_with_sample_images()
    
    # Test with video if provided
    if args.video:
        logger.info("🎥 Testing with video file...")
        video_success = test_video_file(args.video)
        success = success and video_success
    
    if success:
        logger.info("🎉 All tests passed! Real-time detection system is ready.")
        logger.info("🚀 You can now run: python real_time_detection.py")
        return 0
    else:
        logger.error("❌ Some tests failed. Please check the logs.")
        return 1

if __name__ == "__main__":
    exit(main()) 