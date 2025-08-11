#!/usr/bin/env python3
"""
Validate the current trained PPE detection model
"""

import os
import sys
from pathlib import Path
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def find_latest_model():
    """Find the latest trained model"""
    runs_dir = Path(".")
    model_dirs = list(runs_dir.glob("ppe_detection_*"))
    
    if not model_dirs:
        logger.error("No training runs found")
        return None
    
    # Get the latest directory
    latest_dir = max(model_dirs, key=lambda x: x.stat().st_mtime)
    best_model_path = latest_dir / "train" / "weights" / "best.pt"
    
    if not best_model_path.exists():
        logger.error(f"Best model not found in {latest_dir}")
        return None
    
    return str(best_model_path)

def validate_model(model_path):
    """Validate the trained model"""
    try:
        from ultralytics import YOLO
        
        logger.info(f"🔍 Loading model: {model_path}")
        model = YOLO(model_path)
        
        logger.info("🎯 Running validation...")
        results = model.val()
        
        logger.info("✅ Validation completed!")
        logger.info(f"📊 Results:")
        logger.info(f"   mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A'):.3f}")
        logger.info(f"   mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A'):.3f}")
        logger.info(f"   Precision: {results.results_dict.get('metrics/precision(B)', 'N/A'):.3f}")
        logger.info(f"   Recall: {results.results_dict.get('metrics/recall(B)', 'N/A'):.3f}")
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Validation failed: {e}")
        return None

def test_inference(model_path):
    """Test inference on a few images"""
    try:
        from ultralytics import YOLO
        import cv2
        import numpy as np
        
        logger.info("🧪 Testing inference...")
        model = YOLO(model_path)
        
        # Test on a few validation images
        test_images = list(Path("dataset/images/val").glob("*.jpg"))[:3]
        
        for img_path in test_images:
            logger.info(f"Testing on: {img_path.name}")
            results = model(str(img_path))
            
            # Get predictions
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    logger.info(f"  Detected {len(boxes)} objects")
                    for box in boxes:
                        cls = int(box.cls[0])
                        conf = float(box.conf[0])
                        class_names = ['hard_hat', 'safety_vest', 'safety_glasses', 'person']
                        logger.info(f"    {class_names[cls]}: {conf:.3f}")
                else:
                    logger.info("  No objects detected")
        
        return True
        
    except Exception as e:
        logger.error(f"❌ Inference test failed: {e}")
        return False

def main():
    """Main validation function"""
    logger.info("🚀 Starting model validation...")
    
    # Find the latest model
    model_path = find_latest_model()
    if not model_path:
        logger.error("❌ No model found to validate")
        return 1
    
    logger.info(f"📦 Found model: {model_path}")
    
    # Validate the model
    results = validate_model(model_path)
    if not results:
        return 1
    
    # Test inference
    test_inference(model_path)
    
    logger.info("🎉 Model validation completed!")
    return 0

if __name__ == "__main__":
    exit(main()) 