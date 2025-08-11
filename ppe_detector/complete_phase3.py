#!/usr/bin/env python3
"""
Phase 3: Complete Model Training Workflow
Handles the entire training process for the PPE detection system
"""

import os
import sys
import json
import time
from pathlib import Path
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('phase3_workflow.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def check_prerequisites():
    """Check if all prerequisites are met for Phase 3"""
    logger.info("🔍 Checking Phase 3 prerequisites...")
    
    # Check if we're in the right directory
    if not os.path.exists('data.yaml'):
        logger.error("❌ data.yaml not found. Please run this script from the ppe_detector directory.")
        return False
    
    # Check if dataset exists
    if not os.path.exists('dataset'):
        logger.error("❌ dataset directory not found. Please complete Phase 2 first.")
        return False
    
    # Check if training images exist
    train_images_path = Path('dataset/images/train')
    if not train_images_path.exists() or len(list(train_images_path.glob('*.jpg'))) == 0:
        logger.error("❌ No training images found. Please complete Phase 2 first.")
        return False
    
    # Check if YOLOv8 model exists
    if not os.path.exists('yolov8n.pt'):
        logger.warning("⚠️ yolov8n.pt not found. Will download during training.")
    
    logger.info("✅ Prerequisites check passed!")
    return True

def create_validation_split():
    """Create validation split from training data"""
    logger.info("📊 Creating validation split...")
    
    try:
        # Import the validation split function
        from create_validation_split import create_validation_split
        
        success = create_validation_split(
            dataset_path='dataset',
            val_split=0.2,
            seed=42
        )
        
        if success:
            logger.info("✅ Validation split created successfully!")
            return True
        else:
            logger.error("❌ Failed to create validation split")
            return False
            
    except Exception as e:
        logger.error(f"❌ Error creating validation split: {e}")
        return False

def train_model():
    """Train the PPE detection model"""
    logger.info("🎯 Starting model training...")
    
    try:
        # Import the training function
        from train_model import PPEModelTrainer
        
        # Initialize trainer
        trainer = PPEModelTrainer(
            config_path='data.yaml',
            model_size='n'  # Start with nano model for faster training
        )
        
        # Train the model
        results = trainer.train(
            epochs=50,  # Reduced epochs for initial training
            batch_size=16,
            imgsz=640,
            patience=15
        )
        
        # Validate the trained model
        trainer.validate()
        
        # Generate training report
        report = trainer.generate_training_report(results)
        
        logger.info("✅ Model training completed successfully!")
        return True, report
        
    except Exception as e:
        logger.error(f"❌ Error during training: {e}")
        return False, None

def generate_phase3_report(training_report):
    """Generate comprehensive Phase 3 completion report"""
    logger.info("📋 Generating Phase 3 completion report...")
    
    report = {
        'phase': 3,
        'status': 'COMPLETED',
        'completion_date': datetime.now().isoformat(),
        'workflow_steps': [
            'Prerequisites check',
            'Validation split creation',
            'Model training',
            'Model validation',
            'Report generation'
        ],
        'training_report': training_report,
        'model_info': {
            'model_size': 'nano (yolov8n)',
            'input_size': 640,
            'classes': ['hard_hat', 'safety_vest', 'safety_glasses', 'person'],
            'dataset_split': {
                'train': '80%',
                'val': '20%',
                'test': 'separate test set'
            }
        },
        'next_steps': [
            'Phase 4: Real-time detection implementation',
            'Model performance evaluation',
            'Deployment preparation'
        ]
    }
    
    # Save report
    report_path = f"PHASE3_COMPLETION_REPORT_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    logger.info(f"✅ Phase 3 completion report saved to: {report_path}")
    return report

def main():
    """Main Phase 3 workflow"""
    logger.info("🚀 Starting Phase 3: Model Training Workflow")
    logger.info("=" * 60)
    
    start_time = time.time()
    
    try:
        # Step 1: Check prerequisites
        if not check_prerequisites():
            logger.error("❌ Prerequisites check failed. Exiting.")
            return 1
        
        # Step 2: Create validation split
        if not create_validation_split():
            logger.error("❌ Validation split creation failed. Exiting.")
            return 1
        
        # Step 3: Train model
        training_success, training_report = train_model()
        if not training_success:
            logger.error("❌ Model training failed. Exiting.")
            return 1
        
        # Step 4: Generate completion report
        phase3_report = generate_phase3_report(training_report)
        
        # Calculate total time
        total_time = time.time() - start_time
        
        logger.info("=" * 60)
        logger.info("🎉 Phase 3 completed successfully!")
        logger.info(f"⏱️ Total time: {total_time:.2f} seconds")
        logger.info("📁 Check the following files:")
        logger.info("   - runs/ppe_detection_*/train/weights/best.pt (best model)")
        logger.info("   - runs/ppe_detection_*/train/weights/last.pt (last model)")
        logger.info("   - PHASE3_COMPLETION_REPORT_*.json (completion report)")
        logger.info("   - training.log (training logs)")
        logger.info("   - phase3_workflow.log (workflow logs)")
        
        return 0
        
    except Exception as e:
        logger.error(f"❌ Phase 3 workflow failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main()) 