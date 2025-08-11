#!/usr/bin/env python3
"""
Enhanced PPE Detection Model Training
Uses optimized hyperparameters and larger model for better accuracy and recall
"""

import os
import sys
import logging
from pathlib import Path
from datetime import datetime
import yaml
import argparse

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def create_enhanced_training_config(data_path: str, model_size: str = 'yolov8s') -> dict:
    """Create optimized training configuration for better recall"""
    
    # Enhanced hyperparameters optimized for recall
    config = {
        # Model and data
        'model': f'{model_size}.pt',  # Using larger model (s instead of n)
        'data': data_path,
        
        # Training settings - optimized for recall
        'epochs': 100,  # More epochs for better convergence
        'patience': 20,  # Early stopping patience
        'batch': 16,    # Batch size (adjust based on GPU memory)
        'imgsz': 640,   # Image size
        
        # Learning rate schedule - lower for stability
        'lr0': 0.001,    # Initial learning rate (lower than default 0.01)
        'lrf': 0.1,      # Final OneCycleLR learning rate (lr0 * lrf)
        'momentum': 0.937,
        'weight_decay': 0.0005,
        
        # Augmentation - enhanced for better generalization
        'hsv_h': 0.015,     # Hue augmentation
        'hsv_s': 0.7,       # Saturation augmentation  
        'hsv_v': 0.4,       # Value augmentation
        'degrees': 10.0,    # Rotation degrees
        'translate': 0.2,   # Translation fraction
        'scale': 0.9,       # Scale fraction
        'shear': 2.0,       # Shear degrees
        'perspective': 0.0, # Perspective transformation
        'flipud': 0.5,      # Vertical flip probability
        'fliplr': 0.5,      # Horizontal flip probability
        'mosaic': 1.0,      # Mosaic augmentation probability
        'mixup': 0.1,       # Mixup augmentation probability
        'copy_paste': 0.1,  # Copy-paste augmentation probability
        
        # Loss function weights - tuned for better recall
        'box': 7.5,         # Box loss weight
        'cls': 0.5,         # Classification loss weight  
        'dfl': 1.5,         # DFL loss weight
        
        # Confidence and NMS settings - lower thresholds for higher recall
        'conf': 0.001,      # Object confidence threshold (very low for training)
        'iou': 0.6,         # IoU threshold for NMS
        
        # Validation settings
        'val': True,        # Validate during training
        'save': True,       # Save checkpoints
        'save_period': 10,  # Save checkpoint every N epochs
        'plots': True,      # Generate training plots
        'device': '',       # Auto-select device
        'workers': 4,       # Number of worker threads
        'project': 'ppe_detection_enhanced',
        'name': f'train_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
        'exist_ok': False,  # Overwrite existing project/name
        'pretrained': True, # Use pretrained weights
        'optimizer': 'AdamW', # Use AdamW optimizer for better convergence
        'verbose': True,    # Verbose output
        'seed': 42,         # Random seed for reproducibility
        'deterministic': True, # Use deterministic algorithms
        'single_cls': False,   # Train as multi-class
        'rect': False,         # Rectangular training
        'cos_lr': True,        # Use cosine learning rate scheduler
        'close_mosaic': 10,    # Close mosaic augmentation in last N epochs
        'resume': False,       # Resume training
        'amp': True,           # Automatic Mixed Precision training
        'fraction': 1.0,       # Dataset fraction to train on
        'profile': False,      # Profile ONNX and TensorRT speeds
        'freeze': None,        # Freeze layers: backbone of first 3 layers
        'multi_scale': False,  # Multi-scale training
        'overlap_mask': True,  # Overlap masks
        'mask_ratio': 4,       # Mask downsample ratio
        'dropout': 0.0,        # Use dropout regularization
        'val_split': 0.2,      # Validation split fraction (not used when val dataset exists)
    }
    
    return config

def train_enhanced_model(data_path: str, model_size: str = 'yolov8s', custom_config: dict = None):
    """Train enhanced PPE detection model"""
    
    try:
        from ultralytics import YOLO
        
        logger.info(f"🚀 Starting enhanced PPE detection training with {model_size}")
        logger.info(f"📊 Dataset: {data_path}")
        
        # Create training configuration
        config = create_enhanced_training_config(data_path, model_size)
        if custom_config:
            config.update(custom_config)
        
        # Log key training parameters
        logger.info("🔧 Training Configuration:")
        logger.info(f"   Model: {config['model']}")
        logger.info(f"   Epochs: {config['epochs']}")
        logger.info(f"   Batch size: {config['batch']}")
        logger.info(f"   Learning rate: {config['lr0']} → {config['lr0'] * config['lrf']}")
        logger.info(f"   Image size: {config['imgsz']}")
        logger.info(f"   Optimizer: {config['optimizer']}")
        
        # Initialize model
        model = YOLO(config['model'])
        
        # Start training with enhanced configuration
        logger.info("🎯 Starting training...")
        results = model.train(**config)
        
        logger.info("✅ Training completed successfully!")
        logger.info(f"📁 Results saved to: {results.save_dir}")
        
        # Log final metrics
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
            logger.info("📈 Final Metrics:")
            logger.info(f"   mAP50: {metrics.get('metrics/mAP50(B)', 'N/A'):.3f}")
            logger.info(f"   mAP50-95: {metrics.get('metrics/mAP50-95(B)', 'N/A'):.3f}")
            logger.info(f"   Precision: {metrics.get('metrics/precision(B)', 'N/A'):.3f}")
            logger.info(f"   Recall: {metrics.get('metrics/recall(B)', 'N/A'):.3f}")
        
        return results
        
    except Exception as e:
        logger.error(f"❌ Training failed: {e}")
        raise

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description="Enhanced PPE Detection Training")
    parser.add_argument("--data", type=str, default="dataset_enhanced/data.yaml",
                       help="Path to dataset YAML file")
    parser.add_argument("--model", type=str, default="yolov8s", 
                       choices=['yolov8n', 'yolov8s', 'yolov8m', 'yolov8l', 'yolov8x'],
                       help="Model size to use")
    parser.add_argument("--epochs", type=int, default=100,
                       help="Number of training epochs")
    parser.add_argument("--batch", type=int, default=16,
                       help="Batch size") 
    parser.add_argument("--lr", type=float, default=0.001,
                       help="Initial learning rate")
    
    args = parser.parse_args()
    
    # Verify dataset exists
    data_path = Path(args.data)
    if not data_path.exists():
        logger.error(f"❌ Dataset file not found: {data_path}")
        return 1
    
    # Custom configuration from args
    custom_config = {
        'epochs': args.epochs,
        'batch': args.batch,
        'lr0': args.lr
    }
    
    try:
        results = train_enhanced_model(str(data_path), args.model, custom_config)
        logger.info("🎉 Enhanced training completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"❌ Enhanced training failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main())