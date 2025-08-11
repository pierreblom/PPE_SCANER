#!/usr/bin/env python3
"""
Phase 3: Model Training Script for PPE Detection System
Trains YOLOv8 model on the integrated PPE dataset
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from datetime import datetime
import logging

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

try:
    from ultralytics import YOLO
    import torch
    import cv2
    import numpy as np
except ImportError as e:
    print(f"❌ Missing required packages: {e}")
    print("Please install requirements: pip install -r requirements.txt")
    sys.exit(1)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PPEModelTrainer:
    def __init__(self, config_path='data.yaml', model_size='n'):
        """
        Initialize PPE Model Trainer
        
        Args:
            config_path (str): Path to data.yaml configuration file
            model_size (str): YOLOv8 model size (n, s, m, l, x)
        """
        self.config_path = config_path
        self.model_size = model_size
        self.project_name = f"ppe_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.runs_dir = Path("runs")
        
        # Validate configuration
        self.validate_config()
        
        # Initialize model
        self.model = self.initialize_model()
        
    def validate_config(self):
        """Validate the data configuration"""
        logger.info("🔍 Validating configuration...")
        
        if not os.path.exists(self.config_path):
            raise FileNotFoundError(f"Configuration file not found: {self.config_path}")
            
        with open(self.config_path, 'r') as f:
            config = yaml.safe_load(f)
            
        # Check required fields
        required_fields = ['path', 'train', 'val', 'nc', 'names']
        for field in required_fields:
            if field not in config:
                raise ValueError(f"Missing required field in {self.config_path}: {field}")
                
        # Validate dataset paths
        dataset_path = Path(config['path'])
        train_path = dataset_path / config['train']
        val_path = dataset_path / config['val']
        
        if not train_path.exists():
            raise FileNotFoundError(f"Training images not found: {train_path}")
        if not val_path.exists():
            logger.warning(f"Validation images not found: {val_path}")
            
        logger.info(f"✅ Configuration validated")
        logger.info(f"   Dataset path: {dataset_path}")
        logger.info(f"   Classes: {config['nc']} ({', '.join(config['names'])})")
        logger.info(f"   Training images: {len(list(train_path.glob('*.jpg')))}")
        
    def initialize_model(self):
        """Initialize YOLOv8 model"""
        logger.info(f"🚀 Initializing YOLOv8{self.model_size} model...")
        
        # Check if we have a pre-trained model
        model_path = f"yolov8{self.model_size}.pt"
        if os.path.exists(model_path):
            logger.info(f"📦 Loading pre-trained model: {model_path}")
            model = YOLO(model_path)
        else:
            logger.info(f"📦 Loading YOLOv8{self.model_size} from ultralytics")
            model = YOLO(f"yolov8{self.model_size}.pt")
            
        return model
        
    def train(self, epochs=100, batch_size=16, imgsz=640, patience=20):
        """
        Train the PPE detection model
        
        Args:
            epochs (int): Number of training epochs
            batch_size (int): Batch size for training
            imgsz (int): Input image size
            patience (int): Early stopping patience
        """
        logger.info("🎯 Starting PPE detection model training...")
        
        # Check if CUDA is available
        import torch
        if torch.cuda.is_available():
            device = 'auto'
            workers = 8
            half = True
        else:
            device = 'cpu'
            workers = 4  # Reduce workers for CPU
            half = False  # Disable half precision for CPU
            logger.info("⚠️ CUDA not available, using CPU for training")
        
        # Training configuration
        train_args = {
            'data': self.config_path,
            'epochs': epochs,
            'batch': batch_size,
            'imgsz': imgsz,
            'patience': patience,
            'project': self.project_name,
            'name': 'train',
            'save': True,
            'save_period': 10,
            'cache': False,
            'device': device,
            'workers': workers,
            'pretrained': True,
            'optimizer': 'auto',
            'verbose': True,
            'seed': 42,
            'deterministic': True,
            'single_cls': False,
            'rect': False,
            'cos_lr': False,
            'close_mosaic': 10,
            'resume': False,
            'amp': True,
            'fraction': 1.0,
            'profile': False,
            'overlap_mask': True,
            'mask_ratio': 4,
            'dropout': 0.0,
            'val': True,
            'plots': True,
            'conf': 0.001,
            'iou': 0.6,
            'max_det': 300,
            'half': half,
            'dnn': False,
            'plots': True,
        }
        
        logger.info(f"📊 Training configuration:")
        logger.info(f"   Epochs: {epochs}")
        logger.info(f"   Batch size: {batch_size}")
        logger.info(f"   Image size: {imgsz}")
        logger.info(f"   Patience: {patience}")
        logger.info(f"   Project: {self.project_name}")
        
        try:
            # Start training
            results = self.model.train(**train_args)
            
            logger.info("✅ Training completed successfully!")
            return results
            
        except Exception as e:
            logger.error(f"❌ Training failed: {e}")
            raise
            
    def validate(self, model_path=None):
        """Validate the trained model"""
        logger.info("🔍 Validating model...")
        
        if model_path is None:
            # Find the best model from training
            best_model_path = self.runs_dir / self.project_name / 'train' / 'weights' / 'best.pt'
            if not best_model_path.exists():
                raise FileNotFoundError(f"Best model not found: {best_model_path}")
            model_path = str(best_model_path)
            
        # Load the trained model
        model = YOLO(model_path)
        
        # Run validation
        results = model.val()
        
        logger.info("✅ Validation completed!")
        return results
        
    def export_model(self, model_path=None, format='onnx'):
        """Export the trained model to different formats"""
        logger.info(f"📦 Exporting model to {format.upper()} format...")
        
        if model_path is None:
            best_model_path = self.runs_dir / self.project_name / 'train' / 'weights' / 'best.pt'
            if not best_model_path.exists():
                raise FileNotFoundError(f"Best model not found: {best_model_path}")
            model_path = str(best_model_path)
            
        model = YOLO(model_path)
        
        # Export model
        exported_path = model.export(format=format)
        
        logger.info(f"✅ Model exported to: {exported_path}")
        return exported_path
        
    def generate_training_report(self, results):
        """Generate a comprehensive training report"""
        logger.info("📋 Generating training report...")
        
        report = {
            'project_name': self.project_name,
            'training_date': datetime.now().isoformat(),
            'model_size': self.model_size,
            'configuration': {
                'config_path': self.config_path,
                'epochs': results.results_dict.get('epochs', 'N/A'),
                'batch_size': results.results_dict.get('batch_size', 'N/A'),
                'image_size': results.results_dict.get('imgsz', 'N/A'),
            },
            'performance_metrics': {
                'mAP50': results.results_dict.get('metrics/mAP50(B)', 'N/A'),
                'mAP50-95': results.results_dict.get('metrics/mAP50-95(B)', 'N/A'),
                'precision': results.results_dict.get('metrics/precision(B)', 'N/A'),
                'recall': results.results_dict.get('metrics/recall(B)', 'N/A'),
            },
            'training_time': results.results_dict.get('train/epoch', 'N/A'),
            'model_paths': {
                'best': str(self.runs_dir / self.project_name / 'train' / 'weights' / 'best.pt'),
                'last': str(self.runs_dir / self.project_name / 'train' / 'weights' / 'last.pt'),
            }
        }
        
        # Save report
        report_path = f"PHASE3_TRAINING_REPORT_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
            
        logger.info(f"✅ Training report saved to: {report_path}")
        return report

def main():
    """Main training function"""
    parser = argparse.ArgumentParser(description='Train PPE Detection Model')
    parser.add_argument('--config', default='data.yaml', help='Path to data.yaml')
    parser.add_argument('--model-size', default='n', choices=['n', 's', 'm', 'l', 'x'], 
                       help='YOLOv8 model size')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--img-size', type=int, default=640, help='Input image size')
    parser.add_argument('--patience', type=int, default=20, help='Early stopping patience')
    parser.add_argument('--validate-only', action='store_true', help='Only validate existing model')
    parser.add_argument('--export', action='store_true', help='Export model after training')
    
    args = parser.parse_args()
    
    try:
        # Initialize trainer
        trainer = PPEModelTrainer(
            config_path=args.config,
            model_size=args.model_size
        )
        
        if args.validate_only:
            # Only validate
            results = trainer.validate()
        else:
            # Train the model
            results = trainer.train(
                epochs=args.epochs,
                batch_size=args.batch_size,
                imgsz=args.img_size,
                patience=args.patience
            )
            
            # Validate the trained model
            trainer.validate()
            
            # Generate training report
            report = trainer.generate_training_report(results)
            
            # Export model if requested
            if args.export:
                trainer.export_model(format='onnx')
                
        logger.info("🎉 Phase 3 completed successfully!")
        
    except Exception as e:
        logger.error(f"❌ Phase 3 failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main() 