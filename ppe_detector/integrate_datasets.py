#!/usr/bin/env python3
"""
Dataset Integration Script for PPE Detection System

This script integrates the two PPE datasets (v1 and v2) into the main project structure,
merging them and organizing the data for training.
"""

import os
import shutil
import yaml
from pathlib import Path
import argparse
from typing import Dict, List, Tuple
import json

class DatasetIntegrator:
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        self.dataset_dir = self.project_root / "dataset"
        self.stats_dir = self.project_root / "stats"
        
        # Create directories
        self.dataset_dir.mkdir(exist_ok=True)
        self.stats_dir.mkdir(exist_ok=True)
        
        # Dataset paths
        self.v1_path = Path("/Users/pierre/Downloads/PPE.v1i.yolov8 2")
        self.v2_path = Path("/Users/pierre/Downloads/PPE.v2i.yolov8")
        
        # Class mapping
        self.class_mapping = {
            'Boots': 'safety_boots',
            'Ear-protection': 'ear_protection', 
            'Glass': 'safety_glasses',
            'Glove': 'safety_gloves',
            'Helmet': 'hard_hat',
            'Mask': 'respiratory_mask',
            'Person': 'person',
            'Vest': 'safety_vest'
        }
        
        # Final class list for our system
        self.final_classes = ['hard_hat', 'safety_vest', 'safety_glasses', 'person']
        
    def load_dataset_info(self, dataset_path: Path) -> Dict:
        """Load dataset configuration from data.yaml"""
        yaml_path = dataset_path / "data.yaml"
        if yaml_path.exists():
            with open(yaml_path, 'r') as f:
                return yaml.safe_load(f)
        return {}
    
    def copy_and_rename_files(self, src_dir: Path, dst_dir: Path, 
                            split_name: str, dataset_name: str) -> Tuple[int, int]:
        """Copy files from source to destination with proper naming"""
        src_images = src_dir / "images"
        src_labels = src_dir / "labels"
        
        dst_images = dst_dir / "images" / split_name
        dst_labels = dst_dir / "labels" / split_name
        
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)
        
        copied_images = 0
        copied_labels = 0
        
        if src_images.exists():
            for img_file in src_images.glob("*.jpg"):
                new_name = f"{dataset_name}_{img_file.name}"
                shutil.copy2(img_file, dst_images / new_name)
                copied_images += 1
                
                # Copy corresponding label file
                label_file = src_labels / f"{img_file.stem}.txt"
                if label_file.exists():
                    shutil.copy2(label_file, dst_labels / f"{dataset_name}_{img_file.stem}.txt")
                    copied_labels += 1
        
        return copied_images, copied_labels
    
    def convert_labels(self, dataset_info: Dict, dataset_name: str):
        """Convert label files to use our class mapping"""
        labels_dir = self.dataset_dir / "labels"
        
        for split in ['train', 'val', 'test']:
            split_labels_dir = labels_dir / split
            if not split_labels_dir.exists():
                continue
                
            # Get class mapping for this dataset
            original_classes = dataset_info.get('names', [])
            
            for label_file in split_labels_dir.glob(f"{dataset_name}_*.txt"):
                self.convert_single_label_file(label_file, original_classes)
    
    def convert_single_label_file(self, label_file: Path, original_classes: List[str]):
        """Convert a single label file to use our class mapping"""
        try:
            with open(label_file, 'r') as f:
                lines = f.readlines()
            
            converted_lines = []
            for line in lines:
                parts = line.strip().split()
                if len(parts) >= 5:
                    class_idx = int(parts[0])
                    if class_idx < len(original_classes):
                        original_class = original_classes[class_idx]
                        new_class = self.class_mapping.get(original_class)
                        
                        if new_class in self.final_classes:
                            new_class_idx = self.final_classes.index(new_class)
                            parts[0] = str(new_class_idx)
                            converted_lines.append(' '.join(parts) + '\n')
            
            with open(label_file, 'w') as f:
                f.writelines(converted_lines)
                
        except Exception as e:
            print(f"Error converting {label_file}: {e}")
    
    def create_final_data_yaml(self):
        """Create the final data.yaml configuration"""
        data_config = {
            'path': str(self.dataset_dir.absolute()),
            'train': 'images/train',
            'val': 'images/val',
            'test': 'images/test',
            'nc': len(self.final_classes),
            'names': self.final_classes
        }
        
        yaml_path = self.project_root / "data.yaml"
        with open(yaml_path, 'w') as f:
            yaml.dump(data_config, f, default_flow_style=False)
        
        print(f"Created final data.yaml with {len(self.final_classes)} classes")
    
    def generate_integration_stats(self, stats: Dict):
        """Generate integration statistics"""
        stats_file = self.stats_dir / "integration_stats.json"
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"Integration statistics saved to {stats_file}")
    
    def integrate_datasets(self):
        """Main integration function"""
        print("🚀 Starting dataset integration...")
        
        # Load dataset information
        v1_info = self.load_dataset_info(self.v1_path)
        v2_info = self.load_dataset_info(self.v2_path)
        
        print(f"📊 Dataset v1: {len(v1_info.get('names', []))} classes")
        print(f"📊 Dataset v2: {len(v2_info.get('names', []))} classes")
        
        # Integration statistics
        integration_stats = {
            'datasets_processed': ['v1', 'v2'],
            'original_classes': {
                'v1': v1_info.get('names', []),
                'v2': v2_info.get('names', [])
            },
            'final_classes': self.final_classes,
            'class_mapping': self.class_mapping,
            'files_copied': {}
        }
        
        # Copy files from both datasets
        for dataset_name, dataset_path, dataset_info in [
            ('v1', self.v1_path, v1_info),
            ('v2', self.v2_path, v2_info)
        ]:
            print(f"\n📁 Processing {dataset_name}...")
            
            for split in ['train', 'val', 'test']:
                split_path = dataset_path / split
                if split_path.exists():
                    images_copied, labels_copied = self.copy_and_rename_files(
                        split_path, self.dataset_dir, split, dataset_name
                    )
                    
                    if split not in integration_stats['files_copied']:
                        integration_stats['files_copied'][split] = {}
                    
                    integration_stats['files_copied'][split][dataset_name] = {
                        'images': images_copied,
                        'labels': labels_copied
                    }
                    
                    print(f"  {split}: {images_copied} images, {labels_copied} labels")
        
        # Convert labels to use our class mapping
        print("\n🔄 Converting labels...")
        self.convert_labels(v1_info, 'v1')
        self.convert_labels(v2_info, 'v2')
        
        # Create final data.yaml
        print("\n📝 Creating final configuration...")
        self.create_final_data_yaml()
        
        # Generate statistics
        self.generate_integration_stats(integration_stats)
        
        print("\n✅ Dataset integration complete!")
        print(f"📁 Integrated dataset location: {self.dataset_dir}")
        print(f"📊 Final classes: {', '.join(self.final_classes)}")
        
        return integration_stats

def main():
    parser = argparse.ArgumentParser(description="Integrate PPE datasets")
    parser.add_argument("--project-root", default=".", 
                       help="Path to project root directory")
    
    args = parser.parse_args()
    
    integrator = DatasetIntegrator(args.project_root)
    stats = integrator.integrate_datasets()
    
    print("\n🎯 Next Steps:")
    print("1. Run: python validate_annotations.py")
    print("2. Run: python dataset_stats.py")
    print("3. Start training: python train_model.py")

if __name__ == "__main__":
    main() 