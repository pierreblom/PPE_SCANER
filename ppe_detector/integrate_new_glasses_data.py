#!/usr/bin/env python3
"""
Integrate New Safety Glasses Data Script
========================================

This script helps integrate newly collected safety glasses images and annotations
into the enhanced dataset for improved training.
"""

import os
import shutil
import cv2
import numpy as np
from pathlib import Path
import yaml
import json
from datetime import datetime

class SafetyGlassesIntegrator:
    def __init__(self, enhanced_dataset_path, new_data_path):
        self.enhanced_dataset_path = Path(enhanced_dataset_path)
        self.new_data_path = Path(new_data_path)
        self.safety_glasses_class_id = 2
        
    def validate_new_annotations(self):
        """Validate that new annotations are properly formatted"""
        print("🔍 Validating new annotations...")
        
        validation_results = {
            'total_images': 0,
            'total_labels': 0,
            'glasses_instances': 0,
            'valid_annotations': 0,
            'errors': []
        }
        
        if not self.new_data_path.exists():
            print(f"❌ New data path does not exist: {self.new_data_path}")
            return validation_results
        
        # Check for images and labels
        image_files = list(self.new_data_path.glob('**/*.jpg')) + list(self.new_data_path.glob('**/*.png'))
        label_files = list(self.new_data_path.glob('**/*.txt'))
        
        validation_results['total_images'] = len(image_files)
        validation_results['total_labels'] = len(label_files)
        
        print(f"Found {len(image_files)} images and {len(label_files)} label files")
        
        # Validate each label file
        for label_file in label_files:
            try:
                with open(label_file, 'r') as f:
                    lines = f.readlines()
                
                valid_annotations = 0
                glasses_count = 0
                
                for line_num, line in enumerate(lines, 1):
                    line = line.strip()
                    if not line:
                        continue
                        
                    parts = line.split()
                    
                    # Validate format
                    if len(parts) != 5:
                        validation_results['errors'].append(
                            f"{label_file}:{line_num} - Invalid format (expected 5 values, got {len(parts)})"
                        )
                        continue
                    
                    try:
                        class_id = int(parts[0])
                        x_center, y_center, width, height = map(float, parts[1:5])
                        
                        # Validate ranges
                        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                                0 < width <= 1 and 0 < height <= 1):
                            validation_results['errors'].append(
                                f"{label_file}:{line_num} - Invalid coordinates (must be 0-1)"
                            )
                            continue
                        
                        if class_id == self.safety_glasses_class_id:
                            glasses_count += 1
                        
                        valid_annotations += 1
                        
                    except ValueError as e:
                        validation_results['errors'].append(
                            f"{label_file}:{line_num} - Invalid number format: {e}"
                        )
                        continue
                
                validation_results['valid_annotations'] += valid_annotations
                validation_results['glasses_instances'] += glasses_count
                
            except Exception as e:
                validation_results['errors'].append(f"{label_file} - Error reading file: {e}")
        
        # Print validation summary
        print(f"✅ Validation complete:")
        print(f"   Valid annotations: {validation_results['valid_annotations']}")
        print(f"   Safety glasses instances: {validation_results['glasses_instances']}")
        print(f"   Errors found: {len(validation_results['errors'])}")
        
        if validation_results['errors']:
            print("\n❌ Errors found:")
            for error in validation_results['errors'][:10]:  # Show first 10 errors
                print(f"   {error}")
            if len(validation_results['errors']) > 10:
                print(f"   ... and {len(validation_results['errors']) - 10} more errors")
        
        return validation_results
    
    def find_image_label_pairs(self):
        """Find matching image-label pairs in new data"""
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        
        images = {}
        labels = {}
        
        # Find all images
        for ext in image_extensions:
            for img_file in self.new_data_path.glob(f'**/*{ext}'):
                stem = img_file.stem
                images[stem] = img_file
        
        # Find all labels
        for label_file in self.new_data_path.glob('**/*.txt'):
            stem = label_file.stem
            labels[stem] = label_file
        
        # Find pairs
        pairs = []
        for stem in images:
            if stem in labels:
                pairs.append({
                    'stem': stem,
                    'image': images[stem],
                    'label': labels[stem]
                })
        
        print(f"Found {len(pairs)} image-label pairs")
        return pairs
    
    def integrate_data_to_split(self, pairs, target_split='train', validation_ratio=0.2):
        """Integrate new data into specified split"""
        print(f"📥 Integrating {len(pairs)} pairs into {target_split} split...")
        
        if not pairs:
            print("No pairs to integrate")
            return 0
        
        # Split data if needed
        if target_split == 'train' and validation_ratio > 0:
            # Split some data to validation
            np.random.shuffle(pairs)
            split_point = int(len(pairs) * (1 - validation_ratio))
            train_pairs = pairs[:split_point]
            val_pairs = pairs[split_point:]
            
            print(f"Splitting: {len(train_pairs)} to train, {len(val_pairs)} to validation")
            
            # Integrate both splits
            train_count = self._copy_pairs_to_split(train_pairs, 'train')
            val_count = self._copy_pairs_to_split(val_pairs, 'val')
            
            return train_count + val_count
        else:
            return self._copy_pairs_to_split(pairs, target_split)
    
    def _copy_pairs_to_split(self, pairs, split):
        """Copy image-label pairs to specified split"""
        if not pairs:
            return 0
            
        target_images_dir = self.enhanced_dataset_path / 'images' / split
        target_labels_dir = self.enhanced_dataset_path / 'labels' / split
        
        # Ensure directories exist
        target_images_dir.mkdir(parents=True, exist_ok=True)
        target_labels_dir.mkdir(parents=True, exist_ok=True)
        
        copied_count = 0
        
        for pair in pairs:
            try:
                # Generate unique filename to avoid conflicts
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                base_name = f"glasses_{timestamp}_{pair['stem']}"
                
                # Copy image
                image_ext = pair['image'].suffix
                target_image_path = target_images_dir / f"{base_name}{image_ext}"
                shutil.copy2(pair['image'], target_image_path)
                
                # Copy label
                target_label_path = target_labels_dir / f"{base_name}.txt"
                shutil.copy2(pair['label'], target_label_path)
                
                copied_count += 1
                
            except Exception as e:
                print(f"Error copying {pair['stem']}: {e}")
                continue
        
        print(f"Successfully copied {copied_count} pairs to {split}")
        return copied_count
    
    def update_dataset_statistics(self):
        """Update dataset statistics after integration"""
        print("📊 Updating dataset statistics...")
        
        stats = {
            'updated_at': datetime.now().isoformat(),
            'splits': {}
        }
        
        for split in ['train', 'val', 'test']:
            split_stats = self._analyze_split(split)
            stats['splits'][split] = split_stats
        
        # Calculate totals
        stats['totals'] = {
            'images': sum(s['total_images'] for s in stats['splits'].values()),
            'instances_total': sum(s['total_instances'] for s in stats['splits'].values()),
            'glasses_instances': sum(s['glasses_instances'] for s in stats['splits'].values()),
            'glasses_images': sum(s['images_with_glasses'] for s in stats['splits'].values())
        }
        
        # Save statistics
        stats_file = self.enhanced_dataset_path / 'integration_statistics.json'
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print("📈 Dataset Statistics After Integration:")
        print(f"   Total images: {stats['totals']['images']}")
        print(f"   Total instances: {stats['totals']['instances_total']}")
        print(f"   Safety glasses instances: {stats['totals']['glasses_instances']}")
        print(f"   Images with glasses: {stats['totals']['glasses_images']}")
        
        return stats
    
    def _analyze_split(self, split):
        """Analyze a specific dataset split"""
        labels_dir = self.enhanced_dataset_path / 'labels' / split
        images_dir = self.enhanced_dataset_path / 'images' / split
        
        stats = {
            'total_images': 0,
            'total_instances': 0,
            'glasses_instances': 0,
            'images_with_glasses': 0,
            'class_distribution': {
                'hard_hat': 0,
                'safety_vest': 0, 
                'safety_glasses': 0,
                'person': 0
            }
        }
        
        if not labels_dir.exists():
            return stats
        
        class_names = ['hard_hat', 'safety_vest', 'safety_glasses', 'person']
        
        for label_file in labels_dir.glob('*.txt'):
            stats['total_images'] += 1
            
            has_glasses = False
            
            with open(label_file, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        class_id = int(parts[0])
                        stats['total_instances'] += 1
                        
                        if 0 <= class_id < len(class_names):
                            stats['class_distribution'][class_names[class_id]] += 1
                        
                        if class_id == self.safety_glasses_class_id:
                            stats['glasses_instances'] += 1
                            has_glasses = True
            
            if has_glasses:
                stats['images_with_glasses'] += 1
        
        return stats
    
    def create_backup(self):
        """Create backup of current enhanced dataset"""
        print("💾 Creating backup of current dataset...")
        
        backup_path = self.enhanced_dataset_path.parent / f"dataset_glasses_enhanced_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        try:
            shutil.copytree(self.enhanced_dataset_path, backup_path)
            print(f"✅ Backup created: {backup_path}")
            return backup_path
        except Exception as e:
            print(f"❌ Backup failed: {e}")
            return None

def main():
    """Main integration workflow"""
    print("🔧 Safety Glasses Data Integration Tool")
    print("=" * 50)
    
    # Paths
    enhanced_dataset_path = "/Users/pierre/Johan Nl PPE/ppe_detector/dataset_glasses_enhanced"
    new_data_path = "/Users/pierre/Johan Nl PPE/ppe_detector/new_safety_glasses_data"
    
    # Initialize integrator
    integrator = SafetyGlassesIntegrator(enhanced_dataset_path, new_data_path)
    
    # Step 0: Create backup
    print("🛡️ Creating backup...")
    backup_path = integrator.create_backup()
    
    # Step 1: Validate new data
    print("\n🔍 Validating new data...")
    validation_results = integrator.validate_new_annotations()
    
    if validation_results['errors']:
        print(f"\n⚠️ Found {len(validation_results['errors'])} validation errors.")
        response = input("Continue with integration? (y/n): ")
        if response.lower() != 'y':
            print("Integration cancelled.")
            return
    
    if validation_results['glasses_instances'] == 0:
        print("❌ No safety glasses instances found in new data!")
        print("Please check your annotations and ensure safety glasses are labeled with class ID 2.")
        return
    
    # Step 2: Find image-label pairs
    print("\n🔍 Finding image-label pairs...")
    pairs = integrator.find_image_label_pairs()
    
    if not pairs:
        print("❌ No valid image-label pairs found!")
        return
    
    # Step 3: Integrate data
    print("\n📥 Integrating new data...")
    integrated_count = integrator.integrate_data_to_split(pairs, target_split='train', validation_ratio=0.2)
    
    # Step 4: Update statistics
    print("\n📊 Updating dataset statistics...")
    final_stats = integrator.update_dataset_statistics()
    
    # Step 5: Summary
    print("\n✅ Integration Complete!")
    print(f"   Integrated {integrated_count} new image-label pairs")
    print(f"   Total safety glasses instances: {final_stats['totals']['glasses_instances']}")
    print(f"   Images with safety glasses: {final_stats['totals']['glasses_images']}")
    
    if backup_path:
        print(f"   Backup saved: {backup_path}")
    
    print("\n📋 Next Steps:")
    print("1. Review the integrated data for quality")
    print("2. Run training with the enhanced dataset:")
    print(f"   cd {enhanced_dataset_path}")
    print("   python train_weighted.py")
    print("3. Monitor safety_glasses class performance during training")
    
    return final_stats

if __name__ == "__main__":
    main()