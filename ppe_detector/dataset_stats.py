#!/usr/bin/env python3
"""
Generate comprehensive dataset statistics and visualizations
"""

import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import argparse
from collections import defaultdict
import json

def generate_dataset_stats(dataset_path, output_dir="stats", classes=None):
    """
    Generate comprehensive dataset statistics and visualizations
    
    Args:
        dataset_path (str): Path to dataset folder
        output_dir (str): Directory to save statistics and plots
        classes (list): List of class names
    """
    
    if classes is None:
        classes = ['hard_hat', 'safety_vest', 'safety_glasses', 'person']
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Statistics containers
    stats = {
        'train': {'images': 0, 'annotations': 0, 'class_counts': defaultdict(int), 'image_sizes': []},
        'val': {'images': 0, 'annotations': 0, 'class_counts': defaultdict(int), 'image_sizes': []},
        'overall': {'total_images': 0, 'total_annotations': 0, 'class_counts': defaultdict(int)}
    }
    
    # Process each split
    for split in ['train', 'val']:
        images_dir = os.path.join(dataset_path, 'images', split)
        labels_dir = os.path.join(dataset_path, 'labels', split)
        
        if not os.path.exists(images_dir) or not os.path.exists(labels_dir):
            print(f"⚠️  {split} directory not found, skipping...")
            continue
        
        print(f"📊 Processing {split} set...")
        
        # Get all image files
        image_files = [f for f in os.listdir(images_dir) 
                      if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
        
        for image_file in image_files:
            image_path = os.path.join(images_dir, image_file)
            label_file = Path(image_file).stem + '.txt'
            label_path = os.path.join(labels_dir, label_file)
            
            stats[split]['images'] += 1
            stats['overall']['total_images'] += 1
            
            # Read image for size information
            img = cv2.imread(image_path)
            if img is not None:
                height, width = img.shape[:2]
                stats[split]['image_sizes'].append((width, height))
            
            # Read annotations
            if os.path.exists(label_path):
                with open(label_path, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        
                        try:
                            parts = line.split()
                            if len(parts) == 5:
                                class_id = int(parts[0])
                                if class_id < len(classes):
                                    class_name = classes[class_id]
                                    stats[split]['annotations'] += 1
                                    stats[split]['class_counts'][class_name] += 1
                                    stats['overall']['total_annotations'] += 1
                                    stats['overall']['class_counts'][class_name] += 1
                        except ValueError:
                            continue
    
    # Generate visualizations
    generate_plots(stats, classes, output_dir)
    
    # Save statistics to JSON
    save_stats_json(stats, classes, output_dir)
    
    # Print summary
    print_summary(stats, classes)

def generate_plots(stats, classes, output_dir):
    """Generate matplotlib visualizations"""
    
    # Set up the plotting style
    plt.style.use('default')
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    fig.suptitle('PPE Dataset Statistics', fontsize=16, fontweight='bold')
    
    # 1. Class distribution pie chart
    ax1 = axes[0, 0]
    class_counts = stats['overall']['class_counts']
    if class_counts:
        labels = list(class_counts.keys())
        sizes = list(class_counts.values())
        colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99']
        
        ax1.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
        ax1.set_title('Overall Class Distribution')
    else:
        ax1.text(0.5, 0.5, 'No annotations found', ha='center', va='center', transform=ax1.transAxes)
        ax1.set_title('Overall Class Distribution')
    
    # 2. Train vs Validation comparison
    ax2 = axes[0, 1]
    splits = ['train', 'val']
    train_counts = [stats['train']['class_counts'].get(cls, 0) for cls in classes]
    val_counts = [stats['val']['class_counts'].get(cls, 0) for cls in classes]
    
    x = np.arange(len(classes))
    width = 0.35
    
    ax2.bar(x - width/2, train_counts, width, label='Train', color='skyblue')
    ax2.bar(x + width/2, val_counts, width, label='Validation', color='lightcoral')
    
    ax2.set_xlabel('Classes')
    ax2.set_ylabel('Number of Annotations')
    ax2.set_title('Train vs Validation Class Distribution')
    ax2.set_xticks(x)
    ax2.set_xticklabels(classes, rotation=45)
    ax2.legend()
    
    # 3. Image size distribution
    ax3 = axes[1, 0]
    all_sizes = stats['train']['image_sizes'] + stats['val']['image_sizes']
    if all_sizes:
        widths, heights = zip(*all_sizes)
        ax3.scatter(widths, heights, alpha=0.6, s=20)
        ax3.set_xlabel('Width (pixels)')
        ax3.set_ylabel('Height (pixels)')
        ax3.set_title('Image Size Distribution')
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No images found', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Image Size Distribution')
    
    # 4. Dataset overview
    ax4 = axes[1, 1]
    ax4.axis('off')
    
    overview_text = f"""
Dataset Overview:
• Total Images: {stats['overall']['total_images']}
• Total Annotations: {stats['overall']['total_annotations']}
• Training Images: {stats['train']['images']}
• Validation Images: {stats['val']['images']}
• Training Annotations: {stats['train']['annotations']}
• Validation Annotations: {stats['val']['annotations']}

Class Distribution:
"""
    
    for cls in classes:
        count = stats['overall']['class_counts'].get(cls, 0)
        percentage = (count / stats['overall']['total_annotations'] * 100) if stats['overall']['total_annotations'] > 0 else 0
        overview_text += f"• {cls}: {count} ({percentage:.1f}%)\n"
    
    ax4.text(0.1, 0.9, overview_text, transform=ax4.transAxes, fontsize=10, 
             verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'dataset_statistics.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"📊 Plots saved to {output_dir}/dataset_statistics.png")

def save_stats_json(stats, classes, output_dir):
    """Save statistics to JSON file"""
    
    # Convert defaultdict to regular dict for JSON serialization
    json_stats = {}
    for split, data in stats.items():
        if split != 'overall':  # Skip overall stats for individual split data
            json_stats[split] = {
                'images': data['images'],
                'annotations': data['annotations'],
                'class_counts': dict(data['class_counts']),
                'image_sizes': data.get('image_sizes', [])
            }
    
    # Add overall stats
    json_stats['overall'] = {
        'total_images': stats['overall']['total_images'],
        'total_annotations': stats['overall']['total_annotations'],
        'class_counts': dict(stats['overall']['class_counts'])
    }
    
    json_stats['classes'] = classes
    json_stats['metadata'] = {
        'total_images': stats['overall']['total_images'],
        'total_annotations': stats['overall']['total_annotations'],
        'generated_at': str(Path().cwd())
    }
    
    with open(os.path.join(output_dir, 'dataset_stats.json'), 'w') as f:
        json.dump(json_stats, f, indent=2)
    
    print(f"📄 Statistics saved to {output_dir}/dataset_stats.json")

def print_summary(stats, classes):
    """Print a summary of the dataset statistics"""
    
    print(f"\n📊 Dataset Summary:")
    print(f"   Total Images: {stats['overall']['total_images']}")
    print(f"   Total Annotations: {stats['overall']['total_annotations']}")
    print(f"   Training Images: {stats['train']['images']}")
    print(f"   Validation Images: {stats['val']['images']}")
    
    print(f"\n📈 Class Distribution:")
    for cls in classes:
        count = stats['overall']['class_counts'].get(cls, 0)
        percentage = (count / stats['overall']['total_annotations'] * 100) if stats['overall']['total_annotations'] > 0 else 0
        print(f"   {cls}: {count} ({percentage:.1f}%)")
    
    # Quality metrics
    if stats['overall']['total_images'] > 0:
        avg_annotations_per_image = stats['overall']['total_annotations'] / stats['overall']['total_images']
        print(f"\n📋 Quality Metrics:")
        print(f"   Average annotations per image: {avg_annotations_per_image:.2f}")
        
        if stats['overall']['total_annotations'] > 0:
            class_balance = min(stats['overall']['class_counts'].values()) / max(stats['overall']['class_counts'].values())
            print(f"   Class balance ratio: {class_balance:.3f}")
            
            if class_balance < 0.3:
                print(f"   ⚠️  Low class balance detected. Consider collecting more data for underrepresented classes.")

def main():
    parser = argparse.ArgumentParser(description='Generate dataset statistics and visualizations')
    parser.add_argument('dataset_path', help='Path to dataset folder')
    parser.add_argument('--output', '-o', default='stats', help='Output directory for statistics (default: stats)')
    parser.add_argument('--classes', nargs='+', 
                       default=['hard_hat', 'safety_vest', 'safety_glasses', 'person'],
                       help='Class names (default: hard_hat safety_vest safety_glasses person)')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.dataset_path):
        print(f"❌ Dataset path not found: {args.dataset_path}")
        return
    
    generate_dataset_stats(args.dataset_path, args.output, args.classes)

if __name__ == "__main__":
    main() 