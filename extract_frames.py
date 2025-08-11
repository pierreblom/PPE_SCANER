#!/usr/bin/env python3
"""
Utility script to extract frames from video files for PPE dataset creation
"""

import cv2
import os
import argparse
from pathlib import Path

def extract_frames(video_path, output_folder, frame_interval=30):
    """
    Extract frames from a video file at specified intervals
    
    Args:
        video_path (str): Path to the input video file
        output_folder (str): Folder to save extracted frames
        frame_interval (int): Extract every Nth frame (default: 30 = 1 frame per second for 30fps video)
    """
    
    # Create output directory if it doesn't exist
    os.makedirs(output_folder, exist_ok=True)
    
    # Open video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file: {video_path}")
        return
    
    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps if fps > 0 else 0
    
    print(f"Video properties:")
    print(f"  - FPS: {fps}")
    print(f"  - Total frames: {total_frames}")
    print(f"  - Duration: {duration:.2f} seconds")
    print(f"  - Frame interval: {frame_interval} (extracting every {frame_interval}th frame)")
    
    frame_count = 0
    extracted_count = 0
    
    print(f"\nExtracting frames to: {output_folder}")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # Extract every Nth frame
        if frame_count % frame_interval == 0:
            frame_filename = os.path.join(output_folder, f"frame_{frame_count:05d}.jpg")
            cv2.imwrite(frame_filename, frame)
            extracted_count += 1
            
            # Progress indicator
            if extracted_count % 10 == 0:
                print(f"  Extracted {extracted_count} frames...")
        
        frame_count += 1
    
    cap.release()
    
    print(f"\n✅ Extraction complete!")
    print(f"  - Total frames processed: {frame_count}")
    print(f"  - Frames extracted: {extracted_count}")
    print(f"  - Output folder: {output_folder}")

def main():
    parser = argparse.ArgumentParser(description='Extract frames from video for PPE dataset')
    parser.add_argument('video_path', help='Path to the input video file')
    parser.add_argument('--output', '-o', default='frames', help='Output folder for extracted frames (default: frames)')
    parser.add_argument('--interval', '-i', type=int, default=30, 
                       help='Extract every Nth frame (default: 30 = 1 frame per second for 30fps video)')
    
    args = parser.parse_args()
    
    # Check if video file exists
    if not os.path.exists(args.video_path):
        print(f"Error: Video file not found: {args.video_path}")
        return
    
    # Extract frames
    extract_frames(args.video_path, args.output, args.interval)

if __name__ == "__main__":
    main() 