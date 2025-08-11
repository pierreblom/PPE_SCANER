#!/usr/bin/env python3
"""
Quick Dashcam PPE Detection Test
Simple command-line script to test PPE detection on your dashcam
"""

import sys
import subprocess
from pathlib import Path

def main():
    """Quick test of dashcam with PPE detection"""
    
    # Check if we're in the right directory
    if not Path("real_time_detection.py").exists():
        print("❌ Please run this script from the ppe_detector directory")
        print("   cd ppe_detector")
        print("   python quick_dashcam_test.py")
        return 1
    
    # Get camera index from command line or use default
    camera_index = "0"  # Default to camera 0
    if len(sys.argv) > 1:
        camera_index = sys.argv[1]
    
    print(f"🚗 Quick Dashcam PPE Detection Test")
    print(f"📹 Using camera: {camera_index}")
    print(f"🎯 Model: Auto-detected best.pt")
    print(f"⚡ Confidence: 0.5")
    print("=" * 50)
    print("Controls:")
    print("- Press 'q' to quit")
    print("- Press 's' to save screenshot")
    print("=" * 50)
    
    # Run the real-time detection
    cmd = [
        sys.executable, "real_time_detection.py",
        "--source", camera_index,
        "--confidence", "0.5"
    ]
    
    try:
        print(f"🚀 Starting PPE detection...")
        subprocess.run(cmd, check=True)
        print("✅ PPE detection completed successfully!")
        return 0
        
    except subprocess.CalledProcessError as e:
        print(f"❌ PPE detection failed: {e}")
        return 1
    except KeyboardInterrupt:
        print("\n⏹️ Interrupted by user")
        return 0

if __name__ == "__main__":
    exit(main()) 