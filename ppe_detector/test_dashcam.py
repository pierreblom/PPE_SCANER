#!/usr/bin/env python3
"""
Simple Dashcam PPE Detection Test
Quick script to test PPE detection on your live dashcam
"""

import os
import sys
import cv2
import time
from pathlib import Path

def test_camera_access():
    """Test if we can access camera devices"""
    print("🔍 Testing camera access...")
    
    # Try common camera indices
    for i in range(4):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"✅ Camera {i} is accessible")
                width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                fps = int(cap.get(cv2.CAP_PROP_FPS))
                print(f"   Resolution: {width}x{height}, FPS: {fps}")
                cap.release()
            else:
                print(f"❌ Camera {i} opened but can't read frames")
                cap.release()
        else:
            print(f"❌ Camera {i} not accessible")
    
    # Try external USB devices (common for dashcams)
    print("\n🔌 Checking for USB devices...")
    try:
        # On macOS, external cameras often appear as higher indices
        for i in range(4, 8):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret:
                    print(f"✅ USB Camera {i} detected")
                    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    print(f"   Resolution: {width}x{height}")
                    cap.release()
                else:
                    cap.release()
    except Exception as e:
        print(f"⚠️ Error checking USB devices: {e}")

def quick_dashcam_test(camera_index=0):
    """Quick test of camera feed without PPE detection"""
    print(f"\n🎥 Testing camera {camera_index} feed...")
    print("Press 'q' to quit, 's' to save screenshot")
    
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"❌ Failed to open camera {camera_index}")
        return
    
    # Set camera properties for better dashcam performance
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    frame_count = 0
    start_time = time.time()
    
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            # Display frame info
            height, width = frame.shape[:2]
            cv2.putText(frame, f"Camera {camera_index}: {width}x{height}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.putText(frame, f"Frame: {frame_count}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            # Calculate FPS
            if frame_count > 0:
                elapsed = time.time() - start_time
                fps = frame_count / elapsed
                cv2.putText(frame, f"FPS: {fps:.1f}", 
                           (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            
            cv2.imshow(f'Camera {camera_index} Test', frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"dashcam_test_{camera_index}_{timestamp}.jpg"
                cv2.imwrite(filename, frame)
                print(f"📸 Screenshot saved: {filename}")
            
            frame_count += 1
            
    except KeyboardInterrupt:
        print("\n⏹️ Interrupted by user")
    
    finally:
        cap.release()
        cv2.destroyAllWindows()
        
        if frame_count > 0:
            elapsed = time.time() - start_time
            avg_fps = frame_count / elapsed
            print(f"📊 Test completed: {frame_count} frames, Avg FPS: {avg_fps:.1f}")

def run_ppe_detection(camera_index=0):
    """Run the full PPE detection on dashcam"""
    print(f"\n🚀 Starting PPE detection on camera {camera_index}...")
    print("This will use your trained model to detect PPE violations in real-time")
    
    # Check if real_time_detection.py exists
    if not Path("real_time_detection.py").exists():
        print("❌ real_time_detection.py not found in current directory")
        return
    
    # Run the real-time detection
    import subprocess
    cmd = [sys.executable, "real_time_detection.py", "--source", str(camera_index)]
    
    print(f"Running: {' '.join(cmd)}")
    print("Press 'q' in the detection window to quit")
    
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ PPE detection failed: {e}")
    except KeyboardInterrupt:
        print("\n⏹️ Interrupted by user")

def main():
    """Main function"""
    print("🚗 Dashcam PPE Detection Test")
    print("=" * 40)
    
    # Check if we're in the right directory
    if not Path("real_time_detection.py").exists():
        print("❌ Please run this script from the ppe_detector directory")
        print("   cd ppe_detector")
        print("   python test_dashcam.py")
        return
    
    # Test camera access first
    test_camera_access()
    
    # Ask user what they want to do
    print("\n" + "=" * 40)
    print("Choose an option:")
    print("1. Quick camera test (no PPE detection)")
    print("2. Full PPE detection on dashcam")
    print("3. Test specific camera index")
    print("4. Exit")
    
    while True:
        try:
            choice = input("\nEnter your choice (1-4): ").strip()
            
            if choice == "1":
                camera = input("Enter camera index (default 0): ").strip()
                camera = int(camera) if camera.isdigit() else 0
                quick_dashcam_test(camera)
                break
                
            elif choice == "2":
                camera = input("Enter camera index (default 0): ").strip()
                camera = int(camera) if camera.isdigit() else 0
                run_ppe_detection(camera)
                break
                
            elif choice == "3":
                camera = input("Enter camera index to test: ").strip()
                if camera.isdigit():
                    camera = int(camera)
                    print(f"\n🔍 Testing camera {camera}...")
                    quick_dashcam_test(camera)
                else:
                    print("❌ Invalid camera index")
                break
                
            elif choice == "4":
                print("👋 Goodbye!")
                break
                
            else:
                print("❌ Invalid choice. Please enter 1-4.")
                
        except KeyboardInterrupt:
            print("\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"❌ Error: {e}")

if __name__ == "__main__":
    main() 