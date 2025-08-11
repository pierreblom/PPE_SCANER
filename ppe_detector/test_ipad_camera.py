#!/usr/bin/env python3
"""
Test iPad Camera Connection for PPE Detection
Tests if iPad is available as a camera source
"""

import cv2
import time
import sys
from pathlib import Path

def test_ipad_camera():
    """Test if iPad camera is available and working"""
    print("🔍 Testing iPad Camera Connection...")
    print("=" * 50)
    
    # Try different camera indices
    camera_indices = [0, 1, 2, 3]
    
    for idx in camera_indices:
        print(f"\n📹 Testing Camera {idx}...")
        
        try:
            cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                print(f"   ❌ Camera {idx}: Failed to open")
                continue
            
            # Try to read a frame
            ret, frame = cap.read()
            if not ret:
                print(f"   ❌ Camera {idx}: Opened but can't read frames")
                cap.release()
                continue
            
            # Get camera properties
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            print(f"   ✅ Camera {idx}: SUCCESS!")
            print(f"      Resolution: {width}x{height}")
            print(f"      FPS: {fps:.1f}")
            
            # Show a preview frame
            if frame is not None:
                # Resize for display
                display_frame = cv2.resize(frame, (640, 480))
                cv2.imshow(f'Camera {idx} Preview', display_frame)
                print(f"   👀 Showing preview (press any key to continue)...")
                cv2.waitKey(0)
                cv2.destroyAllWindows()
            
            cap.release()
            
            # Ask if this is the iPad
            response = input(f"   🤔 Is Camera {idx} your iPad? (y/n): ").lower().strip()
            if response in ['y', 'yes']:
                print(f"   🎯 Great! We'll use Camera {idx} for PPE detection")
                return idx
                
        except Exception as e:
            print(f"   ❌ Camera {idx}: Error - {e}")
    
    print("\n❌ No iPad camera found or identified")
    return None

def run_ppe_detection_on_ipad(camera_index):
    """Run PPE detection using the iPad camera"""
    print(f"\n🚀 Starting PPE Detection on iPad Camera {camera_index}...")
    print("=" * 50)
    
    try:
        from real_time_detection import PPEDetector
        
        # Initialize detector
        model_path = "ppe_detection_20250807_202733/train/weights/best.pt"
        detector = PPEDetector(model_path, confidence_threshold=0.5)
        
        print(f"✅ Model loaded: {model_path}")
        print(f"📱 Using iPad Camera {camera_index}")
        print("🎮 Controls:")
        print("   - Press 'Q' to quit")
        print("   - Press 'S' to save current frame")
        print("   - Press 'R' to reset violation counter")
        
        # Open camera
        cap = cv2.VideoCapture(camera_index)
        if not cap.isOpened():
            print(f"❌ Failed to open iPad camera {camera_index}")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        frame_count = 0
        start_time = time.time()
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame from iPad")
                break
            
            frame_count += 1
            
            # Detect PPE
            detections = detector.detect_ppe(frame)
            violations = detector.analyze_violations(detections)
            
            # Draw results
            annotated_frame = detector.draw_detections(frame, detections, violations)
            
            # Add iPad camera info
            cv2.putText(annotated_frame, f"iPad Camera {camera_index}", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            # Show frame
            cv2.imshow('PPE Detection - iPad Camera', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"ipad_ppe_detection_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"💾 Saved frame: {filename}")
            elif key == ord('r'):
                detector.violation_frames = 0
                print("🔄 Reset violation counter")
        
        # Calculate FPS
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        print(f"\n📊 Session Summary:")
        print(f"   Frames processed: {frame_count}")
        print(f"   Time elapsed: {elapsed_time:.1f}s")
        print(f"   Average FPS: {fps:.1f}")
        
        cap.release()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"❌ PPE detection failed: {e}")
        import traceback
        traceback.print_exc()

def main():
    """Main function"""
    print("🎯 iPad Camera PPE Detection Test")
    print("=" * 50)
    
    # Test camera connection
    ipad_camera = test_ipad_camera()
    
    if ipad_camera is not None:
        # Run PPE detection
        run_ppe_detection_on_ipad(ipad_camera)
    else:
        print("\n💡 Troubleshooting Tips:")
        print("1. Make sure iPad and Mac are on same WiFi")
        print("2. Check iPad Settings → FaceTime → Camera → Continuity Camera")
        print("3. Grant camera permissions to Terminal in Mac System Preferences")
        print("4. Try restarting both devices")

if __name__ == "__main__":
    main() 