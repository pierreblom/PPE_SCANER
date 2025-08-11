#!/usr/bin/env python3
"""
Capture and Test iPad Camera Frame
Capture a single frame and test PPE detection on it
"""

import cv2
import numpy as np
from pathlib import Path

def capture_and_test_frame():
    """Capture a frame from iPad camera and test PPE detection"""
    print("📸 Capturing and Testing iPad Camera Frame")
    print("=" * 50)
    
    # Open Camera 1 (iPad)
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ Failed to open Camera 1")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("📱 Camera opened successfully")
    print("📸 Capturing frame in 3 seconds...")
    print("🎯 Point your iPad at yourself or a test subject")
    
    # Wait a bit for camera to stabilize
    for i in range(3, 0, -1):
        print(f"   {i}...")
        time.sleep(1)
    
    # Capture frame
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("❌ Failed to capture frame")
        return
    
    print(f"✅ Frame captured! Size: {frame.shape[1]}x{frame.shape[0]}")
    
    # Save raw frame
    raw_filename = "ipad_camera_raw_frame.jpg"
    cv2.imwrite(raw_filename, frame)
    print(f"💾 Saved raw frame: {raw_filename}")
    
    # Test PPE detection with different confidence levels
    print("\n🧪 Testing PPE Detection on Captured Frame")
    print("=" * 50)
    
    try:
        from real_time_detection import PPEDetector
        
        confidence_levels = [0.1, 0.2, 0.3, 0.4, 0.5]
        
        for conf in confidence_levels:
            print(f"\n🎯 Testing confidence threshold: {conf}")
            
            # Create detector with specific confidence
            detector = PPEDetector("ppe_detection_20250807_202733/train/weights/best.pt", 
                                 confidence_threshold=conf)
            
            # Test detection
            detections = detector.detect_ppe(frame)
            violations = detector.analyze_violations(detections)
            
            detection_count = sum(len(dets) for dets in detections.values())
            print(f"   Detections: {detection_count}")
            print(f"   Status: {violations['status']}")
            
            if detection_count > 0:
                print(f"   ✅ Found detections at confidence {conf}")
                print(f"   📊 Detection details: {detections}")
                
                # Save annotated result
                annotated_frame = detector.draw_detections(frame, detections, violations)
                filename = f"ipad_ppe_detection_conf_{conf}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"   💾 Saved annotated frame: {filename}")
                
                # Show what was detected
                for class_name, class_detections in detections.items():
                    if class_detections:
                        print(f"   🎯 {class_name}: {len(class_detections)} detected")
                        for det in class_detections:
                            print(f"      - Confidence: {det['confidence']:.3f}")
                            print(f"      - BBox: {det['bbox']}")
                
                break
            else:
                print(f"   ❌ No detections at confidence {conf}")
                
    except Exception as e:
        print(f"❌ PPE detection failed: {e}")
        import traceback
        traceback.print_exc()
    
    print(f"\n📁 Files saved:")
    print(f"   - Raw frame: {raw_filename}")
    print(f"   - Check the annotated frames if any detections were found")
    
    print("\n💡 Next steps:")
    print("1. Look at the raw frame to see camera quality")
    print("2. Check if lighting/positioning needs improvement")
    print("3. Try different angles or lighting conditions")

if __name__ == "__main__":
    import time
    capture_and_test_frame() 