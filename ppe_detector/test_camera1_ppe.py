#!/usr/bin/env python3
"""
Test Camera 1 with PPE Detection
Direct test using Camera 1 for real-time PPE detection
"""

import cv2
import time
import sys
from pathlib import Path

def test_camera1_ppe():
    """Test Camera 1 with PPE detection"""
    print("🚀 Testing Camera 1 with PPE Detection")
    print("=" * 50)
    
    try:
        from real_time_detection import PPEDetector
        
        # Initialize detector with the trained model
        model_path = "ppe_detection_20250807_202733/train/weights/best.pt"
        detector = PPEDetector(model_path, confidence_threshold=0.5)
        
        print(f"✅ Model loaded: {model_path}")
        print(f"📱 Using Camera 1 (1280x720)")
        print("🎮 Controls:")
        print("   - Press 'Q' to quit")
        print("   - Press 'S' to save current frame")
        print("   - Press 'R' to reset violation counter")
        print("   - Press 'H' to show/hide help")
        
        # Open Camera 1
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("❌ Failed to open Camera 1")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        frame_count = 0
        start_time = time.time()
        show_help = True
        
        print("\n🎥 Starting Camera 1 stream...")
        print("📱 Point your iPad camera at yourself or others to test PPE detection!")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame from Camera 1")
                break
            
            frame_count += 1
            
            # Detect PPE
            detections = detector.detect_ppe(frame)
            violations = detector.analyze_violations(detections)
            
            # Draw results
            annotated_frame = detector.draw_detections(frame, detections, violations)
            
            # Add camera info and help
            cv2.putText(annotated_frame, f"Camera 1 - PPE Detection", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            if show_help:
                cv2.putText(annotated_frame, "Q:Quit S:Save R:Reset H:Help", 
                           (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Show frame
            cv2.imshow('PPE Detection - Camera 1', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"camera1_ppe_detection_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"💾 Saved frame: {filename}")
            elif key == ord('r'):
                detector.violation_frames = 0
                print("🔄 Reset violation counter")
            elif key == ord('h'):
                show_help = not show_help
                print(f"ℹ️ Help {'hidden' if not show_help else 'shown'}")
        
        # Calculate FPS
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        print(f"\n📊 Session Summary:")
        print(f"   Frames processed: {frame_count}")
        print(f"   Time elapsed: {elapsed_time:.1f}s")
        print(f"   Average FPS: {fps:.1f}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print("✅ Camera 1 PPE detection test completed!")
        
    except Exception as e:
        print(f"❌ PPE detection failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_camera1_ppe() 