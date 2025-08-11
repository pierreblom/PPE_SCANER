#!/usr/bin/env python3
"""
Working PPE Detection with iPad Camera
Uses the optimal confidence threshold we discovered
"""

import cv2
import time
import sys
from pathlib import Path

def run_working_ppe_detection():
    """Run PPE detection with optimal settings"""
    print("🚀 Working PPE Detection - iPad Camera")
    print("=" * 50)
    
    try:
        from real_time_detection import PPEDetector
        
        # Initialize detector with optimal confidence threshold
        model_path = "ppe_detection_20250807_202733/train/weights/best.pt"
        detector = PPEDetector(model_path, confidence_threshold=0.2)  # Optimal threshold
        
        print(f"✅ Model loaded: {model_path}")
        print(f"🎯 Confidence threshold: 0.2 (optimized for iPad camera)")
        print(f"📱 Using Camera 1 (iPad)")
        print("🎮 Controls:")
        print("   - Press 'Q' to quit")
        print("   - Press 'S' to save current frame")
        print("   - Press 'R' to reset violation counter")
        print("   - Press 'C' to change confidence threshold")
        
        # Open Camera 1 (iPad)
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            print("❌ Failed to open Camera 1")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        frame_count = 0
        start_time = time.time()
        current_confidence = 0.2
        
        print("\n🎥 Starting PPE detection stream...")
        print("📱 Point your iPad at yourself or others to test PPE detection!")
        print("💡 Try different angles and lighting conditions")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read frame")
                break
            
            frame_count += 1
            
            # Detect PPE
            detections = detector.detect_ppe(frame)
            violations = detector.analyze_violations(detections)
            
            # Draw results
            annotated_frame = detector.draw_detections(frame, detections, violations)
            
            # Add info overlay
            cv2.putText(annotated_frame, f"iPad Camera - PPE Detection", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            cv2.putText(annotated_frame, f"Confidence: {current_confidence}", 
                       (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Add detection count
            detection_count = sum(len(dets) for dets in detections.values())
            cv2.putText(annotated_frame, f"Detections: {detection_count}", 
                       (10, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            # Add status
            status_color = (0, 255, 0) if violations['status'] == 'compliant' else (0, 0, 255)
            cv2.putText(annotated_frame, f"Status: {violations['status'].upper()}", 
                       (10, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            # Add missing PPE info
            if violations['missing_ppe']:
                missing_text = f"Missing: {', '.join(violations['missing_ppe'])}"
                cv2.putText(annotated_frame, missing_text, 
                           (10, 160), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Show frame
            cv2.imshow('PPE Detection - iPad Camera (Working!)', annotated_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('s'):
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"working_ppe_detection_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"💾 Saved frame: {filename}")
            elif key == ord('r'):
                detector.violation_frames = 0
                print("🔄 Reset violation counter")
            elif key == ord('c'):
                # Change confidence threshold
                try:
                    new_conf = float(input("Enter new confidence (0.1-0.5): "))
                    if 0.1 <= new_conf <= 0.5:
                        detector.confidence_threshold = new_conf
                        current_confidence = new_conf
                        print(f"✅ Confidence threshold changed to {new_conf}")
                    else:
                        print("❌ Confidence must be between 0.1 and 0.5")
                except ValueError:
                    print("❌ Invalid input")
        
        # Calculate FPS
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        print(f"\n📊 Session Summary:")
        print(f"   Frames processed: {frame_count}")
        print(f"   Time elapsed: {elapsed_time:.1f}s")
        print(f"   Average FPS: {fps:.1f}")
        print(f"   Final confidence threshold: {current_confidence}")
        
        cap.release()
        cv2.destroyAllWindows()
        
        print("✅ Working PPE detection completed!")
        
    except Exception as e:
        print(f"❌ PPE detection failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    run_working_ppe_detection() 