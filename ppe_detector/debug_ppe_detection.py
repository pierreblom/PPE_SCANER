#!/usr/bin/env python3
"""
Debug PPE Detection Issues
Step-by-step testing to identify why PPE detection isn't working
"""

import cv2
import numpy as np
import time
from pathlib import Path

def test_model_with_sample_images():
    """Test the model with known working images first"""
    print("🧪 Testing Model with Sample Images")
    print("=" * 50)
    
    try:
        from real_time_detection import PPEDetector
        
        # Initialize detector
        model_path = "ppe_detection_20250807_202733/train/weights/best.pt"
        detector = PPEDetector(model_path, confidence_threshold=0.3)  # Lower threshold
        
        print(f"✅ Model loaded: {model_path}")
        print(f"🎯 Confidence threshold: 0.3 (lowered for testing)")
        
        # Test with validation images
        val_images_dir = Path("dataset/images/val")
        if val_images_dir.exists():
            sample_images = list(val_images_dir.glob("*.jpg"))[:3]
            
            for i, img_path in enumerate(sample_images):
                print(f"\n📸 Testing image {i+1}: {img_path.name}")
                
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue
                
                # Detect PPE
                detections = detector.detect_ppe(frame)
                violations = detector.analyze_violations(detections)
                
                print(f"   Detections: {detections}")
                print(f"   Violations: {violations}")
                
                # Save result
                annotated_frame = detector.draw_detections(frame, detections, violations)
                output_path = f"debug_test_{i+1}_{img_path.stem}.jpg"
                cv2.imwrite(output_path, annotated_frame)
                print(f"   Saved: {output_path}")
        
        return detector
        
    except Exception as e:
        print(f"❌ Model testing failed: {e}")
        return None

def test_camera_with_debug(detector):
    """Test camera with detailed debugging"""
    print("\n🔍 Testing Camera with Debug Info")
    print("=" * 50)
    
    # Open Camera 1
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ Failed to open Camera 1")
        return
    
    # Set camera properties
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)  # Lower resolution for testing
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)
    
    print("📱 Camera opened successfully")
    print("🎮 Press 'Q' to quit, 'S' to save frame, 'D' to show debug info")
    
    show_debug = False
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to read frame")
            break
        
        frame_count += 1
        
        # Create debug frame
        debug_frame = frame.copy()
        
        # Add frame info
        cv2.putText(debug_frame, f"Frame: {frame_count}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(debug_frame, f"Size: {frame.shape[1]}x{frame.shape[0]}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Detect PPE with very low confidence
        try:
            detections = detector.detect_ppe(frame)
            violations = detector.analyze_violations(detections)
            
            # Draw detections
            annotated_frame = detector.draw_detections(frame, detections, violations)
            
            # Add detection info
            detection_count = sum(len(dets) for dets in detections.values())
            cv2.putText(annotated_frame, f"Detections: {detection_count}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.putText(annotated_frame, f"Status: {violations['status']}", (10, 120), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            
            if show_debug:
                cv2.putText(annotated_frame, f"Raw detections: {detections}", (10, 150), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Show annotated frame
            cv2.imshow('PPE Detection - Debug Mode', annotated_frame)
            
        except Exception as e:
            print(f"❌ Detection error: {e}")
            cv2.putText(debug_frame, f"Error: {str(e)}", (10, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.imshow('PPE Detection - Debug Mode', debug_frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"debug_camera_frame_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"💾 Saved frame: {filename}")
        elif key == ord('d'):
            show_debug = not show_debug
            print(f"🔍 Debug info: {'ON' if show_debug else 'OFF'}")
    
    cap.release()
    cv2.destroyAllWindows()

def test_different_confidence_levels(detector):
    """Test different confidence thresholds"""
    print("\n🎯 Testing Different Confidence Levels")
    print("=" * 50)
    
    # Test with a sample frame from camera
    cap = cv2.VideoCapture(1)
    if not cap.isOpened():
        print("❌ Camera not available for confidence testing")
        return
    
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print("❌ Could not capture frame for testing")
        return
    
    confidence_levels = [0.1, 0.2, 0.3, 0.4, 0.5]
    
    for conf in confidence_levels:
        print(f"\n🧪 Testing confidence threshold: {conf}")
        
        try:
            # Create detector with specific confidence
            test_detector = PPEDetector("ppe_detection_20250807_202733/train/weights/best.pt", 
                                      confidence_threshold=conf)
            
            # Test detection
            detections = test_detector.detect_ppe(frame)
            violations = test_detector.analyze_violations(detections)
            
            detection_count = sum(len(dets) for dets in detections.values())
            print(f"   Detections: {detection_count}")
            print(f"   Status: {violations['status']}")
            
            if detection_count > 0:
                print(f"   ✅ Found detections at confidence {conf}")
                # Save this result
                annotated_frame = test_detector.draw_detections(frame, detections, violations)
                filename = f"confidence_test_{conf}.jpg"
                cv2.imwrite(filename, annotated_frame)
                print(f"   💾 Saved: {filename}")
                break
                
        except Exception as e:
            print(f"   ❌ Error at confidence {conf}: {e}")

def main():
    """Main debug function"""
    print("🔍 PPE Detection Debug Tool")
    print("=" * 50)
    
    # Test 1: Model with sample images
    detector = test_model_with_sample_images()
    
    if detector is None:
        print("❌ Cannot proceed without working model")
        return
    
    # Test 2: Different confidence levels
    test_different_confidence_levels(detector)
    
    # Test 3: Camera with debug info
    test_camera_with_debug(detector)
    
    print("\n✅ Debug testing completed!")

if __name__ == "__main__":
    main() 