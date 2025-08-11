#!/usr/bin/env python3
"""
PPE Detection with Comprehensive Logging
Shows exactly what the model is detecting in real-time
"""

import cv2
import time
import sys
import logging
from datetime import datetime
from pathlib import Path

# Set up comprehensive logging
def setup_logging():
    """Set up detailed logging for PPE detection"""
    # Create logs directory if it doesn't exist
    Path("logs").mkdir(exist_ok=True)
    
    # Create timestamp for log file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"logs/ppe_detection_{timestamp}.log"
    
    # Configure logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_filename),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"🚀 PPE Detection Logging Started - {timestamp}")
    logger.info(f"📝 Log file: {log_filename}")
    
    return logger

def run_ppe_detection_with_logging():
    """Run PPE detection with comprehensive logging"""
    logger = setup_logging()
    
    logger.info("🚀 Starting PPE Detection with Comprehensive Logging")
    logger.info("=" * 60)
    
    try:
        from real_time_detection import PPEDetector
        
        # Initialize detector with optimal confidence threshold
        model_path = "ppe_detection_20250807_202733/train/weights/best.pt"
        detector = PPEDetector(model_path, confidence_threshold=0.2)
        
        logger.info(f"✅ Model loaded: {model_path}")
        logger.info(f"🎯 Confidence threshold: 0.2 (optimized for iPad camera)")
        logger.info(f"📱 Using Camera 1 (iPad)")
        logger.info("🎮 Controls: Q-Quit, S-Save, R-Reset, C-Change Confidence, L-Toggle Logging")
        
        # Open Camera 1 (iPad)
        cap = cv2.VideoCapture(1)
        if not cap.isOpened():
            logger.error("❌ Failed to open Camera 1")
            return
        
        # Set camera properties
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        # Get camera properties
        actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        
        logger.info(f"📹 Camera properties: {actual_width}x{actual_height} @ {actual_fps:.1f} FPS")
        
        frame_count = 0
        start_time = time.time()
        current_confidence = 0.2
        show_logging = True
        last_detection_log = 0
        
        logger.info("🎥 Starting PPE detection stream...")
        logger.info("📱 Point your iPad at yourself or others to test PPE detection!")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                logger.error("❌ Failed to read frame")
                break
            
            frame_count += 1
            frame_time = time.time()
            
            # Log frame info every 30 frames
            if frame_count % 30 == 0:
                logger.info(f"📊 Frame {frame_count}: Processing frame {frame.shape[1]}x{frame.shape[0]}")
            
            # Detect PPE
            try:
                detection_start = time.time()
                detections = detector.detect_ppe(frame)
                detection_time = time.time() - detection_start
                
                violations = detector.analyze_violations(detections)
                
                # Log detection results every frame
                detection_count = sum(len(dets) for dets in detections.values())
                
                if detection_count > 0:
                    # Log detailed detection info
                    logger.info(f"🎯 Frame {frame_count}: {detection_count} detections in {detection_time:.3f}s")
                    
                    for class_name, class_detections in detections.items():
                        if class_detections:
                            logger.info(f"   📦 {class_name.upper()}: {len(class_detections)} detected")
                            for i, det in enumerate(class_detections):
                                conf = det['confidence']
                                bbox = det['bbox']
                                logger.info(f"      {i+1}. Confidence: {conf:.3f}, BBox: {bbox}")
                    
                    # Log violation status
                    logger.info(f"   🚨 Status: {violations['status'].upper()}")
                    if violations['missing_ppe']:
                        logger.info(f"   ❌ Missing PPE: {', '.join(violations['missing_ppe'])}")
                    if violations['warnings']:
                        logger.info(f"   ⚠️  Warnings: {', '.join(violations['warnings'])}")
                    
                    # Log compliance info
                    if violations['status'] == 'compliant':
                        logger.info(f"   ✅ PPE Compliance: FULLY COMPLIANT")
                    else:
                        logger.info(f"   🚫 PPE Compliance: VIOLATION DETECTED")
                
                # Log performance every 100 frames
                if frame_count % 100 == 0:
                    elapsed = time.time() - start_time
                    fps = frame_count / elapsed
                    logger.info(f"📈 Performance: {frame_count} frames in {elapsed:.1f}s, Avg FPS: {fps:.1f}")
                
            except Exception as e:
                logger.error(f"❌ Detection error on frame {frame_count}: {e}")
                import traceback
                logger.error(traceback.format_exc())
            
            # Draw results
            try:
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
                
                # Add logging indicator
                if show_logging:
                    cv2.putText(annotated_frame, "LOGGING: ON", 
                               (10, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Show frame
                cv2.imshow('PPE Detection - iPad Camera (With Logging)', annotated_frame)
                
            except Exception as e:
                logger.error(f"❌ Drawing error on frame {frame_count}: {e}")
                # Show error frame
                error_frame = frame.copy()
                cv2.putText(error_frame, f"Error: {str(e)}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow('PPE Detection - iPad Camera (With Logging)', error_frame)
            
            # Handle key presses
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                logger.info("🛑 Quit requested by user")
                break
            elif key == ord('s'):
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                filename = f"ppe_detection_frame_{timestamp}.jpg"
                cv2.imwrite(filename, annotated_frame)
                logger.info(f"💾 Saved frame: {filename}")
            elif key == ord('r'):
                detector.violation_frames = 0
                logger.info("🔄 Reset violation counter")
            elif key == ord('c'):
                # Change confidence threshold
                try:
                    new_conf = float(input("Enter new confidence (0.1-0.5): "))
                    if 0.1 <= new_conf <= 0.5:
                        detector.confidence_threshold = new_conf
                        current_confidence = new_conf
                        logger.info(f"✅ Confidence threshold changed to {new_conf}")
                    else:
                        logger.warning("❌ Confidence must be between 0.1 and 0.5")
                except ValueError:
                    logger.warning("❌ Invalid input")
            elif key == ord('l'):
                show_logging = not show_logging
                status = "ON" if show_logging else "OFF"
                logger.info(f"ℹ️  Logging display: {status}")
        
        # Final summary
        elapsed_time = time.time() - start_time
        fps = frame_count / elapsed_time if elapsed_time > 0 else 0
        
        logger.info("=" * 60)
        logger.info("📊 FINAL SESSION SUMMARY")
        logger.info("=" * 60)
        logger.info(f"   Frames processed: {frame_count}")
        logger.info(f"   Time elapsed: {elapsed_time:.1f}s")
        logger.info(f"   Average FPS: {fps:.1f}")
        logger.info(f"   Final confidence threshold: {current_confidence}")
        logger.info(f"   Log file: logs/ppe_detection_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
        logger.info("✅ PPE detection with logging completed!")
        
        cap.release()
        cv2.destroyAllWindows()
        
    except Exception as e:
        logger.error(f"❌ PPE detection failed: {e}")
        import traceback
        logger.error(traceback.format_exc())

if __name__ == "__main__":
    run_ppe_detection_with_logging() 