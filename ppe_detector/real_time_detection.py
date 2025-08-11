#!/usr/bin/env python3
"""
Phase 4: Real-time PPE Detection System
Detects PPE violations in live video feeds and provides alerts
"""

import os
import sys
import time
import cv2
import numpy as np
import torch
import logging
from pathlib import Path
from collections import deque
from datetime import datetime
import argparse
from typing import List, Dict, Tuple, Optional

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('real_time_detection.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class PPEDetector:
    """Real-time PPE detection system"""
    
    def __init__(
        self,
        model_path: str,
        confidence_threshold: float = 0.5,
        img_size: int = 640,
        iou_threshold: float = 0.45,
        device: Optional[str] = None,
    ):
        """
        Initialize the PPE detector
        
        Args:
            model_path: Path to the trained YOLOv8 model
            confidence_threshold: Minimum confidence for detections
        """
        self.confidence_threshold = confidence_threshold
        self.imgsz = img_size
        self.iou_threshold = iou_threshold

        # Device selection
        if device:
            self.device = device
        else:
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"

        # Default class names/colors; will be overridden by model metadata if available
        self.class_names = ['hard_hat', 'safety_vest', 'safety_glasses', 'person']
        self.required_ppe = ['hard_hat', 'safety_vest']  # Safety glasses optional for now
        self.colors = {
            'hard_hat': (0, 255, 0),      # Green
            'safety_vest': (255, 0, 0),   # Blue
            'safety_glasses': (0, 0, 255), # Red
            'person': (255, 255, 0)       # Cyan
        }
        
        # Load the model
        try:
            from ultralytics import YOLO
            self.model = YOLO(model_path)
            logger.info(f"✅ Model loaded successfully: {model_path}")
            # Use class names from the model to avoid mismatches
            try:
                if hasattr(self.model, "names") and isinstance(self.model.names, (dict, list)):
                    if isinstance(self.model.names, dict):
                        # Ensure sorted by class id
                        self.class_names = [self.model.names[i] for i in sorted(self.model.names.keys())]
                    else:
                        self.class_names = list(self.model.names)
                    logger.info(f"🧭 Classes from model: {self.class_names}")
            except Exception as e:
                logger.warning(f"⚠️ Could not read class names from model: {e}")
        except Exception as e:
            logger.error(f"❌ Failed to load model: {e}")
            raise
        
        # Performance tracking
        self.fps_counter = deque(maxlen=30)
        self.detection_history = deque(maxlen=10)
        
        # Alert system
        self.violation_frames = 0
        self.alert_cooldown = 0
        self.alert_duration = 60  # frames (2 seconds at 30 FPS)
        
    def detect_ppe(self, frame: np.ndarray) -> Dict:
        """
        Detect PPE items in a frame
        
        Args:
            frame: Input image frame
            
        Returns:
            Dictionary containing detections and violations
        """
        try:
            # Run inference
            results = self.model(
                frame,
                imgsz=self.imgsz,
                conf=self.confidence_threshold,
                iou=self.iou_threshold,
                device=self.device,
                verbose=False,
            )
            
            detections = {
                'hard_hat': [],
                'safety_vest': [],
                'safety_glasses': [],
                'person': []
            }
            
            # Process results
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get detection info
                        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                        confidence = float(box.conf[0])
                        class_id = int(box.cls[0])
                        # Map class id to name cautiously
                        class_name = self.class_names[class_id] if 0 <= class_id < len(self.class_names) else str(class_id)
                        
                        # Filter by confidence
                        if confidence >= self.confidence_threshold:
                            detections[class_name].append({
                                'bbox': (int(x1), int(y1), int(x2), int(y2)),
                                'confidence': confidence
                            })
            
            return detections
            
        except Exception as e:
            logger.error(f"❌ Detection failed: {e}")
            return {class_name: [] for class_name in self.class_names}
    
    def analyze_violations(self, detections: Dict) -> Dict:
        """
        Analyze PPE violations based on detections
        
        Args:
            detections: Dictionary of detected objects
            
        Returns:
            Dictionary containing violation analysis
        """
        violations = {
            'missing_ppe': [],
            'warnings': [],
            'status': 'compliant'
        }
        
        # Check for persons
        persons = detections['person']
        if not persons:
            return violations  # No person detected, no violations to check
        
        # For each person, check required PPE
        for person in persons:
            person_bbox = person['bbox']
            person_center = (
                (person_bbox[0] + person_bbox[2]) // 2,
                (person_bbox[1] + person_bbox[3]) // 2
            )
            
            # Check if person has required PPE
            has_hat = self._check_ppe_proximity(detections['hard_hat'], person_center, person_bbox)
            has_vest = self._check_ppe_proximity(detections['safety_vest'], person_center, person_bbox)
            
            if not has_hat:
                violations['missing_ppe'].append('hard_hat')
            if not has_vest:
                violations['missing_ppe'].append('safety_vest')
            
            # Optional: Check for safety glasses
            has_glasses = self._check_ppe_proximity(detections['safety_glasses'], person_center, person_bbox)
            if not has_glasses:
                violations['warnings'].append('safety_glasses')
        
        # Update status
        if violations['missing_ppe']:
            violations['status'] = 'violation'
        elif violations['warnings']:
            violations['status'] = 'warning'
        
        return violations
    
    def _check_ppe_proximity(self, ppe_detections: List, person_center: Tuple, person_bbox: Tuple) -> bool:
        """
        Check if PPE items are close to the person
        
        Args:
            ppe_detections: List of PPE detections
            person_center: Center point of person
            person_bbox: Bounding box of person
            
        Returns:
            True if PPE is close to person
        """
        if not ppe_detections:
            return False
        
        person_width = person_bbox[2] - person_bbox[0]
        person_height = person_bbox[3] - person_bbox[1]
        max_distance = max(person_width, person_height) * 0.6
        
        for ppe in ppe_detections:
            ppe_bbox = ppe['bbox']
            ppe_center = (
                (ppe_bbox[0] + ppe_bbox[2]) // 2,
                (ppe_bbox[1] + ppe_bbox[3]) // 2
            )
            
            # Calculate distance
            distance = np.sqrt(
                (person_center[0] - ppe_center[0])**2 + 
                (person_center[1] - ppe_center[1])**2
            )
            
            if distance <= max_distance:
                return True
        
        return False
    
    def draw_detections(self, frame: np.ndarray, detections: Dict, violations: Dict) -> np.ndarray:
        """
        Draw detections and violations on the frame
        
        Args:
            frame: Input frame
            detections: Detection results
            violations: Violation analysis
            
        Returns:
            Annotated frame
        """
        annotated_frame = frame.copy()
        
        # Draw detections
        for class_name, objects in detections.items():
            color = self.colors.get(class_name, (0, 255, 255))
            for obj in objects:
                bbox = obj['bbox']
                confidence = obj['confidence']
                
                # Draw bounding box
                cv2.rectangle(annotated_frame, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
                
                # Draw label
                label = f"{class_name}: {confidence:.2f}"
                label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                cv2.rectangle(annotated_frame, (bbox[0], bbox[1] - label_size[1] - 10), 
                             (bbox[0] + label_size[0], bbox[1]), color, -1)
                cv2.putText(annotated_frame, label, (bbox[0], bbox[1] - 5), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        # Draw violation alerts
        if violations['status'] == 'violation':
            self._draw_violation_alert(annotated_frame, violations['missing_ppe'])
        elif violations['status'] == 'warning':
            self._draw_warning_alert(annotated_frame, violations['warnings'])
        else:
            self._draw_compliant_status(annotated_frame)
        
        # Draw performance info
        self._draw_performance_info(annotated_frame)
        
        return annotated_frame
    
    def _draw_violation_alert(self, frame: np.ndarray, missing_ppe: List):
        """Draw violation alert overlay"""
        # Red background overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 100), (0, 0, 255), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # Alert text
        alert_text = f"VIOLATION: Missing {', '.join(missing_ppe)}"
        text_size = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1.5, 3)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        cv2.putText(frame, alert_text, (text_x, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 255, 255), 3)
        
        # Blinking effect
        if self.violation_frames % 30 < 15:
            cv2.putText(frame, "⚠️ PPE VIOLATION DETECTED ⚠️", (text_x - 50, 90), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    def _draw_warning_alert(self, frame: np.ndarray, warnings: List):
        """Draw warning alert overlay"""
        # Yellow background overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 80), (0, 255, 255), -1)
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        
        # Warning text
        warning_text = f"Warning: Consider wearing {', '.join(warnings)}"
        text_size = cv2.getTextSize(warning_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        cv2.putText(frame, warning_text, (text_x, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    
    def _draw_compliant_status(self, frame: np.ndarray):
        """Draw compliant status overlay"""
        # Green background overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (frame.shape[1], 60), (0, 255, 0), -1)
        cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
        
        # Compliant text
        compliant_text = "✅ PPE COMPLIANT"
        text_size = cv2.getTextSize(compliant_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        cv2.putText(frame, compliant_text, (text_x, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    def _draw_performance_info(self, frame: np.ndarray):
        """Draw performance information"""
        # Calculate FPS
        if len(self.fps_counter) > 1:
            fps = len(self.fps_counter) / (self.fps_counter[-1] - self.fps_counter[0])
        else:
            fps = 0
        
        # Performance text
        info_text = f"FPS: {fps:.1f} | Confidence: {self.confidence_threshold:.2f}"
        cv2.putText(frame, info_text, (10, frame.shape[0] - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Detection count
        detection_count = sum(len(detections) for detections in self.detection_history[-1].values()) if self.detection_history else 0
        count_text = f"Detections: {detection_count}"
        cv2.putText(frame, count_text, (10, frame.shape[0] - 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def process_video_stream(self, source: str = "0", output_path: Optional[str] = None):
        """
        Process video stream in real-time
        
        Args:
            source: Video source (0 for webcam, or video file path)
            output_path: Optional path to save output video
        """
        logger.info(f"🎥 Starting video stream from: {source}")
        
        # Open video capture
        if source.isdigit():
            cap = cv2.VideoCapture(int(source))
        else:
            cap = cv2.VideoCapture(source)
        
        if not cap.isOpened():
            logger.error(f"❌ Failed to open video source: {source}")
            return
        
        # Get video properties
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        logger.info(f"📹 Video properties: {width}x{height} @ {fps} FPS")
        
        # Setup video writer if output path specified
        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
            logger.info(f"💾 Output video will be saved to: {output_path}")
        
        # Processing loop
        frame_count = 0
        start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.info("📹 End of video stream")
                    break
                
                # Update FPS counter
                self.fps_counter.append(time.time())
                
                # Detect PPE
                detections = self.detect_ppe(frame)
                self.detection_history.append(detections)
                
                # Analyze violations
                violations = self.analyze_violations(detections)
                
                # Update violation counter
                if violations['status'] == 'violation':
                    self.violation_frames += 1
                else:
                    self.violation_frames = 0
                
                # Draw results
                annotated_frame = self.draw_detections(frame, detections, violations)
                
                # Write to output video
                if writer:
                    writer.write(annotated_frame)
                
                # Display frame
                cv2.imshow('PPE Detection System', annotated_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    logger.info("👋 Quitting...")
                    break
                elif key == ord('s'):
                    # Save current frame
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    filename = f"ppe_detection_{timestamp}.jpg"
                    cv2.imwrite(filename, annotated_frame)
                    logger.info(f"📸 Screenshot saved: {filename}")
                
                frame_count += 1
                
                # Log every 30 frames
                if frame_count % 30 == 0:
                    elapsed = time.time() - start_time
                    current_fps = frame_count / elapsed
                    logger.info(f"📊 Processed {frame_count} frames, FPS: {current_fps:.1f}")
        
        except KeyboardInterrupt:
            logger.info("⏹️ Interrupted by user")
        
        finally:
            # Cleanup
            cap.release()
            if writer:
                writer.release()
            cv2.destroyAllWindows()
            
            # Final statistics
            total_time = time.time() - start_time
            avg_fps = frame_count / total_time if total_time > 0 else 0
            logger.info(f"📈 Final stats: {frame_count} frames in {total_time:.1f}s, Avg FPS: {avg_fps:.1f}")

def find_latest_model():
    """Find the latest trained model"""
    runs_dir = Path(".")
    model_dirs = list(runs_dir.glob("ppe_detection_*"))
    
    if not model_dirs:
        logger.error("No training runs found")
        return None
    
    # Get the latest directory
    latest_dir = max(model_dirs, key=lambda x: x.stat().st_mtime)
    best_model_path = latest_dir / "train" / "weights" / "best.pt"
    
    if not best_model_path.exists():
        logger.error(f"Best model not found in {latest_dir}")
        return None
    
    return str(best_model_path)

def main():
    """Main function"""
    parser = argparse.ArgumentParser(description="Real-time PPE Detection System")
    parser.add_argument("--source", type=str, default="0", 
                       help="Video source (0 for webcam, or video file path)")
    parser.add_argument("--model", type=str, default=None,
                       help="Path to trained model (auto-detected if not specified)")
    parser.add_argument("--confidence", type=float, default=0.5,
                       help="Confidence threshold for detections")
    parser.add_argument("--imgsz", type=int, default=640,
                        help="Inference image size (e.g. 640, 960, 1280)")
    parser.add_argument("--iou", type=float, default=0.45,
                        help="IOU threshold for NMS")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to run on: cpu, cuda, or mps")
    parser.add_argument("--output", type=str, default=None,
                       help="Output video path (optional)")
    
    args = parser.parse_args()
    
    # Find model if not specified
    model_path = args.model
    if not model_path:
        model_path = find_latest_model()
        if not model_path:
            logger.error("❌ No model found. Please train a model first or specify --model")
            return 1
    
    logger.info("🚀 Starting Phase 4: Real-time PPE Detection")
    logger.info(f"📦 Using model: {model_path}")
    logger.info(f"🎯 Confidence threshold: {args.confidence}")
    logger.info(f"🖼️  Image size: {args.imgsz}")
    logger.info(f"🔗 IOU threshold: {args.iou}")
    logger.info(f"🖥️  Device: {args.device or 'auto'}")
    logger.info(f"📹 Video source: {args.source}")
    
    try:
        # Initialize detector
        detector = PPEDetector(
            model_path,
            confidence_threshold=args.confidence,
            img_size=args.imgsz,
            iou_threshold=args.iou,
            device=args.device,
        )
        
        # Process video stream
        detector.process_video_stream(args.source, args.output)
        
        logger.info("✅ Real-time detection completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"❌ Real-time detection failed: {e}")
        return 1

if __name__ == "__main__":
    exit(main()) 