#!/usr/bin/env python3
"""
Test script to verify all libraries are installed and working correctly
"""

def test_imports():
    """Test importing all required libraries"""
    print("Testing library imports...")
    
    try:
        import cv2
        print(f"✅ OpenCV version: {cv2.__version__}")
    except ImportError as e:
        print(f"❌ OpenCV import failed: {e}")
        return False
    
    try:
        import ultralytics
        print(f"✅ Ultralytics version: {ultralytics.__version__}")
    except ImportError as e:
        print(f"❌ Ultralytics import failed: {e}")
        return False
    
    try:
        import numpy as np
        print(f"✅ NumPy version: {np.__version__}")
    except ImportError as e:
        print(f"❌ NumPy import failed: {e}")
        return False
    
    try:
        import torch
        print(f"✅ PyTorch version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")
    except ImportError as e:
        print(f"❌ PyTorch import failed: {e}")
        return False
    
    try:
        import yaml
        print("✅ PyYAML imported successfully")
    except ImportError as e:
        print(f"❌ PyYAML import failed: {e}")
        return False
    
    return True

def test_yolo_model():
    """Test loading a YOLOv8 model"""
    print("\nTesting YOLOv8 model loading...")
    
    try:
        from ultralytics import YOLO
        
        # Try to load a pre-trained model
        model = YOLO('yolov8n.pt')
        print("✅ YOLOv8n model loaded successfully")
        
        # Test basic inference
        import numpy as np
        test_image = np.random.randint(0, 255, (640, 640, 3), dtype=np.uint8)
        results = model(test_image, verbose=False)
        print("✅ YOLOv8 inference test passed")
        
        return True
    except Exception as e:
        print(f"❌ YOLOv8 test failed: {e}")
        return False

def test_opencv():
    """Test OpenCV functionality"""
    print("\nTesting OpenCV functionality...")
    
    try:
        import cv2
        import numpy as np
        
        # Test basic OpenCV operations
        test_image = np.random.randint(0, 255, (100, 100, 3), dtype=np.uint8)
        
        # Test image operations
        gray = cv2.cvtColor(test_image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(test_image, (5, 5), 0)
        
        print("✅ OpenCV basic operations test passed")
        return True
    except Exception as e:
        print(f"❌ OpenCV test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("=" * 50)
    print("PPE Detection System - Installation Test")
    print("=" * 50)
    
    # Test imports
    imports_ok = test_imports()
    
    if imports_ok:
        # Test YOLO
        yolo_ok = test_yolo_model()
        
        # Test OpenCV
        opencv_ok = test_opencv()
        
        print("\n" + "=" * 50)
        if imports_ok and yolo_ok and opencv_ok:
            print("🎉 All tests passed! Your environment is ready for PPE detection development.")
        else:
            print("⚠️  Some tests failed. Please check the error messages above.")
        print("=" * 50)
    else:
        print("\n❌ Import tests failed. Please check your installation.")

if __name__ == "__main__":
    main() 