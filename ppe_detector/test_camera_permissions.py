#!/usr/bin/env python3
"""
Camera Permission Test
Simple script to test camera access and troubleshoot permissions
"""

import cv2
import sys
import time

def test_camera_permissions():
    """Test camera permissions with detailed error reporting"""
    print("🔍 Testing Camera Permissions on macOS")
    print("=" * 50)
    
    # Test different camera indices
    for i in range(4):
        print(f"\n📹 Testing Camera {i}...")
        
        try:
            cap = cv2.VideoCapture(i)
            
            if not cap.isOpened():
                print(f"   ❌ Camera {i}: Failed to open")
                continue
            
            # Try to read a frame
            ret, frame = cap.read()
            if not ret:
                print(f"   ❌ Camera {i}: Opened but can't read frames")
                cap.release()
                continue
            
            # Success!
            height, width = frame.shape[:2]
            print(f"   ✅ Camera {i}: SUCCESS!")
            print(f"      Resolution: {width}x{height}")
            
            # Show the frame briefly
            cv2.imshow(f'Camera {i} Test', frame)
            print(f"      Press any key to continue...")
            cv2.waitKey(2000)  # Wait 2 seconds
            cv2.destroyAllWindows()
            
            cap.release()
            
        except Exception as e:
            print(f"   ❌ Camera {i}: Error - {e}")
    
    print("\n" + "=" * 50)
    print("🔧 Troubleshooting Tips:")
    print("1. Check System Preferences → Security & Privacy → Camera")
    print("2. Make sure Terminal/IDE has camera permissions")
    print("3. Try restarting your terminal/IDE after granting permissions")
    print("4. Check if camera is being used by another app")
    print("5. Try disconnecting/reconnecting USB camera if external")

def test_specific_camera(camera_index):
    """Test a specific camera index"""
    print(f"🎥 Testing Camera {camera_index} specifically...")
    
    try:
        cap = cv2.VideoCapture(camera_index)
        
        if not cap.isOpened():
            print(f"❌ Camera {camera_index}: Failed to open")
            return False
        
        # Try to read a frame
        ret, frame = cap.read()
        if not ret:
            print(f"❌ Camera {camera_index}: Opened but can't read frames")
            cap.release()
            return False
        
        # Success!
        height, width = frame.shape[:2]
        print(f"✅ Camera {camera_index}: SUCCESS!")
        print(f"   Resolution: {width}x{height}")
        
        # Show live feed for 5 seconds
        print(f"   Showing live feed for 5 seconds...")
        start_time = time.time()
        
        while time.time() - start_time < 5:
            ret, frame = cap.read()
            if not ret:
                break
            
            cv2.imshow(f'Camera {camera_index} Live', frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cv2.destroyAllWindows()
        cap.release()
        return True
        
    except Exception as e:
        print(f"❌ Camera {camera_index}: Error - {e}")
        return False

def main():
    """Main function"""
    if len(sys.argv) > 1:
        # Test specific camera
        try:
            camera_index = int(sys.argv[1])
            test_specific_camera(camera_index)
        except ValueError:
            print("❌ Invalid camera index. Please provide a number.")
    else:
        # Test all cameras
        test_camera_permissions()

if __name__ == "__main__":
    main() 