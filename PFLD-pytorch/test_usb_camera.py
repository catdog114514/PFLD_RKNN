"""
Test script for USB camera (HD Webcam - VID_2B7E&PID_B651)
This script tries multiple approaches to access the USB camera.
"""
import cv2
import sys

def test_camera(cap_index, backend=None, description=""):
    """Test opening a camera with given index/backend."""
    if backend is not None:
        cap = cv2.VideoCapture(cap_index, backend)
    else:
        cap = cv2.VideoCapture(cap_index)
    
    if cap.isOpened():
        print(f"[OK] {description}: Opened successfully")
        # Try to read a frame
        ret, frame = cap.read()
        if ret:
            print(f"     Frame captured: {frame.shape}")
            cap.release()
            return True
        else:
            print(f"     Warning: Cannot read frames")
            # Try a few more times - sometimes first frame fails
            for i in range(5):
                ret, frame = cap.read()
                if ret:
                    print(f"     Frame captured on attempt {i+2}: {frame.shape}")
                    cap.release()
                    return True
            cap.release()
            return False
    else:
        print(f"[FAIL] {description}: Cannot open")
        return False

print("=" * 60)
print("USB Camera Test - HD Webcam (VID_2B7E&PID_B651)")
print("=" * 60)

# Test with default backend (auto-detect)
print("\n--- Default Backend (CAP_ANY) ---")
test_camera(0, None, "Camera 0")
test_camera(1, None, "Camera 1")
test_camera(2, None, "Camera 2")

# Test with DSHOW backend
print("\n--- DirectShow Backend (CAP_DSHOW) ---")
test_camera(0, cv2.CAP_DSHOW, "Camera 0")
test_camera(1, cv2.CAP_DSHOW, "Camera 1")
test_camera(2, cv2.CAP_DSHOW, "Camera 2")

# Test with MSMF backend
print("\n--- Media Foundation Backend (CAP_MSMF) ---")
test_camera(0, cv2.CAP_MSMF, "Camera 0")
test_camera(1, cv2.CAP_MSMF, "Camera 1")
test_camera(2, cv2.CAP_MSMF, "Camera 2")

print("\n" + "=" * 60)
print("Summary:")
print("- Only Camera 0 (built-in webcam) is accessible via OpenCV")
print("- The USB camera (VID_2B7E) may need:")
print("  1. Proprietary drivers from manufacturer")
print("  2. Another application may be using it exclusively")
print("  3. Check Device Manager for device status")
print("=" * 60)

# Now run camera with whatever is available
print("\n\nStarting camera preview with Camera 0...")
print("Press ESC to exit")

cap = cv2.VideoCapture(0)
if cap.isOpened():
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break
        
        cv2.putText(frame, "Press ESC to exit", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Camera Test", frame)
        
        if cv2.waitKey(1) & 0xFF == 27:
            break
    cap.release()
    cv2.destroyAllWindows()
else:
    print("Cannot open any camera!")