import cv2

# Found camera: HD Webcam
# DeviceID: USB\VID_2B7E&PID_B651&MI_00\7&1BBEF88F&0&0000

print("=== Trying to open HD Webcam via DirectShow device path ===\n")

# Try different device path formats
device_paths = [
    # Format 1: Full device path
    "@device_pnp:\\\\?\\usb#vid_2b7e&pid_b651&mi_00\\7&1bbef88f&0&0000#{65e8773d-8f56-11d0-a3b9-00a0c9223196}\\global",
    # Format 2: Simplified path
    "@device_pnp:\\\\?\\usb#vid_2b7e&pid_b651&mi_00\\7&1bbef88f&0&0000",
    # Format 3: Just the device GUID part
    "{65e8773d-8f56-11d0-a3b9-00a0c9223196}\\global",
]

for path in device_paths:
    print(f"Trying: {path}")
    try:
        cap = cv2.VideoCapture(path, cv2.CAP_DSHOW)
        if cap.isOpened():
            ret, frame = cap.read()
            if ret:
                print(f"  SUCCESS! Camera opened and can read frames.")
                print(f"  Frame size: {frame.shape}")
            else:
                print(f"  Opened but cannot read frames.")
            cap.release()
        else:
            print(f"  Failed to open.")
    except Exception as e:
        print(f"  Error: {e}")
    print()

# Also try by device name
print("=== Trying by device name 'HD Webcam' ===")
try:
    # DirectShow can also open by friendly name
    cap = cv2.VideoCapture("HD Webcam", cv2.CAP_DSHOW)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"  SUCCESS! Camera opened by name.")
            print(f"  Frame size: {frame.shape}")
        else:
            print(f"  Opened but cannot read.")
        cap.release()
    else:
        print(f"  Failed to open by name.")
except Exception as e:
    print(f"  Error: {e}")