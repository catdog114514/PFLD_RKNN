#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PFLD ONNX Model Camera Inference
Uses ONNX Runtime to run the pfld-sim.onnx model with real-time camera input
"""

import argparse
import numpy as np
import cv2
import onnxruntime as ort
from mtcnn.detector import detect_faces

def main(args):
    camera_id = args.camera_id
    onnx_model_path = args.onnx_model
    
    # Load ONNX model
    print(f"Loading ONNX model: {onnx_model_path}")
    session = ort.InferenceSession(onnx_model_path, providers=['CPUExecutionProvider'])
    
    # Get model input/output info
    input_name = session.get_inputs()[0].name
    
    # Find the landmark output (shape should be [1, 196])
    output_name = None
    for out in session.get_outputs():
        if len(out.shape) == 2 and out.shape[1] == 196:
            output_name = out.name
            break
    
    if output_name is None:
        # Fallback to first output with 196 elements
        for out in session.get_outputs():
            if len(out.shape) == 2:
                output_name = out.name
                break
    
    if output_name is None:
        output_name = session.get_outputs()[0].name
    
    print(f"Input: {input_name}, Output: {output_name}")
    
    # Open camera
    cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(camera_id)
    
    print("Camera opened. Press ESC to exit.")
    
    while True:
        ret, img = cap.read()
        if not ret:
            break
            
        height, width = img.shape[:2]
        
        # Detect faces using MTCNN
        bounding_boxes, landmarks = detect_faces(img)
        
        for box in bounding_boxes:
            x1, y1, x2, y2 = (box[:4] + 0.5).astype(np.int32)
            
            w = x2 - x1 + 1
            h = y2 - y1 + 1
            cx = x1 + w // 2
            cy = y1 + h // 2
            
            size = int(max([w, h]) * 1.1)
            x1_new = cx - size // 2
            x2_new = x1_new + size
            y1_new = cy - size // 2
            y2_new = y1_new + size
            
            x1_new = max(0, x1_new)
            y1_new = max(0, y1_new)
            x2_new = min(width, x2_new)
            y2_new = min(height, y2_new)
            
            edx1 = max(0, -x1_new)
            edy1 = max(0, -y1_new)
            edx2 = max(0, x2_new - width)
            edy2 = max(0, y2_new - height)
            
            # Crop and resize face
            cropped = img[y1_new:y2_new, x1_new:x2_new]
            if (edx1 > 0 or edy1 > 0 or edx2 > 0 or edy2 > 0):
                cropped = cv2.copyMakeBorder(cropped, edy1, edy2, edx1, edx2,
                                             cv2.BORDER_CONSTANT, 0)
            
            # Preprocess for ONNX model
            input_img = cv2.resize(cropped, (112, 112))
            input_img = cv2.cvtColor(input_img, cv2.COLOR_BGR2RGB)
            input_img = input_img.astype(np.float32) / 255.0
            input_img = np.transpose(input_img, (2, 0, 1))  # HWC to CHW
            input_img = np.expand_dims(input_img, axis=0)  # Add batch dimension
            
            # Run inference
            outputs = session.run([output_name], {input_name: input_img})
            pre_landmark = outputs[0].reshape(-1, 2)
            
            # Convert from normalized coordinates (0-1 based on 112x112) to pixel coordinates
            # Model output is based on 112x112 input, so multiply by 112 first
            pre_landmark = pre_landmark * 112
            
            # Scale to the actual face box size
            pre_landmark = pre_landmark * (size / 112.0)
            
            # Apply border offset and position offset
            pre_landmark = pre_landmark - [edx1, edy1] + [x1_new, y1_new]
            
            # Draw landmarks
            for (x, y) in pre_landmark.astype(np.int32):
                cv2.circle(img, (x, y), 1, (0, 0, 255), -1)
        
        # Show result
        cv2.imshow('PFLD ONNX Landmark Detection', img)
        if cv2.waitKey(10) == 27:
            break
    
    cap.release()
    cv2.destroyAllWindows()

def parse_args():
    parser = argparse.ArgumentParser(description='PFLD ONNX Camera Inference')
    parser.add_argument('--onnx_model',
                        default='./output/pfld-sim.onnx',
                        type=str,
                        help='Path to ONNX model')
    parser.add_argument('--camera_id',
                        default=0,
                        type=int,
                        help='Camera device ID (0 for default)')
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)