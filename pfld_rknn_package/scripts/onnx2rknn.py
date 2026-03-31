# -*- coding: utf-8 -*-
"""
Convert ONNX model to RKNN for Rockchip NPU (RV1126)
Supports INT8 quantization for improved performance
"""

import argparse
from rknn.api import RKNN
import os

DATASET_PATH = './calib_dataset/calib_dataset.txt'

def parse_args():
    parser = argparse.ArgumentParser(description='ONNX to RKNN conversion')
    parser.add_argument('--onnx_model', 
                        default='./models/pfld-sim.onnx',
                        help='Path to input ONNX model')
    parser.add_argument('--rknn_model', 
                        default='./models/pfld_int8.rknn',
                        help='Path to output RKNN model')
    parser.add_argument('--dataset', 
                        default=DATASET_PATH,
                        help='Path to calibration dataset for quantization')
    parser.add_argument('--do_quantization', 
                        default=True,
                        type=bool,
                        help='Whether to do INT8 quantization')
    args = parser.parse_args()
    return args

def main(args):
    # Create RKNN object
    rknn = RKNN(verbose=True)
    
    # Configure target platform
    print("--> Configuring target platform: RV1126")
    rknn.config(
        target_platform='rv1126',
        optimization_level=3,
        quant_config={
            'enable': args.do_quantization,
            'weight_quantize': args.do_quantization,
            'activation_quantize': args.do_quantization,
        }
    )
    
    # Load ONNX model
    print(f"--> Loading ONNX model: {args.onnx_model}")
    ret = rknn.load_onnx(model=args.onnx_model)
    if ret != 0:
        print("Load ONNX model failed!")
        return
    print("ONNX model loaded successfully")
    
    # Build model
    print("--> Building model with INT8 quantization")
    print(f"--> Using calibration dataset: {args.dataset}")
    ret = rknn.build(
        do_quantization=True,
        dataset=args.dataset
    )
    
    if ret != 0:
        print("Build model failed!")
        return
    print("Model built successfully")
    
    # Export RKNN model
    print(f"--> Exporting RKNN model to: {args.rknn_model}")
    ret = rknn.export_rknn(args.rknn_model)
    if ret != 0:
        print("Export RKNN model failed!")
        return
    print(f"RKNN model exported successfully: {args.rknn_model}")
    
    # Release resources
    rknn.release()
    
    print("\n" + "="*50)
    print("Conversion completed successfully!")
    print("="*50)

if __name__ == '__main__':
    args = parse_args()
    main(args)