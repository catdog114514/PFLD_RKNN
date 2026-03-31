# -*- coding: utf-8 -*-
"""
Convert ONNX model to RKNN for Rockchip NPU (RV1126)
"""

import argparse
from rknn.api import RKNN
import os

DATASET_PATH = './calib_dataset.txt'

def parse_args():
    parser = argparse.ArgumentParser(description='ONNX to RKNN conversion')
    parser.add_argument('--onnx_model', 
                        default='./output/pfld_epoch_40-sim.onnx',
                        help='Path to input ONNX model')
    parser.add_argument('--rknn_model', 
                        default='./output/pfld_epoch_40.rknn',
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

def create_calib_dataset(dataset_path):
    """Create calibration dataset file if not exists"""
    if not os.path.exists(dataset_path):
        # Create a sample dataset file with image paths
        # User should replace this with actual calibration images
        sample_images = []
        img_dir = './data/test_data/imgs'
        if os.path.exists(img_dir):
            for img_name in os.listdir(img_dir)[:20]:  # Use first 20 images
                if img_name.endswith('.png') or img_name.endswith('.jpg'):
                    sample_images.append(os.path.join(img_dir, img_name))
        
        with open(dataset_path, 'w') as f:
            for img_path in sample_images:
                f.write(img_path + '\n')
        print(f"Created calibration dataset file: {dataset_path}")
        print(f"Number of calibration images: {len(sample_images)}")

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
    print("--> Building model")
    if args.do_quantization:
        create_calib_dataset(args.dataset)
        print(f"--> Using calibration dataset: {args.dataset}")
        ret = rknn.build(
            do_quantization=True,
            dataset=args.dataset
        )
    else:
        ret = rknn.build(do_quantization=False)
    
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