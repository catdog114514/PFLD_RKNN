#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test ONNX model on WFLW test dataset
Compare ONNX output with PyTorch output format
"""

import argparse
import time
import numpy as np
import onnxruntime as ort
from scipy.integrate import simpson

from torch.utils.data import DataLoader
from torchvision import transforms
from dataset.datasets import WLFWDatasets

def compute_nme(preds, target):
    """ preds/target:: numpy array, shape is (N, L, 2)
        N: batchsize L: num of landmark 
    """
    N = preds.shape[0]
    L = preds.shape[1]
    rmse = np.zeros(N)

    for i in range(N):
        pts_pred, pts_gt = preds[i, ], target[i, ]
        if L == 98:
            interocular = np.linalg.norm(pts_gt[60, ] - pts_gt[72, ])
        elif L == 196:  # Handle raw coordinates (98 points * 2)
            interocular = np.linalg.norm(pts_gt[60*2:60*2+2] - pts_gt[72*2:72*2+2])
        else:
            print(f"Warning: L={L} landmarks")
            interocular = np.linalg.norm(pts_gt[60, ] - pts_gt[72, ]) if L >= 98 else 34.0
        rmse[i] = np.sum(np.linalg.norm(pts_pred - pts_gt,
                                        axis=1)) / (interocular * L)
    return rmse

def compute_auc(errors, failureThreshold, step=0.0001, showCurve=False):
    nErrors = len(errors)
    xAxis = list(np.arange(0., failureThreshold + step, step))
    ced = [float(np.count_nonzero([errors <= x])) / nErrors for x in xAxis]
    AUC = simpson(ced, x=xAxis) / failureThreshold
    failureRate = 1. - ced[-1]
    return AUC, failureRate

def main(args):
    # Load ONNX model
    print(f"Loading ONNX model: {args.onnx_model}")
    session = ort.InferenceSession(args.onnx_model, providers=['CPUExecutionProvider'])
    
    print("\n=== ONNX Model Info ===")
    print(f"Inputs:")
    for inp in session.get_inputs():
        print(f"  {inp.name}: shape={inp.shape}")
    print(f"Outputs:")
    for out in session.get_outputs():
        print(f"  {out.name}: shape={out.shape}")
    
    # Get input name
    input_name = session.get_inputs()[0].name
    
    # Find the landmark output (should be 196 values)
    output_name = None
    for out in session.get_outputs():
        if len(out.shape) == 2 and out.shape[1] == 196:
            output_name = out.name
            break
    
    if output_name is None:
        # Fallback to first output
        output_name = session.get_outputs()[0].name
    
    print(f"Using input: {input_name}, output: {output_name}")
    print("========================\n")
    
    # Load dataset
    transform = transforms.Compose([transforms.ToTensor()])
    wlfw_val_dataset = WLFWDatasets(args.test_dataset, transform)
    wlfw_val_dataloader = DataLoader(wlfw_val_dataset,
                                     batch_size=1,
                                     shuffle=False,
                                     num_workers=0)
    
    print(f"Test dataset size: {len(wlfw_val_dataset)}")
    
    # Test
    nme_list = []
    cost_time = []
    
    for i, (img, landmark_gt, _, _) in enumerate(wlfw_val_dataloader):
        img_np = img.numpy()  # (1, 3, 112, 112)
        landmark_gt_np = landmark_gt.numpy()
        
        start_time = time.time()
        outputs = session.run([output_name], {input_name: img_np})
        landmarks = outputs[0]  # (1, 196)
        cost_time.append(time.time() - start_time)
        
        # Reshape to (N, 98, 2)
        landmarks = landmarks.reshape(landmarks.shape[0], -1, 2)
        landmark_gt_np = landmark_gt_np.reshape(landmark_gt_np.shape[0], -1, 2)
        
        # Debug: print first few samples
        if i < 3:
            print(f"\n--- Sample {i} ---")
            print(f"Landmark output range: [{landmarks[0].min():.4f}, {landmarks[0].max():.4f}]")
            print(f"First 5 landmarks (x,y): {landmarks[0][:5]}")
            print(f"GT first 5 landmarks (x,y): {landmark_gt_np[0][:5]}")
        
        nme_temp = compute_nme(landmarks, landmark_gt_np)
        for item in nme_temp:
            nme_list.append(item)
        
        if (i + 1) % 100 == 0:
            print(f"Processed {i+1}/{len(wlfw_val_dataset)} images, current NME: {np.mean(nme_list):.4f}")
    
    # Results
    print('\n' + '='*50)
    print('ONNX Model Test Results')
    print('='*50)
    print(f'NME: {np.mean(nme_list):.4f}')
    
    failureThreshold = 0.1
    auc, failure_rate = compute_auc(nme_list, failureThreshold)
    print(f'AUC @ {failureThreshold} failureThreshold: {auc:.4f}')
    print(f'Failure rate: {failure_rate:.4f}')
    print(f'Inference time: {np.mean(cost_time)*1000:.2f} ms')
    print('='*50)

def parse_args():
    parser = argparse.ArgumentParser(description='Test ONNX Model')
    parser.add_argument('--onnx_model',
                        default='./output/pfld-sim.onnx',
                        type=str)
    parser.add_argument('--test_dataset',
                        default='./data/test_data/list.txt',
                        type=str)
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    args = parse_args()
    main(args)