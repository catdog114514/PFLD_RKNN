#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Export checkpoint from .pth.tar format to standalone .pth model files.
This script loads a training checkpoint and saves the model weights separately.
"""

import torch
import sys
from pathlib import Path

def export_checkpoint(checkpoint_path, output_dir):
    """
    Load a checkpoint file and export model weights to separate .pth files.
    
    Args:
        checkpoint_path: Path to the checkpoint.pth.tar file
        output_dir: Directory to save the exported .pth files
    """
    # Load checkpoint
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Create output directory if it doesn't exist
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Extract and save pfld_backbone weights
    if 'pfld_backbone' in checkpoint:
        backbone_path = output_dir / 'pfld_backbone.pth'
        torch.save(checkpoint['pfld_backbone'], str(backbone_path))
        print(f"Saved PFLD backbone to: {backbone_path}")
    else:
        print("Warning: 'pfld_backbone' not found in checkpoint")
    
    # Extract and save auxiliarynet weights
    if 'auxiliarynet' in checkpoint:
        aux_path = output_dir / 'auxiliarynet.pth'
        torch.save(checkpoint['auxiliarynet'], str(aux_path))
        print(f"Saved auxiliary network to: {aux_path}")
    else:
        print("Warning: 'auxiliarynet' not found in checkpoint")
    
    # Save epoch info if available
    if 'epoch' in checkpoint:
        print(f"Checkpoint epoch: {checkpoint['epoch']}")
    
    # Also save a combined model file with both weights
    combined_path = output_dir / 'models.pth'
    torch.save({
        'pfld_backbone': checkpoint.get('pfld_backbone'),
        'auxiliarynet': checkpoint.get('auxiliarynet'),
        'epoch': checkpoint.get('epoch')
    }, str(combined_path))
    print(f"Saved combined models to: {combined_path}")
    
    print("\nExport completed successfully!")

if __name__ == '__main__':
    # Default paths
    checkpoint_path = 'PFLD-pytorch/checkpoint/snapshot/checkpoint.pth.tar'
    output_dir = 'PFLD-pytorch/output'
    
    # Allow command line override
    if len(sys.argv) >= 2:
        checkpoint_path = sys.argv[1]
    if len(sys.argv) >= 3:
        output_dir = sys.argv[2]
    
    export_checkpoint(checkpoint_path, output_dir)