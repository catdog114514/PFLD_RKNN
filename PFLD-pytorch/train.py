#!/usr/bin/env python3
#-*- coding:utf-8 -*-

import argparse
import logging
from pathlib import Path
import time
import os

import numpy as np
import torch

from torch.utils import data
from torch.utils.data import DataLoader
import torchvision
from torchvision import datasets, transforms
import torchvision.utils as vutils
from tensorboardX import SummaryWriter

from dataset.datasets import WLFWDatasets
from models.pfld import PFLDInference, AuxiliaryNet
from pfld.loss import PFLDLoss
from pfld.utils import AverageMeter

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def print_args(args):
    for arg in vars(args):
        s = arg + ': ' + str(getattr(args, arg))
        logging.info(s)


def save_checkpoint(state, filename='checkpoint.pth.tar'):
    torch.save(state, filename)
    logging.info('Save checkpoint to {0:}'.format(filename))


def str2bool(v):
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected')


def train(train_loader, pfld_backbone, auxiliarynet, criterion, optimizer, epoch):
    losses = AverageMeter()
    # 【必须修复】显式开启训练模式
    pfld_backbone.train()
    auxiliarynet.train()

    for img, landmark_gt, attribute_gt, euler_angle_gt in train_loader:
        img = img.to(device)
        attribute_gt = attribute_gt.to(device)
        landmark_gt = landmark_gt.to(device)
        euler_angle_gt = euler_angle_gt.to(device)
        
        features, landmarks = pfld_backbone(img)
        angle = auxiliarynet(features)
        weighted_loss, loss = criterion(attribute_gt, landmark_gt,
                                        euler_angle_gt, angle, landmarks,
                                        args.train_batchsize)
        optimizer.zero_grad()
        weighted_loss.backward()
        
        # 【新增】增加梯度裁剪，防止 Loss 突然爆掉
        torch.nn.utils.clip_grad_norm_(pfld_backbone.parameters(), max_norm=5.0)
        torch.nn.utils.clip_grad_norm_(auxiliarynet.parameters(), max_norm=5.0)
        
        optimizer.step()
        losses.update(loss.item())
        
    logging.info(f'[Epoch {epoch}] Training Loss: {losses.avg:.4f}')
    return weighted_loss, loss


def validate(wlfw_val_dataloader, pfld_backbone, auxiliarynet, criterion):
    pfld_backbone.eval()
    auxiliarynet.eval()
    losses = []
    with torch.no_grad():
        for img, landmark_gt, attribute_gt, euler_angle_gt in wlfw_val_dataloader:
            img = img.to(device)
            attribute_gt = attribute_gt.to(device)
            landmark_gt = landmark_gt.to(device)
            euler_angle_gt = euler_angle_gt.to(device)
            pfld_backbone = pfld_backbone.to(device)
            auxiliarynet = auxiliarynet.to(device)
            _, landmark = pfld_backbone(img)
            loss = torch.mean(torch.sum((landmark_gt - landmark)**2, axis=1))
            losses.append(loss.cpu().numpy())
    print("===> Evaluate:")
    print('Eval set: Average loss: {:.4f} '.format(np.mean(losses)))
    return np.mean(losses)


def main(args):
    # Step 1: parse args config
    logging.basicConfig(
        format=
        '[%(asctime)s] [p%(process)s] [%(pathname)s:%(lineno)d] [%(levelname)s] %(message)s',
        level=logging.INFO,
        handlers=[
            logging.FileHandler(args.log_file, mode='a'),  # Changed to append mode
            logging.StreamHandler()
        ])
    logging.info('='*50)
    logging.info('Training started')
    print_args(args)

    # Step 2: model, criterion, optimizer, scheduler
    pfld_backbone = PFLDInference().to(device)
    auxiliarynet = AuxiliaryNet().to(device)
    criterion = PFLDLoss()
    optimizer = torch.optim.Adam([{
        'params': pfld_backbone.parameters()
    }, {
        'params': auxiliarynet.parameters()
    }],
                                 lr=args.base_lr,
                                 weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', patience=args.lr_patience)
    if args.resume:
        # Handle loading CUDA checkpoints on CPU-only machines
        if torch.cuda.is_available():
            checkpoint = torch.load(args.resume, weights_only=False)
        else:
            checkpoint = torch.load(args.resume, weights_only=False, map_location=torch.device('cpu'))
        auxiliarynet.load_state_dict(checkpoint["auxiliarynet"])
        pfld_backbone.load_state_dict(checkpoint["pfld_backbone"])
        args.start_epoch = checkpoint["epoch"] + 1

    # step 3: data
    # argumetion
    transform = transforms.Compose([transforms.ToTensor()])
    wlfwdataset = WLFWDatasets(args.dataroot, transform)
    dataloader = DataLoader(wlfwdataset,
                            batch_size=args.train_batchsize,
                            shuffle=True,
                            num_workers=args.workers,
                            drop_last=False)

    wlfw_val_dataset = WLFWDatasets(args.val_dataroot, transform)
    wlfw_val_dataloader = DataLoader(wlfw_val_dataset,
                                     batch_size=args.val_batchsize,
                                     shuffle=False,
                                     num_workers=args.workers)

    # step 4: run
    writer = SummaryWriter(args.tensorboard)
    best_val_loss = float('inf')
    epochs_no_improve = 0
    
    try:
        for epoch in range(args.start_epoch, args.end_epoch + 1):
            logging.info(f'=== Epoch {epoch}/{args.end_epoch} ===')
            weighted_train_loss, train_loss = train(dataloader, pfld_backbone,
                                                    auxiliarynet, criterion,
                                                    optimizer, epoch)
            
            val_loss = validate(wlfw_val_dataloader, pfld_backbone, auxiliarynet,
                                criterion)
            logging.info(f'[Epoch {epoch}] Validation Loss: {val_loss:.4f}')
            
            # Save checkpoint for each epoch
            filename = os.path.join(str(args.snapshot),
                                    "checkpoint_epoch_" + str(epoch) + '.pth.tar')
            save_checkpoint(
                {
                    'epoch': epoch,
                    'pfld_backbone': pfld_backbone.state_dict(),
                    'auxiliarynet': auxiliarynet.state_dict(),
                    'optimizer': optimizer.state_dict(),
                }, filename)
            
            # Save best model
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_filename = os.path.join(str(args.snapshot), 'checkpoint_best.pth.tar')
                save_checkpoint({
                    'epoch': epoch,
                    'pfld_backbone': pfld_backbone.state_dict(),
                    'auxiliarynet': auxiliarynet.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_val_loss': best_val_loss,
                }, best_filename)
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            
            scheduler.step(val_loss)
            writer.add_scalar('data/weighted_loss', weighted_train_loss, epoch)
            writer.add_scalars('data/loss', {
                'val loss': val_loss,
                'train loss': train_loss
            }, epoch)
            
            # Early stopping (optional, currently disabled by setting patience very high)
            early_stop_patience = 50  # Stop if no improvement for 50 epochs
            if epochs_no_improve >= early_stop_patience:
                logging.info(f'Early stopping triggered at epoch {epoch} (no improvement for {early_stop_patience} epochs)')
                break
        
        logging.info('Training completed successfully')
    except KeyboardInterrupt:
        logging.info('Training interrupted by user')
        # Save interrupt checkpoint
        interrupt_filename = os.path.join(str(args.snapshot), 'checkpoint_interrupted.pth.tar')
        save_checkpoint({
            'epoch': epoch,
            'pfld_backbone': pfld_backbone.state_dict(),
            'auxiliarynet': auxiliarynet.state_dict(),
            'optimizer': optimizer.state_dict(),
        }, interrupt_filename)
        logging.info(f'Interrupt checkpoint saved to {interrupt_filename}')
    except Exception as e:
        logging.error(f'Training failed with error: {str(e)}', exc_info=True)
        # Save error checkpoint
        error_filename = os.path.join(str(args.snapshot), 'checkpoint_error.pth.tar')
        save_checkpoint({
            'epoch': epoch,
            'pfld_backbone': pfld_backbone.state_dict(),
            'auxiliarynet': auxiliarynet.state_dict(),
            'optimizer': optimizer.state_dict(),
            'error': str(e),
        }, error_filename)
        logging.error(f'Error checkpoint saved to {error_filename}')
        raise
    finally:
        writer.close()
        logging.info('TensorBoard writer closed')


def parse_args():
    parser = argparse.ArgumentParser(description='pfld')
    # general
    parser.add_argument('-j', '--workers', default=4, type=int)
    parser.add_argument('--devices_id', default='0', type=str)  #TBD
    parser.add_argument('--test_initial', default='false', type=str2bool)  #TBD

    # training
    ##  -- optimizer
    parser.add_argument('--base_lr', default=0.001, type=float)  # Increased from 0.0001 to 0.001 for faster convergence
    parser.add_argument('--weight-decay', '--wd', default=1e-6, type=float)

    # -- lr
    parser.add_argument("--lr_patience", default=10, type=int)

    # -- epoch
    parser.add_argument('--start_epoch', default=1, type=int)
    parser.add_argument('--end_epoch', default=500, type=int)

    # -- snapshot、tensorboard log and checkpoint
    parser.add_argument('--snapshot',
                        default='./checkpoint/snapshot/',
                        type=str,
                        metavar='PATH')
    parser.add_argument('--log_file',
                        default="./checkpoint/train.logs",
                        type=str)
    parser.add_argument('--tensorboard',
                        default="./checkpoint/tensorboard",
                        type=str)
    parser.add_argument(
        '--resume',
        default='',
        type=str,
        metavar='PATH')

    # --dataset
    parser.add_argument('--dataroot',
                        default='./data/train_data/list.txt',
                        type=str,
                        metavar='PATH')
    parser.add_argument('--val_dataroot',
                        default='./data/test_data/list.txt',
                        type=str,
                        metavar='PATH')
    parser.add_argument('--train_batchsize', default=256, type=int)
    parser.add_argument('--val_batchsize', default=256, type=int)
    args = parser.parse_args()
    return args


if __name__ == "__main__":
    args = parse_args()
    main(args)
