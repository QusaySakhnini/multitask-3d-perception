# Copyright (c) 2025 Qusay Sakhnini, Mohammad Suleiman
# Licensed under the MIT license.

import argparse
import os
from scannet.scannetsegdetdataset import ScanNetSegDetDataset
from models.MTL.trainer import Trainer
from models.MTL.transforms import *


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    # DATA
    parser.add_argument(
        '--data_dir',
        type=str,
        required=True,
        help='Path to ScanNet dataset'
    )

    # MODEL
    parser.add_argument(
        '--pretrained',
        type=str,
        required=False,
        help='Path to pretrained model'
    )

    # TRAINING DETAILS
    parser.add_argument(
        '--num_classes',
        type=int,
        required=False,
        default=4,
        help='Number of classes to train. Default 4'
    )
    parser.add_argument(
        '--batch_size',
        type=int,
        required=False,
        default=8,
        help='Number of workers. Default 8'
    )
    parser.add_argument(
        '--epochs',
        type=int,
        required=False,
        default=200,
        help='Number of training epochs'
    )
    parser.add_argument(
        '--lr',
        type=double,
        required=False,
        default=0.001,
        help='Learning rate'
    )
    parser.add_argument(
        '--optimizer',
        type=str,
        required=False,
        default='Adam',
        help='Optimizer: Adam/SGD. Default Adam'
    )

    # EXPERIMENT
    parser.add_argument(
        '--exp_name',
        type=str,
        required=False,
        default='MTL',
        help='Name of experiment, used for checkpoints'
    )
    parser.add_argument(
        '--ckpt_dir',
        type=str,
        required=True,
        help='Directory to save checkpoints'
    )

    # DEVICE
    parser.add_argument(
        '--device',
        type=str,
        required=False,
        default='cuda',
        help='Device: cuda/cpu. Default cuda'
    )

    args = parser.parse_args()

    train_dataset = ScanNetSegDetDataset(args.dataset_dir, 'train', transform=TranslateToOrigin())

    trainer = Trainer(train_dataset, args)
    trainer.train()
