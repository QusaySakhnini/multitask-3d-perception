# MTL

In this work, we present a unified framework based on multi-task
learning (MTL) that combines SparseConvNet U-Net for semantic
segmentation and VoteNet for object detection. The framework al-
lows for knowledge exchange across the tasks, with a novel Farthest
Point Sampling (FPS) based point selection mechanism, guided by
segmentation results to focus detection on object-relevant regions.
This approach produces improved predictions while also reducing
redundant computations.
Evaluated on the ScanNet Dataset, our framework achieved 60.0%
mIoU for semantic segmentation and 37.8% mAP for object detection,
outperforming its own baselines (55.7% mIoU and 33.4% mAP, respec-
tively). Furthermore, it resulted in efficiency and computational com-
plexity gains, including 2.9% fewer parameters, 2.7 ms faster infer-
ence, and 41% fewer MAC operations compared to combined single-
task baselines. Qualitative results further confirms that combining
these tasks yields a coherent scene understanding



![](images/QualitativeResults1.png)
![](images/QualitativeResults2.png)
![](images/QualitativeResults3.png)

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-red.svg)]()

## How to use this repo: 
1. Clone the Repo
```bash
  git clone https://github.com/yourusername/MTL.git
  cd MTL
```

2. Create environment
```bash
  conda env create -f environment.yml -n MTL
  conda activate MTL 
```

3. Install dependencies
```bash
  cd models/scn
  python setup.py install

  cd ../../models/votenet/pointnet2
  python setup.py install
```

4. Extract scannet scans
```bash
  cd scannet
  python batch_load_scannet_data.py --scannet_dir /path/to/scannet --output_dir /path/to/output
```

5. Download the pretrained model and put it in the root of MTL repo, you find the pretrained model [Here](https://drive.google.com/drive/folders/1-h2SsPuBON_oi4Amcc5kN_b4Qr7FzaVn?usp=sharing)


## Quick start
After downloading the pretrained model, you can run demo:
```bash
  python demo.py --data_dir /path/to/scans --pretrained /path/to/MTL.pth
```
Demo exports visual results of a scene to PNG images. 

## To evaluate our MTL model 
```bash
  python eval.py --data_dir /path/to/scans --pretrained /path/to/MTL.pth 
```

## To train our MTL model 
```bash
  python train.py --data_dir /path/to/scans --ckpt_dir /path/to/save/checkpoints
```
Optional arguments: \
  **--epochs:** Number of epochs to train (default: 200) \
  **--batch_size:** Batch size (default: 8) \
  **--optimizer:** SGD or Adam (default: Adam) \
  **--lr:** Learning Rate (default: 0.001) \
  **--exp_name:** Name of experiment (default: MTL) \
  **--pretrained:** If you want to start from a checkpoint model (optional) 


## Acknowledgments

This repository makes use of prior open-source projects.
We gratefully acknowledge the following projects:

- [SparseConvNet](https://github.com/facebookresearch/SparseConvNet)  
  Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.
  Licensed under the BSD license.  

- [VoteNet](https://github.com/facebookresearch/votenet)  
  Copyright (c) Facebook, Inc. and its affiliates.  
  Licensed under the MIT license.  

We have retained the original file headers and included the corresponding license files in this repository as required.



