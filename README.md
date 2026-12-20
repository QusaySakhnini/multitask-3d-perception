# Multitask Learning
A Unified Multi-task Learning for Semantic Segmentation and Object Detection in 3D Point Cloud
One network that segments and detects objects in 3D point clouds, and beats separate single-task models on both while running faster and lighter.

### Results (ScanNet)
|Model	                |Segmentation mIoU |	Detection mAP|
|----                   |----              |----             |
|Single-task baselines  |	55.7%          |	33.4%        |
|This work (multi-task) |	60.0%          |	37.8%        | 

### Compared with running the two tasks separately:
41% fewer MAC operations
2.7 ms faster inference
2.9% fewer parameters
Lower compute matters for robots, vehicles and other edge devices where perception has to run in real time on limited hardware.

### How it works

The framework combines a SparseConvNet U-Net for semantic segmentation with VoteNet for 3D object detection.
The key idea is segmentation-guided Farthest Point Sampling. Instead of sampling seed points uniformly across the scene, the detector samples them from regions the segmentation branch marks as object-relevant. Detection spends its capacity on objects rather than on floors and walls, which improves accuracy and cuts wasted computation.

![](images/architecture.png)

### More results
	
![](images/QualitativeResults2.png)	![](images/QualitativeResults3.png)

## How to use this repo:
Clone the Repo
```bash
  git clone https://github.com/QusaySakhnini/MTL.git
  cd MTL
```
Create environment
```bash
  conda env create -f environment.yml -n MTL
  conda activate MTL 
```
Install dependencies
```bash
  cd models/scn
  python setup.py install

  cd ../../models/votenet/pointnet2
  python setup.py install
```
Extract scannet scans
```bash
  cd scannet
  python batch\_load\_scannet\_data.py --scannet\_dir /path/to/scannet --output\_dir /path/to/output
```
Download the pretrained model and put it in the root of MTL repo, you find the pretrained model Here

## Quick start
After downloading the pretrained model, you can run demo:
```bash
  python demo.py --data\_dir /path/to/scans --pretrained /path/to/MTL.pth
```
Demo exports visual results of a scene to PNG images.

##To evaluate our MTL model
```bash
  python eval.py --data\_dir /path/to/scans --pretrained /path/to/MTL.pth 
```
## To train our MTL model
```bash
  python train.py --data\_dir /path/to/scans --ckpt\_dir /path/to/save/checkpoints
```
Optional arguments:  
--epochs: Number of epochs to train (default: 200)  
--batch_size: Batch size (default: 8)  
--optimizer: SGD or Adam (default: Adam)  
--lr: Learning Rate (default: 0.001)  
--exp_name: Name of experiment (default: MTL)  
--pretrained: If you want to start from a checkpoint model (optional)

## Thesis
This repository accompanies my M.Sc. thesis in Computer Science and Engineering at Halmstad University.
Full text: DiVA
```bibtex
@mastersthesis{sakhnini_mtl,
  author = {Qusay Sakhnini},
  title  = {Multitask Learning
A Unified Multi-task Learning for Semantic Segmentation and
Object Detection in 3D Point Cloud},
  school = {Halmstad University},
  year   = {2025}
}
```
## Acknowledgments
This repository makes use of prior open-source projects.
We gratefully acknowledge the following projects:
SparseConvNet  
Copyright (c) Facebook, Inc. and its affiliates. All rights reserved.  
Licensed under the BSD license.
VoteNet  
Copyright (c) Facebook, Inc. and its affiliates.  
Licensed under the MIT license.
We have retained the original file headers and included the corresponding license files in this repository as required.
