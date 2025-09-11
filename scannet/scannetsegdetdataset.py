# Portions of this file are derived from:
# - votenet (MIT License), © Facebook, Inc.
# - SparseConvNet (BSD-3-Clause License), © Facebook, Inc.
#
# Modifications © 2025 Qusay Sakhnini, Mohammad Suleiman
# Changes: combined logic from VoteNet and SCN for the MTL framework


import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import glob
import os
import numpy as np
from scannet.model_util_scannet_4 import ScannetDatasetConfig

split_length = {'train': 1045, 'val': 156, 'test': 312}

DC = ScannetDatasetConfig()
MAX_NUM_OBJ = 64
def my_collate(batch):
    from torch.utils.data.dataloader import default_collate

    b_coords = []
    b_feats = []
    b_labels = []
    b_point_ids = []
    b_vote_dicts = []

    for idx, sample in enumerate(batch):
        coords, feats, labels, vote_dict = sample

        coords = torch.from_numpy(coords).long()
        b_coords.append(torch.cat([coords, torch.full((coords.shape[0], 1), idx, dtype=torch.long)], dim=1))
        b_feats.append(torch.from_numpy(feats).float())
        b_labels.append(torch.from_numpy(labels))
        b_vote_dicts.append(vote_dict)

    b_coords = torch.cat(b_coords, 0)
    b_feats = torch.cat(b_feats, 0)
    b_labels = torch.cat(b_labels, 0)
    b_point_ids = torch.arange(len(b_labels))

    # Collate vote_dict manually
    collated_vote_dict = {}
    keys = b_vote_dicts[0].keys()

    for key in keys:
        values = [d[key] for d in b_vote_dicts]
        try:
            # Try default collation (will fail if shapes differ)
            collated_vote_dict[key] = default_collate(values)
        except:
            # Leave variable-length entries as a list
            collated_vote_dict[key] = torch.cat([torch.from_numpy(v) for v in values], 0)

    return {
        'x': [b_coords, b_feats],
        'y': b_labels.long(),
        'point_ids': b_point_ids,
        'vote_dict': collated_vote_dict
    }

class ScanNetSegDetDataset(Dataset):
    def __init__(self, root, split, voxel_size=5, transform=None):
        super(ScanNetSegDetDataset, self).__init__()
        self.dataset = sorted(glob.glob(os.path.join(root, split) + '/*'))

        self.split = split
        self.voxel_size = voxel_size
        self.transform = transform

        assert len(self.dataset) == split_length[self.split], (f"{split} split is not complete. Double check for missing scans!")

        print(f"{split} : {len(self.dataset)} samples")

    def __getitem__(self, index):
        scene0 = self.dataset[index]
        scene = os.path.join(scene0, scene0.split('/')[-1])

        mesh_vertices = np.load(scene + '_vert.npy')
        labels = np.load(scene + '_sem_label.npy')
        coords = mesh_vertices[:, :3]
        feats = mesh_vertices[:, 3:6] / 127.5 - 1
        instance_bboxes = np.load(scene + '_bbox.npy')

        valid_class_mask = np.isin(instance_bboxes[:, -1], DC.nyu40ids)
        instance_bboxes = instance_bboxes[valid_class_mask]

        target_bboxes = np.zeros((MAX_NUM_OBJ, 6))
        target_bboxes_mask = np.zeros((MAX_NUM_OBJ))
        angle_classes = np.zeros((MAX_NUM_OBJ,))
        angle_residuals = np.zeros((MAX_NUM_OBJ,))
        size_classes = np.zeros((MAX_NUM_OBJ,))
        size_residuals = np.zeros((MAX_NUM_OBJ, 3))

        target_bboxes_mask[0:instance_bboxes.shape[0]] = 1
        target_bboxes[0:instance_bboxes.shape[0], :] = instance_bboxes[:, 0:6]
        class_idxs = [np.where(DC.nyu40ids == x)[0][0] for x in instance_bboxes[:, -1]]

        size_classes[0:instance_bboxes.shape[0]] = class_idxs
        size_residuals[0:instance_bboxes.shape[0], :] = target_bboxes[0:instance_bboxes.shape[0],
                                                        3:6] - DC.mean_size_arr[class_idxs, :]
        if self.transform:
            coords, target_bboxes = self.transform(coords, target_bboxes)

        vote_dict = {}

        vote_dict['point_clouds'] = coords.astype(np.float32)
        vote_dict['cloud_size'] = coords.shape[0]
        vote_dict['center_label'] = target_bboxes.astype(np.float32)[:, 0:3]
        vote_dict['heading_class_label'] = angle_classes.astype(np.int64)
        vote_dict['heading_residual_label'] = angle_residuals.astype(np.float32)
        vote_dict['size_class_label'] = size_classes.astype(np.int64)
        vote_dict['size_residual_label'] = size_residuals.astype(np.float32)
        target_bboxes_semcls = np.ones((MAX_NUM_OBJ)) * -100
        target_bboxes_semcls[0:instance_bboxes.shape[0]] = \
            [DC.nyu40id2class[x] for x in instance_bboxes[:, -1][0:instance_bboxes.shape[0]]]
        vote_dict['sem_cls_label'] = target_bboxes_semcls.astype(np.int64)
        vote_dict['box_label_mask'] = target_bboxes_mask.astype(np.float32)
        vote_dict['scan_idx'] = np.array(index).astype(np.int64)

        # Voxelization happens in ioLayers of SCN, we only divide here
        # Voxelized scene = coords * 1/voxel_sizeE-2 -> coords * 100/voxel_size
        coords = coords * (100/self.voxel_size)

        return coords, feats, labels, vote_dict

    def __len__(self):
        return len(self.dataset)