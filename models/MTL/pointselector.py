# Copyright (c) 2025 Qusay Sakhnini, Mohammad Suleiman
# Licensed under the MIT license.


import torch
import torch.nn as nn
from models.votenet.pointnet2 import pointnet2_utils


class Selector(nn.Module):
    """
        Selects candidate points from segmented ones and upsamples features for specific classes.

        Args:
            input_feat_dim (int): Dimension of input point features.
            output_feat_dim (int): Dimension of output features after upsampling.
            num_points (int): Number of points to select per batch element.
            class_idx (list of int): List of class indices to select.
                Each number corresponds to a class label in your dataset.
                Default: [2, 4, 7, 19] (cabinet, chair, door and otherfurniture) (Refer to scannet/meta_data/classlabelmap.txt for class indices)
        """
    def __init__(self, input_feat_dim=32, output_feat_dim=256, num_points=1024, class_idx=[2,4,7,19]):
        nn.Module.__init__(self)
        self.num_points = num_points
        self.class_idx = class_idx
        self.output_feat_dim = output_feat_dim

        self.upsampler = nn.Sequential(
            nn.Linear(input_feat_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, output_feat_dim),
            nn.BatchNorm1d(output_feat_dim),
            nn.ReLU(),
            nn.Dropout(0.5)
        )

    def forward(self, logits, features, batch):
        batch_indices = batch['x'][0][:, -1].long().to(logits.device)
        B = int(batch_indices.max() + 1)

        batch_pcd = batch['vote_dict']['point_clouds']  # (N_total, 3)
        batch_feats = features  # (N_total, C)
        batch_logits = logits  # (N_total, num_classes)

        pred_classes = batch_logits.argmax(dim=1)
        conf_mask = torch.isin(pred_classes, torch.tensor(self.class_idx, device=pred_classes.device))

        conf_pcd = batch_pcd[conf_mask]
        conf_feats = batch_feats[conf_mask]
        conf_indices = batch_indices[conf_mask]

        split_xyz = [conf_pcd[conf_indices == b] for b in range(B)]
        split_feat = [conf_feats[conf_indices == b] for b in range(B)]

        max_conf_points = max([s.shape[0] for s in split_xyz])

        xyz_padded = torch.zeros((B, max_conf_points, 3), device=batch_pcd.device)
        feat_padded = torch.zeros((B, batch_feats.shape[1], max_conf_points), device=batch_feats.device)

        for b in range(B):
            cur_xyz = split_xyz[b]
            cur_feat = split_feat[b]
            n = cur_xyz.shape[0]

            if n == 0:
                all_xyz = batch_pcd[batch_indices == b]
                all_feat = batch_feats[batch_indices == b]

                indices = pointnet2_utils.furthest_point_sample(all_xyz, max_conf_points)

                cur_xyz = all_xyz[indices]
                cur_feat = all_feat[indices]
                n = max_conf_points

            xyz_padded[b, :n] = cur_xyz
            feat_padded[b, :, :n] = cur_feat.transpose(0, 1)

        fps_inds = pointnet2_utils.furthest_point_sample(xyz_padded, self.num_points)
        xyz_flipped = xyz_padded.transpose(1, 2).contiguous()  # (B, 3, N)
        selected_xyz = pointnet2_utils.gather_operation(xyz_flipped, fps_inds).transpose(1,
                                                                                         2).contiguous()  # (B, num_points, 3)
        selected_feats = pointnet2_utils.gather_operation(feat_padded, fps_inds).transpose(1,
                                                                                           2).contiguous()  # (B, num_points, C)

        B, N, C = selected_feats.shape
        selected_feats = selected_feats.view(B * N, C)
        selected_feats = self.upsampler(selected_feats)
        selected_feats = selected_feats.view(B, N, self.output_feat_dim).transpose(1, 2).contiguous()

        return selected_xyz, selected_feats