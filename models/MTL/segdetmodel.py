# Copyright (c) 2025 Qusay Sakhnini, Mohammad Suleiman
# Licensed under the MIT license.

import torch
import torch.nn as nn
from models.scn.models.unet import Seg_UNet
from models.MTL.pointselector import Selector
from models.votenet.models.proposal_module import ProposalModule

class SegDetModel(nn.Module):
    def __init__(self, num_class, num_heading_bin, num_size_cluster, mean_size_arr, num_proposal):
        nn.Module.__init__(self)
        self.seg_model = Seg_UNet()
        self.point_selector = Selector()
        self.det_model = ProposalModule(num_class, num_heading_bin, num_size_cluster, mean_size_arr, num_proposal, sampling='vote_fps')

    def forward(self, batch):
        logits, sparse_feats = self.seg_model(batch['x'])
        selected_xyz, selected_feats = self.point_selector(logits, sparse_feats, batch)
        end_points = self.det_model(selected_xyz, selected_feats, batch['vote_dict'])

        #logits for segmentation and end_points for detection
        return logits, end_points