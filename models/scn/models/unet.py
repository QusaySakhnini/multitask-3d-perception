# Copyright 2016-present, Facebook, Inc.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import torch
import torch.nn as nn
import models.scn.sparseconvnet as scn

# Options
m=32 # 16 or 32
residual_blocks=True #True or False
block_reps=2 #Conv block repetition factor: 1 or 2

dimension=3
full_scale=4096

class Seg_UNet(nn.Module):
    def __init__(self):
        nn.Module.__init__(self)
        self.sparseModel = scn.Sequential().add(
           scn.InputLayer(dimension,full_scale, mode=4)).add(
           scn.SubmanifoldConvolution(dimension, 3, m, 3, False)).add(
               scn.UNet(dimension, block_reps, [m, 2*m, 3*m, 4*m, 5*m, 6*m, 7*m], residual_blocks)
           ).add(
           scn.OutputLayer(dimension))
        self.linear = nn.Linear(m, 20)
    def forward(self,x):
        sparse_feats=self.sparseModel(x)
        logits=self.linear(sparse_feats)
        return logits, sparse_feats