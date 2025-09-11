# Copyright (c) 2025 Qusay Sakhnini, Mohammad Suleiman
# Licensed under the MIT license.

import numpy as np

class TranslateToOrigin():
    """
    Translate point cloud/bboxes so min corner is at (0,0,0), crucial for voxelization.
    """
    def __call__(self, points, bboxes):
        translate = points.min(axis=0)
        points -= translate
        # Translate only the centers of the bboxes
        bboxes[:, :3] -= translate
        return points, bboxes