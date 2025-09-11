# Copyright (c) 2025 Qusay Sakhnini, Mohammad Suleiman
# Licensed under the MIT license.

import open3d as o3d
import numpy as np
from collections import defaultdict
import os

BASE_DIR = os.path.dirname(__file__)

SCANNET_COLOR_MAP_20 = {
    -100: (190, 190, 190),             # unannotated
    0: (187, 152, 109),          # wall
    1: (191, 198, 255),          # floor
    2: (216, 254, 0),           # cabinet
    3: (152, 0, 143),          # bed
    4: (163, 254, 66),           # chair
    5: (115, 77, 0),            # sofa
    6: (119, 71, 132),          # table
    7: (55, 175, 123),            # door
    8: (42, 126, 183),          # window
    9: (46, 144, 158),          # bookshelf
    10: (107, 105, 130),         # picture
    11: (251, 229, 0),          # counter
    12: (87, 255, 254),           # desk
    13: (249, 167, 255),         # curtain
    14: (244, 93, 192),          # refrigerator
    15: (27, 100, 0),         # shower curtain
    16: (136, 169, 0),          # toilet
    17: (143, 0, 59),          # sink
    18: (183, 135, 0),          # bathtub
    19: (29, 15, 255),          # otherfurniture
}


def create_3d_bbox_corners(corners, color):
    """
    Create a 3D bounding box for visualization in Open3D.

    Args
        center: (x, y, z) center coordinates
        color: RGB color of the bounding box
    Returns
        Open3D LineSet object representing the bbox
    """
    color = [c / 255.0 for c in color]

    # Compute 8 corner points
    def flip_axis_to_camera(pc):
        ''' Flip X-right,Y-forward,Z-up to X-right,Y-down,Z-forward
        Input and output are both (N,3) array
        '''
        pc2 = np.copy(pc)
        pc2[..., [0, 1, 2]] = pc2[..., [0, 2, 1]]  # cam X,Y,Z = depth X,-Z,Y
        pc2[..., 2] *= -1
        return pc2

    corners = [flip_axis_to_camera(corner) for corner in corners]

    edges = [
        [0, 1], [1, 2], [2, 3], [3, 0],
        [4, 5], [5, 6], [6, 7], [7, 4],
        [0, 4], [1, 5], [2, 6], [3, 7]
    ]

    line_set = o3d.geometry.LineSet()
    line_set.points = o3d.utility.Vector3dVector(corners)
    line_set.lines = o3d.utility.Vector2iVector(edges)
    line_set.colors = o3d.utility.Vector3dVector([color] * len(edges))

    return line_set


def create_cylinder_between_points(p1, p2, radius, color, resolution):
    vec = p2 - p1
    length = np.linalg.norm(vec)

    if length < 1e-6:
        return o3d.geometry.TriangleMesh()

    cylinder = o3d.geometry.TriangleMesh.create_cylinder(
        radius=radius,
        height=length,
        resolution=resolution
    )

    z_axis = np.array([0, 0, 1])
    axis = np.cross(z_axis, vec)
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1e-6:
        axis = axis / axis_norm
        angle = np.arccos(np.dot(z_axis, vec) / length)
        R = cylinder.get_rotation_matrix_from_axis_angle(axis * angle)
        cylinder.rotate(R, center=(0, 0, 0))

    cylinder.translate((p1 + p2) / 2)
    cylinder.paint_uniform_color(color)
    return cylinder

def convert_lineset_to_tubes(lineset, radius=0.01, resolution=8):
    points = np.asarray(lineset.points)
    lines = np.asarray(lineset.lines)
    colors = np.asarray(lineset.colors)

    combined_mesh = o3d.geometry.TriangleMesh()

    for i, line in enumerate(lines):
        p1 = points[line[0]]
        p2 = points[line[1]]

        segment_color = colors[0] if len(colors) == 1 else colors[i]

        cylinder = create_cylinder_between_points(
            p1, p2,
            radius=radius,
            color=segment_color,
            resolution=resolution
        )
        combined_mesh += cylinder

    return combined_mesh

def export(points, gt_labels, pred_labels, gt_boxes, pred_boxes, type='png'):
    def get_colored_boxes(box_dict, mapping):
        bboxes = [element[1] for element in box_dict]
        box_classes = [element[0] for element in box_dict]
        bboxes = [create_3d_bbox_corners(bbox, SCANNET_COLOR_MAP_20[mapping[box_classes[i]]]) for
                     i, bbox in enumerate(bboxes)]
        box_tubes = [convert_lineset_to_tubes(box, radius=0.02) for box in bboxes]
        return box_tubes


    # 4 Classes Seg
    class_mapping = np.array([2,4,7,19])
    seg_mask = np.isin(gt_labels, class_mapping)
    gt_labels[~seg_mask] = -100
    pred_labels[~seg_mask] = -100

    # Unpack to boxes and box_classes
    # GT
    gt_bboxes = get_colored_boxes(gt_boxes, class_mapping)

    # Pred
    pred_bboxes = get_colored_boxes(pred_boxes, class_mapping)

    gt_colors = np.array([SCANNET_COLOR_MAP_20[l] for l in gt_labels])
    pred_colors = np.array([SCANNET_COLOR_MAP_20[l] for l in pred_labels])

    # Shift the point cloud, predictions are in shifted space
    points -= np.min(points, axis=0)

    gt_pcd = o3d.geometry.PointCloud()
    gt_pcd.points = o3d.utility.Vector3dVector(np.array(points, dtype=np.float64))
    gt_pcd.colors = o3d.utility.Vector3dVector(gt_colors/255.0)

    pred_pcd = o3d.geometry.PointCloud()
    pred_pcd.points = o3d.utility.Vector3dVector(np.array(points, dtype=np.float64))
    pred_pcd.colors = o3d.utility.Vector3dVector(pred_colors/255.0)

    # This part is mostly hard coded for demo purposes only.

    cam_pos = [0, 0, 7]
    center = np.mean(points, axis=0)
    up = [0, 1, 0]

    gt_renderer = o3d.visualization.rendering.OffscreenRenderer(2000, 1400)
    mat = o3d.visualization.rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = 5.0

    for geom in [gt_pcd] + gt_bboxes:
        gt_renderer.scene.add_geometry(str(id(geom)), geom, mat)

    gt_renderer.scene.camera.look_at(center, cam_pos, up)

    img = gt_renderer.render_to_image()
    o3d.io.write_image("gt.png", img)
    print("Wrote GT scene at the ROOT of this dir, with name gt.png.")

    pred_renderer = o3d.visualization.rendering.OffscreenRenderer(2000, 1400)

    for geom in [pred_pcd] + pred_bboxes:
        pred_renderer.scene.add_geometry(str(id(geom)), geom, mat)

    pred_renderer.scene.camera.look_at(center, cam_pos, up)

    img = pred_renderer.render_to_image()
    o3d.io.write_image("pred.png", img)
    print("Wrote Pred scene at the ROOT of this dir, with name pred.png.")


