# Copyright (c) Facebook, Inc. and its affiliates.
# 
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

""" Batch mode in loading Scannet scenes with vertices and ground truth labels
for semantic and instance segmentations

Usage example: python ./batch_load_scannet_data.py
"""
import os
import datetime
import numpy as np
from load_scannet_data import export
from collections import defaultdict
import glob
import argparse

BASE_DIR = os.path.dirname(__file__)

parser = argparse.ArgumentParser()
parser.add_argument("--scannet_dir", required=True, help="Path to SCANNET dataset (directory scans)")
parser.add_argument("--output_dir", required=True, default=os.path.join(BASE_DIR, 'scans'), help="Path to save processed scans")
args = parser.parse_args()

LABEL_MAP = os.path.join(BASE_DIR, 'meta_data', 'scannetv2-labels.combined.tsv')
SPLIT_PATH = os.path.join(BASE_DIR, 'meta_data')
SCANNET_DIR = args.scannet_dir
OUTPUT_FOLDER = args.output_dir

os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_FOLDER, 'train'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_FOLDER, 'test'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_FOLDER, 'val'), exist_ok=True)

SCAN_NAMES = sorted([d for d in glob.glob(os.path.join(SCANNET_DIR, '*')) if os.path.isdir(d)]) # scans_test are skipped as they are used for online evaluation and have no labels
print(f'Found {len(SCAN_NAMES)} scans!')

label_map = {1:0, 2:1, 3:2, 4:3, 5:4, 6:5, 7:6, 8:7, 9:8, 10:9,
             11:10, 12:11, 14:12, 16:13, 24:14, 28:15, 33:16,
             34:17, 36:18, 39:19}
label_map = defaultdict(lambda: -100, label_map)

TRAIN_SCANS = [line.rstrip() for line in open(os.path.join(SPLIT_PATH, 'scannetv1_train.txt'))] # v1 split used to skip scans_test
TEST_SCANS = [line.rstrip() for line in open(os.path.join(SPLIT_PATH, 'scannetv1_test.txt'))]
VAL_SCANS = [line.rstrip() for line in open(os.path.join(SPLIT_PATH, 'scannetv1_val.txt'))]

def export_one_scan(scans_path, scan_name, output_filename_prefix):
    mesh_file = os.path.join(scans_path, scan_name, scan_name + '_vh_clean_2.ply')
    agg_file = os.path.join(scans_path, scan_name, scan_name + '.aggregation.json')
    seg_file = os.path.join(scans_path, scan_name, scan_name + '_vh_clean_2.0.010000.segs.json')
    meta_file = os.path.join(scans_path, scan_name, scan_name + '.txt')
    mesh_vertices, semantic_labels, instance_labels, instance_bboxes, instance2semantic = \
        export(mesh_file, agg_file, seg_file, meta_file, LABEL_MAP)

    # Remap semantic labels
    # -100 will be used for any label not in label_map (ignored in loss)
    semantic_labels = np.array([label_map[l] for l in semantic_labels])

    # Remap instance bounding box class labels (last column)
    instance_bboxes[:, -1] = np.array([label_map[int(l)] for l in instance_bboxes[:, -1]])

    np.save(output_filename_prefix+'_vert.npy', mesh_vertices)
    np.save(output_filename_prefix+'_sem_label.npy', semantic_labels)
    np.save(output_filename_prefix+'_ins_label.npy', instance_labels)
    np.save(output_filename_prefix+'_bbox.npy', instance_bboxes)

def batch_export():
    for scan_name in SCAN_NAMES:
        scan_name = os.path.basename(scan_name)
        print('-'*20+'begin')
        print(datetime.datetime.now())
        print(scan_name)
        if scan_name in TRAIN_SCANS:
            split = "train"
        elif scan_name in VAL_SCANS:
            split = "val"
        elif scan_name in TEST_SCANS:
            split = "test"

        try:
            os.mkdir(os.path.join(OUTPUT_FOLDER, split, scan_name))
        except FileExistsError:
            pass
        output_filename_prefix = os.path.join(OUTPUT_FOLDER, split, scan_name, scan_name)
        if os.path.isfile(output_filename_prefix+'_vert.npy'):
            print('File already exists. skipping.')
            print('-'*20+'done')
            continue
        export_one_scan(SCANNET_DIR, scan_name, output_filename_prefix)
        print('-'*20+'done')

if __name__=='__main__':    
    batch_export()
