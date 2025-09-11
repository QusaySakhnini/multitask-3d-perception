# Portions of this file are derived from: VoteNet (MIT License), © Facebook, Inc.

# Modifications © 2025 Qusay Sakhnini, Mohammad Suleiman
# Changes: integrated logic from VoteNet for the MTL framework

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import os
import time
from models.MTL.segdetmodel import SegDetModel
from scannet.model_util_scannet_4 import ScannetDatasetConfig
from scannet.scannetsegdetdataset import my_collate
from utils.loss_helper import *
from utils.ap_helper import APCalculator, parse_predictions, parse_groundtruths
from utils import iou
from utils.export_results import export

# Used for object detection post-processing
DC = ScannetDatasetConfig()
CONFIG_DICT = {'remove_empty_box': False, 'use_3d_nms': True, 'nms_iou': 0.15,
               'use_old_type_nms': False, 'cls_nms': True, 'per_class_proposal': False,
               'conf_thresh': 0.2, 'dataset_config': DC}

class Trainer():
    def __init__(self, dataset, args):
        self.dataset = dataset
        self.args = args

        self.build()

        # Post-processing
        self.ap_calculator = APCalculator(ap_iou_thresh=0.25, class2type_map=DC.class2type)

    def build(self):
        self._build_model()
        self._build_optimizer()
        self._build_dataloaders()
        self._build_criterion()

    def _build_model(self):
        self.model = SegDetModel(
            self.args.num_class,
            1,
            self.args.num_class,
            DC.mean_size_arr,
            num_proposal=256 # Default
            )
        if (self.args.device).lower() == 'cuda':
            if torch.cuda.is_available():
                self.device = torch.device('cuda:0')
                print('Running on cuda!')
            else:
                self.device = torch.device('cpu')
                print('cuda is not avilable, running on cpu instead.')
        else:
            self.device = torch.device('cpu')
            print('Running on cpu!')

        if self.args.pretrained:
            self.model.load_state_dict(torch.load(self.args.pretrained, map_location=self.device))

        self.model = self.model.to(self.device)

    def _build_optimizer(self):
        if (self.args.optimizer).lower() == 'adam':
            self.optimizer = torch.optim.Adam(params=self.model.parameters(), lr=self.args.lr)
        elif (self.args.optimizer).lower() == 'sgd':
            self.optimizer = torch.optim.SGD(params=self.model.parameters(), lr=self.args.lr, momentum=0.9)
        else:
            print('Unknown optimizer. Choose between Adam and SGD!')
            os.exit()

    def _build_dataloaders(self):
        self.train_loader = DataLoader(self.dataset,
                                       batch_size=self.args.batch_size,
                                       shuffle=True,
                                       collate_fn=my_collate,
                                       num_workers=8,
                                       drop_last=False,
                                       worker_init_fn=lambda x: np.random.seed(x+int(time.time()))
                                       )
        self.val_loader = DataLoader(self.dataset,
                                       batch_size=self.args.batch_size,
                                       shuffle=False,
                                       collate_fn=my_collate,
                                       num_workers=8,
                                       drop_last=False,
                                       worker_init_fn=lambda x: np.random.seed(x + int(time.time()))
                                       )
        self.test_loader = DataLoader(self.dataset,
                                       batch_size=self.args.batch_size,
                                       shuffle=False,
                                       collate_fn=my_collate,
                                       num_workers=8,
                                       drop_last=False,
                                       worker_init_fn=lambda x: np.random.seed(x + int(time.time()))
                                       )

    def _build_criterion(self):
        self.train_offsets, self.train_labels = get_offsets_and_labels(self.train_loader)
        self.val_offsets, self.val_labels = get_offsets_and_labels(self.val_loader)
        self.test_offsets, self.test_labels = get_offsets_and_labels(self.test_loader)

        weights = get_weights(np.concatenate((self.train_labels, self.test_labels, self.val_labels)))
        weights = weights.to(self.device)
        self.det_criterion = get_loss
        self.seg_criterion = nn.CrossEntropyLoss(weight=weights)

    def train(self):
        def train_one_epoch():
            train_loss = 0

            self.model.train()
            for batch_idx, batch in enumerate(self.train_loader):
                batch['x'][1] = batch['x'][1].to(self.device)
                batch['y'] = batch['y'].to(self.device)

                for key in batch['vote_dict']:
                    batch['vote_dict'][key] = batch['vote_dict'][key].to(self.device)

                logits, end_points = self.model(batch)

                seg_loss = self.seg_criterion(logits, batch['y'])
                det_loss, end_points = self.det_criterion(end_points, DC)
                loss = seg_loss + 0.1 * det_loss

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                train_loss += loss.item()

            return train_loss / float(batch_idx + 1)

        print(f"Training MTL model for {self.args.epochs} epochs. Starting ....")
        for epoch in range(self.args.epochs):
            start = time.time()
            loss = train_one_epoch()
            end = time.time()
            epoch_time = end - start
            print(f"[Epoch {epoch + 1}/{self.args.epochs}] "
                  f"Train Loss: {loss:.4f} | Time: {epoch_time:.2f}s")
            self.evaluate(mode='val')
            if epoch!=0 and epoch%50==0:
                torch.save(self.model.stat_dict(), f"{self.args.ckpt_dir}/{self.args.exp_name}.pth")

    def evaluate(self, mode='test'):
        loss = 0
        stat_dict = {}

        self.model.eval()
        if mode.lower() == 'test':
            loader = self.test_loader
            labels = self.test_labels
            offsets = self.test_offsets
            print(f"Evaluating MTL model!")
        elif mode.lower() == 'val':
            loader = self.val_loader
            labels = self.val_labels
            offsets = self.val_offsets
        else:
            print('Unknown evaluate mode!')
            os.exit()

        start = time.time()
        with torch.no_grad():
            store = torch.zeros(offsets[-1], 20)

            for batch_idx, batch in enumerate(loader):
                batch_point_ids = batch['point_ids'] + offsets[batch_idx]

                batch['x'][1] = batch['x'][1].to(self.device)
                batch['y'] = batch['y'].to(self.device)

                for key in batch['vote_dict']:
                    batch['vote_dict'][key] = batch['vote_dict'][key].to(self.device)

                logits, end_points = self.model(batch)

                seg_loss = self.seg_criterion(logits, batch['y'])
                det_loss, end_points = self.det_criterion(end_points, DC)
                loss = seg_loss + 0.1 * det_loss

                for key in end_points:
                    if 'loss' in key or 'acc' in key or 'ratio' in key:
                        if key not in stat_dict: stat_dict[key] = 0
                        stat_dict[key] += end_points[key].item()

                store.index_add_(0, batch_point_ids, logits.cpu())

                batch_pred_map_cls = parse_predictions(end_points, CONFIG_DICT)
                batch_gt_map_cls = parse_groundtruths(end_points, CONFIG_DICT)
                self.ap_calculator.step(batch_pred_map_cls, batch_gt_map_cls)

            for key in sorted(stat_dict.keys()):
                print('eval mean %s: %f' % (key, stat_dict[key] / (float(batch_idx + 1))))

            # mAP Results
            metrics_dict = self.ap_calculator.compute_metrics()
            for key in metrics_dict:
                print('eval %s: %f' % (key, metrics_dict[key]))

            # IoU Results
            iou.evaluate(store.max(1)[1].numpy(), labels)

        end = time.time()
        epoch_time = end - start

        if mode == 'test':
            print(f"Test Loss: {loss/float(batch_idx+1):.4f} | Time: {epoch_time:.2f}s")
        else:
            print(f"[Epoch {epoch + 1}/{self.args.epochs}] "
                  f"Val Loss: {loss/float(batch_idx+1):.4f} | Time: {epoch_time:.2f}s")

    def demo(self, type='png'):
        self.model.eval()
        offsets = self.test_offsets
        with torch.no_grad():
            for batch_idx, batch in enumerate(self.test_loader):

                batch['x'][1] = batch['x'][1].to(self.device)
                batch['y'] = batch['y'].to(self.device)

                for key in batch['vote_dict']:
                    batch['vote_dict'][key] = batch['vote_dict'][key].to(self.device)

                logits, end_points = self.model(batch)

                batch_pred_map_cls = parse_predictions(end_points, CONFIG_DICT)
                batch_gt_map_cls = parse_groundtruths(end_points, CONFIG_DICT)

                # Cloud size is used to index specific clouds as inputs have different sizes and are concatenated in my_collate
                cloud_size = batch['vote_dict']['cloud_size'][0]
                export(batch['vote_dict']['point_clouds'][:cloud_size].cpu().numpy(), batch['y'][:cloud_size].cpu().numpy(), torch.argmax(logits[:cloud_size], dim=1).cpu().numpy(), batch_gt_map_cls[0], batch_pred_map_cls[0], type=type)
                break

