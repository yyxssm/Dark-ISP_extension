# Copyright (c) OpenMMLab. All rights reserved.
import copy
import datetime
import math
import os
from collections import OrderedDict
from copy import deepcopy
from typing import Dict, Tuple, Union

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import torch
import yaml
from mmengine.optim import OptimWrapper
from mmdet.models.backbones.LED_Adapter.utils import normlize
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import (ConfigType, OptConfigType, OptMultiConfig,
                         get_module_device)
from torch import Tensor

from .two_stage import TwoStageDetector

def ordered_yaml():
    """Support OrderedDict for yaml.

    Returns:
        tuple: yaml Loader and Dumper.
    """
    try:
        from yaml import CDumper as Dumper
        from yaml import CLoader as Loader
    except ImportError:
        from yaml import Dumper, Loader

    _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG
    def dict_representer(dumper, data):
        return dumper.represent_dict(data.items())

    def dict_constructor(loader, node):
        return OrderedDict(loader.construct_pairs(node))

    Dumper.add_representer(OrderedDict, dict_representer)
    Loader.add_constructor(_mapping_tag, dict_constructor)
    return Loader, Dumper


def yaml_load(f):
    """Load yaml file or string.

    Args:
        f (str): File path or a python string.

    Returns:
        dict: Loaded dict.
    """
    if os.path.isfile(f):
        with open(f, 'r') as f:
            return yaml.load(f, Loader=ordered_yaml()[0])
    else:
        return yaml.load(f, Loader=ordered_yaml()[0])

@MODELS.register_module()
class TwoStageRAWDetector(TwoStageDetector):
    _RESNET_PREFIXES = ('conv1', 'bn1', 'norm1', 'stem', 'maxpool',
                        'layer1', 'layer2', 'layer3', 'layer4')

    """Base class for two-stage detectors.

    Two-stage detectors typically consisting of a region proposal network and a
    task-specific regression head.
    """

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 rpn_head: OptConfigType = None,
                 roi_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 cri_pix: OptConfigType = None,
                 noise_optpath=None,
                 detection_mode: bool = True,
                 loss_weight_schedule: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 freeze_isp_epochs: int = 0,
                 isp_update_interval: int = 1) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor, 
            init_cfg=init_cfg)

        self.addnoise = False
        self.detection_mode = detection_mode
        self.loss_weight_schedule = loss_weight_schedule
        self._det_frozen = False

        self.freeze_isp_epochs = freeze_isp_epochs
        self.isp_update_interval = isp_update_interval
        self._isp_frozen = False
        if self.freeze_isp_epochs > 0:
            self._freeze_isp_modules()

        if loss_weight_schedule is not None:
            s = loss_weight_schedule
            self._lws_warmup_iters = s['warmup_iters']
            self._lws_det_start = s.get('det_loss_start_iter', s['warmup_iters'])
            self._lws_cosine_end = s['cosine_anneal_end_iter']
            self._lws_enh_w = s.get('enh_loss_weight', [1.0, 0.1])
            self._lws_det_w = s.get('det_loss_weight', [0.1, 1.0])
            self._lws_freeze = s.get('freeze_det_during_warmup', True)
            if self._lws_freeze:
                self._freeze_det_modules()

        if detection_mode is False:
            self._freeze_det_modules()

        self.encoder_layer_grads = {}
        self.decoder_layer_grads = {}
        if cri_pix is not None:
            self.cri_pix = MODELS.build(cri_pix)
        if noise_optpath is not None:
            opt = yaml_load(noise_optpath)
            self.addnoise = True
            self.noise_g = self.build_noise_g(opt['noise_g'])

    def _is_isp_param(self, name: str) -> bool:
        if not name.startswith('backbone.'):
            return False
        sub = name[len('backbone.'):]
        return not sub.startswith(self._RESNET_PREFIXES)

    def _freeze_isp_modules(self):
        from mmengine.logging import print_log
        import logging

        cnt = 0
        for name, p in self.named_parameters():
            if self._is_isp_param(name):
                p.requires_grad = False
                cnt += 1
        for attr in ('params_predictor', 'nonlinear'):
            m = getattr(self.backbone, attr, None)
            if m is not None:
                m.eval()
        self._isp_frozen = True
        print_log(f'[ISP freeze] froze {cnt} ISP parameters',
                  logger='current',
                  level=logging.INFO)

    def _unfreeze_isp_modules(self):
        from mmengine.logging import print_log
        import logging

        cnt = 0
        for name, p in self.named_parameters():
            if self._is_isp_param(name):
                p.requires_grad = True
                cnt += 1
        for attr in ('params_predictor', 'nonlinear'):
            m = getattr(self.backbone, attr, None)
            if m is not None:
                m.train()
        self._isp_frozen = False
        print_log(f'[ISP unfreeze] unfroze {cnt} ISP parameters',
                  logger='current',
                  level=logging.INFO)

    def _freeze_det_modules(self):
        for module in [
                getattr(self, 'neck', None),
                getattr(self, 'rpn_head', None),
                getattr(self, 'roi_head', None)
        ]:
            if module is not None:
                module.eval()
                for p in module.parameters():
                    p.requires_grad = False
        self._det_frozen = True

    def _unfreeze_det_modules(self):
        for module in [
                getattr(self, 'neck', None),
                getattr(self, 'rpn_head', None),
                getattr(self, 'roi_head', None)
        ]:
            if module is not None:
                module.train()
                for p in module.parameters():
                    p.requires_grad = True
        self._det_frozen = False

    def train(self, mode=True):
        super().train(mode)
        if mode and self._isp_frozen:
            for name, p in self.named_parameters():
                if self._is_isp_param(name):
                    p.requires_grad = False
            for attr in ('params_predictor', 'nonlinear'):
                m = getattr(self.backbone, attr, None)
                if m is not None:
                    m.eval()

    def train_step(self, data: Union[dict, tuple, list],
                   optim_wrapper: OptimWrapper,
                   cur_epoch=None,
                   cur_iter=None) -> Dict[str, torch.Tensor]:
        use_isp_accum = (self.isp_update_interval > 1 and not self._isp_frozen
                         and cur_iter is not None)
        is_isp_update_step = (not use_isp_accum
                              or cur_iter % self.isp_update_interval == 0)

        with optim_wrapper.optim_context(self):
            data = self.data_preprocessor(data, True)
            data['cur_epoch'] = cur_epoch
            data['cur_iter'] = cur_iter
            losses = self._run_forward(data, mode='loss')

        parsed_losses, log_vars = self.parse_losses(losses)

        loss_scaled = optim_wrapper.scale_loss(parsed_losses)
        optim_wrapper.backward(loss_scaled)

        if not use_isp_accum:
            if optim_wrapper.should_update():
                optim_wrapper.step()
                optim_wrapper.zero_grad()
        else:
            if is_isp_update_step:
                optim_wrapper.step()
                optim_wrapper.zero_grad()
            else:
                isp_grads = {}
                for name, p in self.named_parameters():
                    if self._is_isp_param(name) and p.grad is not None:
                        isp_grads[name] = p.grad.clone()
                        p.grad.zero_()

                optim_wrapper.step()
                optim_wrapper.zero_grad()

                for name, p in self.named_parameters():
                    if name in isp_grads:
                        if p.grad is None:
                            p.grad = isp_grads[name]
                        else:
                            p.grad.copy_(isp_grads[name])

        return log_vars

    @staticmethod
    def _scale_loss(v, w):
        return [x * w for x in v] if isinstance(v, (list, tuple)) else v * w

    def _get_loss_weights(self, cur_iter):
        if cur_iter < self._lws_det_start:
            return self._lws_enh_w[0], 0.0

        progress = (cur_iter - self._lws_det_start) / max(
            self._lws_cosine_end - self._lws_det_start, 1)
        progress = min(progress, 1.0)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))

        enh_w = self._lws_enh_w[1] + (
            self._lws_enh_w[0] - self._lws_enh_w[1]) * cosine_factor
        det_w = self._lws_det_w[1] + (
            self._lws_det_w[0] - self._lws_det_w[1]) * cosine_factor
        return enh_w, det_w

    def _get_loss_module_weight(self, module, attr_name: str) -> float:
        if module is None:
            return 1.0
        loss_module = getattr(module, attr_name, None)
        if loss_module is None:
            return 1.0
        if isinstance(loss_module, torch.nn.ModuleList):
            if len(loss_module) == 0:
                return 1.0
            loss_module = loss_module[0]
        return getattr(loss_module, 'loss_weight', 1.0)

    def _get_det_preset_weight(self, loss_name: str) -> float:
        if 'loss_cls' in loss_name:
            attr_name = 'loss_cls'
        elif 'loss_bbox' in loss_name:
            attr_name = 'loss_bbox'
        elif 'loss_iou' in loss_name:
            attr_name = 'loss_iou'
        elif 'loss_mask' in loss_name:
            attr_name = 'loss_mask'
        else:
            return 1.0

        if loss_name.startswith('rpn_'):
            return self._get_loss_module_weight(self.rpn_head, attr_name)

        for module in (
                getattr(self.roi_head, 'bbox_head', None),
                getattr(self.roi_head, 'mask_head', None),
                self.roi_head):
            weight = self._get_loss_module_weight(module, attr_name)
            if weight != 1.0 or getattr(module, attr_name, None) is not None:
                return weight
        return 1.0

    def extract_feat(self, batch_inputs: Tensor,
                     metainfo: SampleList,
                     cur_epoch=None,
                     cur_iter=None,
                     batch_data_samples=None) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        x, loss_mat = self.backbone(batch_inputs, metainfo, cur_epoch, cur_iter,
                                    batch_data_samples)
        if self.with_neck:
            x = self.neck(x)
        if self.training:
            return x, loss_mat
        else:
            return x

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList,
             cur_epoch=None,
             cur_iter=None,
             gts: Tensor = None) -> dict:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (List[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components
        """
        if cur_epoch is not None and self.freeze_isp_epochs > 0:
            if cur_epoch < self.freeze_isp_epochs and not self._isp_frozen:
                self._freeze_isp_modules()
            elif cur_epoch >= self.freeze_isp_epochs and self._isp_frozen:
                self._unfreeze_isp_modules()

        self.backbone.skip_isp_loss = self._isp_frozen
        self.backbone.current_enh_loss_weight = 1.0

        device = batch_inputs.device
        metainfo = [batch_data_samples[i].metainfo
                    for i in range(len(batch_data_samples))]
        metainfo = self.dict_to_tensor(batch_data_samples, device)

        B, _, _, _ = batch_inputs.shape
        ratio = metainfo.pop('ratio').view(B, 1, 1, 1)
        batch_inputs = normlize(batch_inputs, metainfo['white_level'],
                                metainfo['black_level'])
        if self.addnoise:
            with torch.no_grad():
                scale = metainfo['white_level'] - metainfo['black_level']
                batch_inputs = self.noise_g(batch_inputs, scale, ratio)
                batch_inputs = torch.clip(batch_inputs, 0., 1)
        else:
            batch_inputs = batch_inputs * ratio

        def compute_det_losses(x):
            losses = dict()
            if self.with_rpn:
                proposal_cfg = self.train_cfg.get('rpn_proposal',
                                                  self.test_cfg.rpn)
                rpn_data_samples = copy.deepcopy(batch_data_samples)
                for data_sample in rpn_data_samples:
                    data_sample.gt_instances.labels = torch.zeros_like(
                        data_sample.gt_instances.labels)

                rpn_losses, rpn_results_list = self.rpn_head.loss_and_predict(
                    x, rpn_data_samples, proposal_cfg=proposal_cfg)
                keys = rpn_losses.keys()
                for key in list(keys):
                    if 'loss' in key and 'rpn' not in key:
                        rpn_losses[f'rpn_{key}'] = rpn_losses.pop(key)
                losses.update(rpn_losses)
            else:
                assert batch_data_samples[0].get('proposals', None) is not None
                rpn_results_list = [
                    data_sample.proposals for data_sample in batch_data_samples
                ]

            roi_losses = self.roi_head.loss(x, rpn_results_list,
                                            batch_data_samples)
            losses.update(roi_losses)

            # RPN proposals + GT boxes
            self._visualize_det_training(
                rpn_results_list, batch_data_samples, losses,
                cur_epoch=cur_epoch, cur_iter=cur_iter)

            return losses

        if self.loss_weight_schedule is not None and cur_iter is not None:
            enh_w, det_w = self._get_loss_weights(cur_iter)
            self.backbone.current_enh_loss_weight = enh_w
            in_warmup = det_w == 0.0

            if in_warmup and self._lws_freeze and not self._det_frozen:
                self._freeze_det_modules()
            elif not in_warmup and self._det_frozen and self.detection_mode:
                self._unfreeze_det_modules()

            preset_weights = getattr(self.backbone, '_current_preset_weights',
                                     {})
            dev = batch_inputs.device

            if in_warmup:
                _, loss_dict = self.backbone(batch_inputs, metainfo, cur_epoch,
                                             cur_iter, batch_data_samples)
                losses = {}
                if not self._isp_frozen:
                    for k, v in loss_dict.items():
                        losses[f'{k}/value'] = self._scale_loss(v, enh_w)
                        pw = preset_weights.get(k, 1.0)
                        losses[f'{k}/abs_weight'] = torch.tensor(
                            pw * enh_w, device=dev)
            else:
                x, loss_dict = self.extract_feat(
                    batch_inputs,
                    metainfo,
                    cur_epoch,
                    cur_iter,
                    batch_data_samples=batch_data_samples)
                det_losses = compute_det_losses(x)
                losses = {}
                for k, v in det_losses.items():
                    losses[f'{k}/value'] = self._scale_loss(v, det_w)
                    det_pw = self._get_det_preset_weight(k)
                    losses[f'{k}/abs_weight'] = torch.tensor(
                        det_pw * det_w, device=dev)
                if not self._isp_frozen:
                    for k, v in loss_dict.items():
                        losses[f'{k}/value'] = self._scale_loss(v, enh_w)
                        pw = preset_weights.get(k, 1.0)
                        losses[f'{k}/abs_weight'] = torch.tensor(
                            pw * enh_w, device=dev)

            losses['_sched_weight/enh'] = torch.tensor(enh_w, device=dev)
            losses['_sched_weight/det'] = torch.tensor(det_w, device=dev)
            return losses

        x, loss_dict = self.extract_feat(batch_inputs, metainfo, cur_epoch,
                                         cur_iter,
                                         batch_data_samples=batch_data_samples)
        if self.detection_mode:
            losses = compute_det_losses(x)
            if not self._isp_frozen:
                losses.update(loss_dict)
        else:
            losses = loss_dict

        return losses
        

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                cur_epoch=None,
                rescale: bool = True) -> SampleList:
        """Predict results from a batch of inputs and data samples with post-
        processing.

        Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (List[:obj:`DetDataSample`]): The Data
                Samples. It usually includes information such as
                `gt_instance`, `gt_panoptic_seg` and `gt_sem_seg`.
            rescale (bool): Whether to rescale the results.
                Defaults to True.

        Returns:
            list[:obj:`DetDataSample`]: Return the detection results of the
            input images. The returns value is DetDataSample,
            which usually contain 'pred_instances'. And the
            ``pred_instances`` usually contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
                - masks (Tensor): Has a shape (num_instances, H, W).
        """
        # process metadata batch
        device = batch_inputs.device
        metainfo = [batch_data_samples[i].metainfo
                    for i in range(len(batch_data_samples))]
        metainfo = self.dict_to_tensor(batch_data_samples, device)
        
         # normalize
        ratio = metainfo.pop('ratio')
        B, _, _, _ = batch_inputs.shape
        batch_inputs = normlize(batch_inputs, metainfo['white_level'],
                                metainfo['black_level'])
        if self.addnoise:
            with torch.no_grad():
                scale = metainfo['white_level'] - metainfo['black_level']
                batch_inputs = self.noise_g(batch_inputs, scale,
                                            ratio.view(B, 1, 1, 1))
                batch_inputs = torch.clip(batch_inputs, 0., 1)
        else:
            batch_inputs = batch_inputs * ratio.view(B, 1, 1, 1)

        assert self.with_bbox, 'Bbox head must be implemented.'
        x = self.extract_feat(batch_inputs,
                              metainfo,
                              cur_epoch=cur_epoch,
                              batch_data_samples=batch_data_samples)

        # If there are no pre-defined proposals, use RPN to get proposals
        if batch_data_samples[0].get('proposals', None) is None:
            rpn_results_list = self.rpn_head.predict(
                x, batch_data_samples, rescale=False)
        else:
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]

        results_list = self.roi_head.predict(
            x, rpn_results_list, batch_data_samples, rescale=rescale)

        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples
    
    def dict_to_tensor(self, metainfo, device):
        ccm = []
        wb = []
        iso = []
        white_level = []
        black_level = []
        exp_time = []
        ratio = []
        for i in range(len(metainfo)):
            ccm.append(metainfo[i].metainfo.pop('ccm'))
            wb.append(metainfo[i].metainfo.pop('wb'))
            iso.append(metainfo[i].metainfo.pop('iso'))
            white_level.append(metainfo[i].metainfo.pop('white_level'))
            black_level.append(metainfo[i].metainfo.pop('black_level'))
            exp_time.append(metainfo[i].metainfo.pop('exp_time'))
            ratio.append(metainfo[i].metainfo.pop('ratio'))
        ccm = torch.stack(ccm)
        wb = torch.stack(wb)
        white_level = torch.stack(white_level)
        black_level = torch.stack(black_level)
        iso = torch.stack(iso)
        exp_time = torch.stack(exp_time)
        ratio = torch.stack(ratio)
        params = {}
        params['ccm'] = ccm.to(device)
        params['wb'] = wb.to(device)
        params['iso'] = iso.to(device)
        params['white_level'] = white_level.to(device)
        params['black_level'] = black_level.to(device)
        params['exp_time'] = exp_time.to(device)
        params['ratio'] = ratio.to(device)

        return params

    def _profile_gradients(self, cur_iter, cur_epoch=None):
        """，

        ， L2 
        """
        from mmengine.logging import MMLogger

        # 
        module_groups = OrderedDict([
            ('ISP.params_predictor', lambda n: 'backbone.params_predictor' in n),
            ('ISP.nonlinear', lambda n: 'backbone.nonlinear' in n),
            ('ISP.other', lambda n: n.startswith('backbone.') and not any(
                n.startswith(f'backbone.{p}') for p in self._RESNET_PREFIXES) 
                and 'params_predictor' not in n and 'nonlinear' not in n),
            ('ResNet.conv1+bn1', lambda n: any(n.startswith(f'backbone.{p}') for p in ('conv1', 'bn1', 'norm1'))),
            ('ResNet.layer1', lambda n: n.startswith('backbone.layer1')),
            ('ResNet.layer2', lambda n: n.startswith('backbone.layer2')),
            ('ResNet.layer3', lambda n: n.startswith('backbone.layer3')),
            ('ResNet.layer4', lambda n: n.startswith('backbone.layer4')),
            ('FPN', lambda n: n.startswith('neck.')),
            ('RPNHead', lambda n: n.startswith('rpn_head.')),
            ('RoI.bbox_extractor', lambda n: n.startswith('roi_head.bbox_roi_extractor')),
            ('RoI.bbox_head.shared_fcs', lambda n: 'roi_head.bbox_head.shared_fcs' in n),
            ('RoI.bbox_head.fc_cls', lambda n: 'roi_head.bbox_head.fc_cls' in n),
            ('RoI.bbox_head.fc_reg', lambda n: 'roi_head.bbox_head.fc_reg' in n),
            ('RoI.other', lambda n: n.startswith('roi_head.') and 'bbox_roi_extractor' not in n 
                and 'shared_fcs' not in n and 'fc_cls' not in n and 'fc_reg' not in n),
        ])

        # 
        group_stats = OrderedDict()
        for group_name in module_groups:
            group_stats[group_name] = {
                'grad_l2_sq': 0.0, 'grad_max': 0.0,
                'param_max': 0.0, 'num_params': 0, 'has_grad': False
            }

        unmatched_params = []
        for name, p in self.named_parameters():
            if p.grad is None:
                continue
            g = p.grad.detach()
            grad_l2_sq = float(g.to(torch.float64).norm(2).item() ** 2)
            grad_max = float(g.abs().max().item())
            param_max = float(p.detach().abs().max().item())

            matched = False
            for group_name, match_fn in module_groups.items():
                if match_fn(name):
                    s = group_stats[group_name]
                    s['grad_l2_sq'] += grad_l2_sq
                    s['grad_max'] = max(s['grad_max'], grad_max)
                    s['param_max'] = max(s['param_max'], param_max)
                    s['num_params'] += p.numel()
                    s['has_grad'] = True
                    matched = True
                    break
            if not matched:
                unmatched_params.append(name)

        # 
        total_grad_l2 = sum(s['grad_l2_sq'] for s in group_stats.values()) ** 0.5

        # 
        header = (f"\n{'='*90}\n"
                  f"[Grad Profile] iter={cur_iter}"
                  f"{f' epoch={cur_epoch}' if cur_epoch is not None else ''}"
                  f" total_grad_norm={total_grad_l2:.4f}\n"
                  f"{'='*90}")
        lines = [header]
        lines.append(f"{'Module':<28} {'grad_L2':>12} {'grad_max':>12} {'param_max':>12} {'num_params':>12}")
        lines.append(f"{'-'*28} {'-'*12} {'-'*12} {'-'*12} {'-'*12}")

        for group_name, s in group_stats.items():
            if not s['has_grad']:
                lines.append(f"{group_name:<28} {'(frozen)':>12}")
                continue
            grad_l2 = s['grad_l2_sq'] ** 0.5
            flag = ' ⚠️' if grad_l2 > total_grad_l2 * 0.5 else '' # 50%
            lines.append(
                f"{group_name:<28} {grad_l2:>12.4f} {s['grad_max']:>12.6f} "
                f"{s['param_max']:>12.6f} {s['num_params']:>12d}{flag}")

        lines.append(f"{'='*90}")
        msg = '\n'.join(lines)

        try:
            logger = MMLogger.get_current_instance()
            logger.info(msg)
        except Exception:
            print(msg)

        # 
        try:
            if not hasattr(self, '_grad_profile_dir'):
                logger = MMLogger.get_current_instance()
                if hasattr(logger, 'log_file') and logger.log_file is not None:
                    log_dir = os.path.dirname(logger.log_file)
                    self._grad_profile_dir = log_dir
                else:
                    self._grad_profile_dir = 'work_dirs'
            log_path = os.path.join(self._grad_profile_dir, 'grad_profile.log')
            with open(log_path, 'a') as f:
                f.write(msg + '\n')
        except Exception:
            pass


    def _visualize_det_training(self, rpn_results_list, batch_data_samples,
                                det_losses, cur_epoch=None, cur_iter=None):
        """ RPN proposals GT boxes

         save_interval ，：
        - GT boxes（）
        - RPN proposals Top-N（score，，score）
        - loss 

        Args:
            rpn_results_list: RPN proposal 
            batch_data_samples: GT 
            det_losses: 
            cur_epoch: epoch
            cur_iter: 
        """
        save_interval = 50
        top_n_proposals = 50 # top-N proposal

        if not hasattr(self, '_det_vis_cnt'):
            self._det_vis_cnt = 0
            from mmengine.logging import MMLogger
            logger = MMLogger.get_current_instance()
            if hasattr(logger, 'log_file') and logger.log_file is not None:
                log_dir = os.path.dirname(logger.log_file)
                self._det_vis_dir = os.path.join(log_dir, 'det_training_vis')
            else:
                timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                self._det_vis_dir = f'work_dirs/det_training_vis_{timestamp}'
            os.makedirs(self._det_vis_dir, exist_ok=True)

        self._det_vis_cnt += 1
        if self._det_vis_cnt % save_interval != 0:
            return

        # backbone 
        vis_image = getattr(self.backbone, '_last_vis_image', None)
        if vis_image is None:
            return

        try:
            img_np = vis_image[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)
            H, W = img_np.shape[:2]

            # GT boxes labels
            gt_bboxes = []
            gt_labels = []
            if (hasattr(batch_data_samples[0], 'gt_instances')
                    and hasattr(batch_data_samples[0].gt_instances, 'bboxes')):
                gt_bboxes = batch_data_samples[0].gt_instances.bboxes.detach().cpu().numpy()
                if hasattr(batch_data_samples[0].gt_instances, 'labels'):
                    gt_labels = batch_data_samples[0].gt_instances.labels.detach().cpu().numpy()

            # RPN proposals（）
            # ：StandardRoIHead.loss() bboxes priors
            rpn_result = rpn_results_list[0]
            if hasattr(rpn_result, 'priors'):
                rpn_bboxes = rpn_result.priors.detach().cpu().numpy()
            else:
                rpn_bboxes = rpn_result.bboxes.detach().cpu().numpy()
            rpn_scores = rpn_result.scores.detach().cpu().numpy()

            # score top-N
            sorted_idx = rpn_scores.argsort()[::-1][:top_n_proposals]
            rpn_bboxes_top = rpn_bboxes[sorted_idx]
            rpn_scores_top = rpn_scores[sorted_idx]

            # 2x2 
            fig, axes = plt.subplots(2, 2, figsize=(24, 18))

            # ========== Panel 1: GT boxes（）==========
            ax = axes[0, 0]
            ax.imshow(img_np)
            for i, bbox in enumerate(gt_bboxes):
                x1, y1, x2, y2 = bbox
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2.5, edgecolor='lime', facecolor='none')
                ax.add_patch(rect)
                label_str = f'cls={gt_labels[i]}' if len(gt_labels) > i else 'GT'
                ax.text(x1, max(y1 - 4, 0), label_str,
                        color='white', fontsize=9,
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor='green', alpha=0.7))
            ax.set_title(f'GT Boxes ({len(gt_bboxes)} objects)', fontsize=14)
            ax.axis('off')

            # ========== Panel 2: GT + RPN proposals Top-N ==========
            ax = axes[0, 1]
            ax.imshow(img_np)
            # proposals（）， score 
            for i, (bbox, score) in enumerate(zip(
                    rpn_bboxes_top[::-1], rpn_scores_top[::-1])):
                x1, y1, x2, y2 = bbox
                alpha = 0.3 + 0.7 * score # score 
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=1.0, edgecolor='cyan',
                    facecolor='cyan', alpha=alpha * 0.15,
                    linestyle='--')
                ax.add_patch(rect)
            # GT（）
            for bbox in gt_bboxes:
                x1, y1, x2, y2 = bbox
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2.5, edgecolor='lime', facecolor='none')
                ax.add_patch(rect)
            ax.set_title(
                f'GT (green) + RPN Proposals Top-{top_n_proposals} (cyan)\n'
                f'Total proposals: {len(rpn_bboxes)}',
                fontsize=14)
            ax.axis('off')

            # ========== Panel 3: Top-10 proposals with scores ==========
            ax = axes[1, 0]
            ax.imshow(img_np)
            top_show = min(10, len(rpn_bboxes_top))
            colors_top = plt.cm.hot(rpn_scores_top[:top_show])
            for i in range(top_show):
                x1, y1, x2, y2 = rpn_bboxes_top[i]
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2.0, edgecolor=colors_top[i],
                    facecolor='none')
                ax.add_patch(rect)
                ax.text(x2, y1, f'{rpn_scores_top[i]:.3f}',
                        color='white', fontsize=8,
                        bbox=dict(boxstyle='round,pad=0.2',
                                  facecolor='red', alpha=0.6))
            # GT
            for bbox in gt_bboxes:
                x1, y1, x2, y2 = bbox
                rect = patches.Rectangle(
                    (x1, y1), x2 - x1, y2 - y1,
                    linewidth=2.5, edgecolor='lime',
                    facecolor='none', linestyle='-')
                ax.add_patch(rect)
            ax.set_title(
                f'GT (green) + Top-{top_show} Proposals with Scores (hot)',
                fontsize=14)
            ax.axis('off')

            # ========== Panel 4: Loss ==========
            ax = axes[1, 1]
            ax.axis('off')
            loss_text = f'Iter: {self._det_vis_cnt}'
            if cur_epoch is not None:
                loss_text += f' | Epoch: {cur_epoch}'
            if cur_iter is not None:
                loss_text += f' | Global Iter: {cur_iter}'
            loss_text += '\n' + '=' * 50 + '\n\n'
            for k, v in det_losses.items():
                if isinstance(v, torch.Tensor):
                    val = v.mean().item()
                elif isinstance(v, (list, tuple)):
                    val = sum(x.mean().item() for x in v) / len(v)
                else:
                    val = v
                loss_text += f'{k}: {val:.6f}\n'
            loss_text += '\n' + '=' * 50 + '\n'
            loss_text += f'Total proposals: {len(rpn_bboxes)}\n'
            loss_text += f'GT boxes: {len(gt_bboxes)}\n'
            if len(rpn_scores) > 0:
                loss_text += (f'Proposal score range: '
                              f'[{rpn_scores.min():.4f}, '
                              f'{rpn_scores.max():.4f}]\n')
                loss_text += f'Proposal score mean: {rpn_scores.mean():.4f}\n'
            ax.text(0.05, 0.95, loss_text,
                    transform=ax.transAxes,
                    fontsize=11, verticalalignment='top',
                    fontfamily='monospace',
                    bbox=dict(boxstyle='round',
                              facecolor='wheat', alpha=0.8))
            ax.set_title('Detection Losses & Stats', fontsize=14)

            plt.tight_layout()
            epoch_str = f'_epoch_{cur_epoch}' if cur_epoch is not None else ''
            save_path = os.path.join(
                self._det_vis_dir,
                f'det_iter_{self._det_vis_cnt:06d}{epoch_str}.png')
            plt.savefig(save_path, dpi=100, bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            # 
            import traceback
            traceback.print_exc()
            print(f'[Warning] Det visualization failed: {e}')

    def register_hooks(self):
        # hooks 
        for name, layer in self.backbone.denoiser.encoder.named_children():
            layer.register_backward_hook(self.get_encoder_grad_hook(name))
        for name, layer in self.backbone.denoiser.decoder.named_children():
            layer.register_backward_hook(self.get_decoder_grad_hook(name))

    def get_decoder_grad_hook(self, name):
        def hook(module, grad_input, grad_output):
            self.decoder_layer_grads[name] = grad_output[0] # 
        return hook

    def build_noise_g(self, opt):
        opt = deepcopy(opt)
        noise_g_class = eval(opt.pop('type'))
        return noise_g_class(opt, device=get_module_device(self))

    def _forward(self,
                 batch_inputs: Tensor,
                 batch_data_samples: OptSampleList = None,
                 cur_epoch=None) -> Tuple[Tensor]:
        device = batch_inputs.device
        metainfo = [batch_data_samples[i].metainfo
                    for i in range(len(batch_data_samples))]
        metainfo = self.dict_to_tensor(batch_data_samples, device)

        B, _, _, _ = batch_inputs.shape
        ratio = metainfo.pop('ratio').view(B, 1, 1, 1)
        batch_inputs = normlize(batch_inputs, metainfo['white_level'],
                                metainfo['black_level'])
        if self.addnoise:
            with torch.no_grad():
                scale = metainfo['white_level'] - metainfo['black_level']
                batch_inputs = self.noise_g(batch_inputs, scale, ratio)
                batch_inputs = torch.clip(batch_inputs, 0., 1)
        else:
            batch_inputs = batch_inputs * ratio

        x = self.extract_feat(batch_inputs,
                              metainfo,
                              cur_epoch=cur_epoch,
                              batch_data_samples=batch_data_samples)

        if self.with_rpn:
            rpn_results_list = self.rpn_head.predict(
                x, batch_data_samples, rescale=False)
        else:
            assert batch_data_samples[0].get('proposals', None) is not None
            rpn_results_list = [
                data_sample.proposals for data_sample in batch_data_samples
            ]
        roi_outs = self.roi_head.forward(x, rpn_results_list,
                                         batch_data_samples)
        return (roi_outs, )
    
    def get_encoder_grad_hook(self, name):
        def hook(module, grad_input, grad_output):
            self.encoder_layer_grads[name] = grad_output[0] # 
        return hook
