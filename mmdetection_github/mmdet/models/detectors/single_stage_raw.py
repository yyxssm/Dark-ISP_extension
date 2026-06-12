from .single_stage import SingleStageDetector
from typing import Dict, List, Tuple, Union
import math
import torch
import yaml
from copy import deepcopy
from torch import Tensor
#from torch.nn.functional import interpolate
import torch.nn.functional as F
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import (ConfigType, OptConfigType, OptMultiConfig,
                         get_module_device)
from mmdet.models.backbones.LED_Adapter.utils import normlize
from mmdet.models.detectors.noise_utils import VirtualNoisyPairGenerator
from .base import BaseDetector
from torch import nn
import torchvision
import os
from collections import OrderedDict
from mmengine.optim import OptimWrapper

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
class SingleStageRAWDetector(SingleStageDetector):
    # backboneResNet
    _RESNET_PREFIXES = ('conv1', 'bn1', 'norm1', 'stem', 'maxpool',
                        'layer1', 'layer2', 'layer3', 'layer4')

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 bbox_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 cri_pix: OptConfigType = None,
                 noise_optpath = None,
                 detection_mode: bool = True,
                 loss_weight_schedule: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 # ---- ----
                 freeze_isp_epochs: int = 0,
                 isp_update_interval: int = 1,
                 raw_preprocess: str = 'linear',
                 raw_log_max_raw = None,
                 raw_ratio_override = None,
                 raw_clamp_after_ratio: bool = False,
                 ) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg)
        
        self.addnoise = False
        self.detection_mode = detection_mode
        self.loss_weight_schedule = loss_weight_schedule
        self._det_frozen = False
        self.raw_preprocess = raw_preprocess
        self.raw_log_max_raw = raw_log_max_raw
        self.raw_ratio_override = raw_ratio_override
        self.raw_clamp_after_ratio = raw_clamp_after_ratio
        if self.raw_preprocess not in ('linear', 'log'):
            raise ValueError(
                "raw_preprocess must be 'linear' or 'log', "
                f'but got {self.raw_preprocess!r}')

        # 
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
        # ，
        if detection_mode == False:
            self._freeze_det_modules()

        if cri_pix is not None:
            self.cri_pix = MODELS.build(cri_pix)
        if noise_optpath is not None:
            opt = yaml_load(noise_optpath)
            self.addnoise = True
            self.noise_g = self.build_noise_g(opt['noise_g'])

    # ---- ISP ----
    def _is_isp_param(self, name: str) -> bool:
        """ named_parameter ISP （backboneResNet）"""
        if not name.startswith('backbone.'):
            return False
        sub = name[len('backbone.'):]
        return not sub.startswith(self._RESNET_PREFIXES)

    # ---- ISP / ----
    def _freeze_isp_modules(self):
        from mmengine.logging import print_log
        import logging
        cnt = 0
        for name, p in self.named_parameters():
            if self._is_isp_param(name):
                p.requires_grad = False
                cnt += 1
        # ISP eval（ BN running stats）
        for attr in ('params_predictor', 'nonlinear'):
            m = getattr(self.backbone, attr, None)
            if m is not None:
                m.eval()
        self._isp_frozen = True
        print_log(f'[ISP freeze] froze {cnt} ISP parameters', logger='current', level=logging.INFO)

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
        print_log(f'[ISP unfreeze] unfroze {cnt} ISP parameters', logger='current', level=logging.INFO)

    # ---- / ----
    def _freeze_det_modules(self):
        for module in [self.neck, self.bbox_head]:
            if module is not None:
                module.eval()
                for p in module.parameters():
                    p.requires_grad = False
        self._det_frozen = True

    def _unfreeze_det_modules(self):
        for module in [self.neck, self.bbox_head]:
            if module is not None:
                module.train()
                for p in module.parameters():
                    p.requires_grad = True
        self._det_frozen = False

    def train(self, mode=True):
        """ train， ISP model.train() """
        super().train(mode)
        if mode and self._isp_frozen:
            for name, p in self.named_parameters():
                if self._is_isp_param(name):
                    p.requires_grad = False
            for attr in ('params_predictor', 'nonlinear'):
                m = getattr(self.backbone, attr, None)
                if m is not None:
                    m.eval()

    # ---- ISP （） ----
    def _zero_grad_non_isp(self):
        """ ISP ， ISP """
        for name, p in self.named_parameters():
            if not self._is_isp_param(name) and p.grad is not None:
                p.grad.zero_()

    def train_step(self, data: Union[dict, tuple, list],
                   optim_wrapper: OptimWrapper,
                   cur_epoch=None,
                   cur_iter=None) -> Dict[str, torch.Tensor]:
        """ train_step， ISP 

         isp_update_interval=K ：
        - backward，ISP K 
        - detector step + zero_grad
        - K ISP step， ISP 
        """
        use_isp_accum = (self.isp_update_interval > 1
                         and not self._isp_frozen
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
            # ISP，
            if optim_wrapper.should_update():
                optim_wrapper.step()
                optim_wrapper.zero_grad()
        else:
            if is_isp_update_step:
                # ISP ： step，
                optim_wrapper.step()
                optim_wrapper.zero_grad()
            else:
                # ISP ： detector step + ，ISP 
                # 1) ISP 
                isp_grads = {}
                for name, p in self.named_parameters():
                    if self._is_isp_param(name) and p.grad is not None:
                        isp_grads[name] = p.grad.clone()
                        p.grad.zero_() # step ISP

                # 2) detector step
                optim_wrapper.step()

                # 3) zero_grad， ISP 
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

    def _preprocess_raw_inputs(self, batch_inputs: Tensor, metainfo: dict,
                               ratio: Tensor) -> Tensor:
        if self.raw_preprocess == 'linear':
            batch_inputs = normlize(
                batch_inputs, metainfo['white_level'], metainfo['black_level'])
        else:
            b, c, _, _ = batch_inputs.shape
            black_level = metainfo['black_level'].view(b, c, 1, 1)
            raw = torch.clamp(batch_inputs - black_level, min=0.)
            if self.raw_log_max_raw is None:
                max_raw = (metainfo['white_level'] -
                           metainfo['black_level']).view(b, c, 1, 1)
            else:
                max_raw = torch.full_like(raw, float(self.raw_log_max_raw))
            batch_inputs = torch.log1p(raw) / torch.log1p(
                torch.clamp(max_raw, min=1e-6))

        if self.raw_ratio_override is not None:
            ratio = torch.ones_like(ratio) * float(self.raw_ratio_override)
        batch_inputs = batch_inputs * ratio
        if self.raw_clamp_after_ratio:
            batch_inputs = torch.clamp(batch_inputs, 0., 1.)
        return batch_inputs

    def _get_loss_weights(self, cur_iter):
        """iter/ loss 
        
        Returns:
            (enh_weight, det_weight): loss
        """
        if cur_iter < self._lws_det_start:
            return self._lws_enh_w[0], 0.0

        progress = (cur_iter - self._lws_det_start) / max(self._lws_cosine_end - self._lws_det_start, 1)
        progress = min(progress, 1.0)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))

        enh_w = self._lws_enh_w[1] + (self._lws_enh_w[0] - self._lws_enh_w[1]) * cosine_factor
        det_w = self._lws_det_w[1] + (self._lws_det_w[0] - self._lws_det_w[1]) * cosine_factor
        return enh_w, det_w

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList, 
             cur_epoch=None,
             cur_iter=None,
             gts: Tensor = None) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples."""
        # ---- ：epoch freeze/unfreeze ISP ----
        if cur_epoch is not None and self.freeze_isp_epochs > 0:
            if cur_epoch < self.freeze_isp_epochs and not self._isp_frozen:
                self._freeze_isp_modules()
            elif cur_epoch >= self.freeze_isp_epochs and self._isp_frozen:
                self._unfreeze_isp_modules()

        # ISPbackboneloss
        self.backbone.skip_isp_loss = self._isp_frozen
        self.backbone.current_enh_loss_weight = 1.0

        # process metadata batch
        device = batch_inputs.device
        metainfo = [batch_data_samples[i].metainfo for i in range(len(batch_data_samples))]
        metainfo = self.dict_to_tensor(metainfo, device)

        # normalize
        B, _, _, _ = batch_inputs.shape
        
        # FIXME: LODratio
        ratio = metainfo.pop('ratio').view(B,1,1,1)
        
        if self.addnoise:
            batch_inputs = normlize(
                batch_inputs, metainfo['white_level'],
                metainfo['black_level'])
            with torch.no_grad():
                scale = metainfo['white_level'] - metainfo['black_level']
                batch_inputs = self.noise_g(batch_inputs, scale, ratio)
                batch_inputs = torch.clip(batch_inputs, 0., 1)
        else:
            batch_inputs = self._preprocess_raw_inputs(
                batch_inputs, metainfo, ratio)
    
        if self.loss_weight_schedule is not None and cur_iter is not None:
            enh_w, det_w = self._get_loss_weights(cur_iter)
            self.backbone.current_enh_loss_weight = enh_w
            in_warmup = (det_w == 0.0)

            if in_warmup and self._lws_freeze and not self._det_frozen:
                self._freeze_det_modules()
            elif not in_warmup and self._det_frozen:
                self._unfreeze_det_modules()

            preset_weights = getattr(self.backbone, '_current_preset_weights', {})
            dev = batch_inputs.device

            if in_warmup:
                _, loss_dict = self.backbone(batch_inputs, metainfo, cur_epoch, cur_iter, batch_data_samples)
                losses = {}
                if not self._isp_frozen:
                    for k, v in loss_dict.items():
                        losses[f'{k}/value'] = self._scale_loss(v, enh_w)
                        pw = preset_weights.get(k, 1.0)
                        losses[f'{k}/abs_weight'] = torch.tensor(pw * enh_w, device=dev)
            else:
                x, loss_dict = self.extract_feat(batch_inputs, metainfo, cur_epoch, cur_iter,
                                                 batch_data_samples=batch_data_samples)
                det_losses = self.bbox_head.loss(x, batch_data_samples)
                det_preset_map = {}
                for attr_name in ('loss_cls', 'loss_bbox', 'loss_iou'):
                    m = getattr(self.bbox_head, attr_name, None)
                    if m is not None:
                        det_preset_map[attr_name] = getattr(m, 'loss_weight', 1.0)
                losses = {}
                for k, v in det_losses.items():
                    losses[f'{k}/value'] = self._scale_loss(v, det_w)
                    det_pw = det_preset_map.get(k, 1.0)
                    losses[f'{k}/abs_weight'] = torch.tensor(det_pw * det_w, device=dev)
                if not self._isp_frozen:
                    for k, v in loss_dict.items():
                        losses[f'{k}/value'] = self._scale_loss(v, enh_w)
                        pw = preset_weights.get(k, 1.0)
                        losses[f'{k}/abs_weight'] = torch.tensor(pw * enh_w, device=dev)

            losses['_sched_weight/enh'] = torch.tensor(enh_w, device=dev)
            losses['_sched_weight/det'] = torch.tensor(det_w, device=dev)
        else:
            x, loss_dict = self.extract_feat(batch_inputs, metainfo, cur_epoch, cur_iter,
                                             batch_data_samples=batch_data_samples)
            if self.detection_mode:
                losses = self.bbox_head.loss(x, batch_data_samples)
                if not self._isp_frozen:
                    losses.update(loss_dict)
            else:
                losses = loss_dict
        
        return losses

    def dict_to_tensor(self, metainfo, device):
        iso = []
        wb = []
        white_level = []
        black_level = []
        ccm = []
        exp_time = []
        ratio = []
        for i in range(len(metainfo)):
            iso.append(metainfo[i]['iso'])
            wb.append(metainfo[i]['wb'])
            white_level.append(metainfo[i]['white_level'])
            black_level.append(metainfo[i]['black_level'])
            ccm.append(metainfo[i]['ccm'])
            exp_time.append(metainfo[i]['exp_time'])
            ratio.append(metainfo[i]['ratio'])
        iso = torch.stack(iso)
        wb = torch.stack(wb)
        white_level = torch.stack(white_level)
        black_level = torch.stack(black_level)
        ccm = torch.stack(ccm)
        exp_time = torch.stack(exp_time)
        ratio = torch.stack(ratio)
        params = {}
        params['iso'] = iso.to(device)
        params['wb'] = wb.to(device)
        params['white_level'] = white_level.to(device)
        params['black_level'] = black_level.to(device)
        params['ccm'] = ccm.to(device)
        params['exp_time'] = exp_time.to(device)
        params['ratio'] = ratio.to(device)

        return params
    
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
        #print(batch_inputs.shape)
        #save_path = r'/home/mil/cui/mmdetection/SHOW/normal/'
        #check(save_path, batch_inputs)
        x, loss_mat = self.backbone(batch_inputs, metainfo, cur_epoch, cur_iter, batch_data_samples)
        if self.with_neck:
            x = self.neck(x)

        if self.training:
            return x, loss_mat
        else:
            return x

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
            list[:obj:`DetDataSample`]: Detection results of the
            input images. Each DetDataSample usually contain
            'pred_instances'. And the ``pred_instances`` usually
            contains following keys.

                - scores (Tensor): Classification scores, has a shape
                    (num_instance, )
                - labels (Tensor): Labels of bboxes, has a shape
                    (num_instances, ).
                - bboxes (Tensor): Has a shape (num_instances, 4),
                    the last dimension 4 arrange as (x1, y1, x2, y2).
        """
        
        # process metadata batch
        device = batch_inputs.device
        metainfo = [batch_data_samples[i].metainfo for i in range(len(batch_data_samples))]
        metainfo = self.dict_to_tensor(metainfo, device)

        # normalize
        B, _, _, _ = batch_inputs.shape
        ratio = metainfo.pop('ratio').view(B,1,1,1)
        
        if self.addnoise:
            batch_inputs = normlize(
                batch_inputs, metainfo['white_level'],
                metainfo['black_level'])
            with torch.no_grad():
                scale = metainfo['white_level'] - metainfo['black_level']
                batch_inputs = self.noise_g(batch_inputs, scale, ratio)
        else:
            batch_inputs = self._preprocess_raw_inputs(
                batch_inputs, metainfo, ratio)

        x = self.extract_feat(batch_inputs, metainfo, cur_epoch=cur_epoch,
                              batch_data_samples=batch_data_samples)

        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def build_noise_g(self, opt):
        opt = deepcopy(opt)
        noise_g_class = eval(opt.pop('type'))
        return noise_g_class(opt, device=get_module_device(self))
    
    def _forward(self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None,
            cur_epoch=None)-> Tuple[List[Tensor]]:
        # process metadata batch
        device = batch_inputs.device
        metainfo = [batch_data_samples[i].metainfo for i in range(len(batch_data_samples))]
        metainfo = self.dict_to_tensor(metainfo, device)

        # normalize
        B, _, _, _ = batch_inputs.shape
        ratio = metainfo.pop('ratio').view(B,1,1,1)
        
        if self.addnoise:
            batch_inputs = normlize(
                batch_inputs, metainfo['white_level'],
                metainfo['black_level'])
            with torch.no_grad():
                scale = metainfo['white_level'] - metainfo['black_level']
                batch_inputs = self.noise_g(batch_inputs, scale, ratio)
                batch_inputs = torch.clip(batch_inputs, 0., 1)
        else:
            batch_inputs = self._preprocess_raw_inputs(
                batch_inputs, metainfo, ratio)
    
        x = self.extract_feat(batch_inputs, metainfo, cur_epoch=cur_epoch)
        results = self.bbox_head.forward(x)
        return results
        
