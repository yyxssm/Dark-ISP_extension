import logging
import math
import os
from typing import Dict, List, Optional, Tuple, Union

os.environ.setdefault('MMDET_LIGHT_IMPORT', '0')

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmengine.logging import print_log
from mmengine.optim import OptimWrapper
from torch import Tensor

from mmseg.registry import MODELS
from mmseg.utils import (ConfigType, OptConfigType, OptMultiConfig,
                         OptSampleList, SampleList, add_prefix)
from .encoder_decoder import EncoderDecoder

from mmdet.models.backbones.LED_Adapter.utils import normlize


@MODELS.register_module()
class RAWEncoderDecoder(EncoderDecoder):
    """EncoderDecoder that handles RAW image input with ISP processing.

    Mirrors the training-stage logic from det framework's SingleStageRAWDetector:
    ISP freeze/unfreeze, loss weight scheduling, ISP gradient accumulation.
    """

    _RESNET_PREFIXES = ('conv1', 'bn1', 'norm1', 'stem', 'maxpool',
                        'layer1', 'layer2', 'layer3', 'layer4',
                        'layers', 'patch_embed', 'swin_backbone',
                        'disentangle_head')

    def __init__(self,
                 backbone: ConfigType,
                 decode_head: ConfigType,
                 neck: OptConfigType = None,
                 auxiliary_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 pretrained: Optional[str] = None,
                 init_cfg: OptMultiConfig = None,
                 segmentation_mode: bool = True,
                 loss_weight_schedule: OptConfigType = None,
                 freeze_isp_epochs: int = 0,
                 isp_update_interval: int = 1,
                 ) -> None:
        super().__init__(
            backbone=backbone,
            decode_head=decode_head,
            neck=neck,
            auxiliary_head=auxiliary_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            pretrained=pretrained,
            init_cfg=init_cfg)

        self.segmentation_mode = segmentation_mode
        self.loss_weight_schedule = loss_weight_schedule
        self._seg_frozen = False
        self.freeze_isp_epochs = freeze_isp_epochs
        self.isp_update_interval = isp_update_interval
        self._isp_frozen = False

        if self.freeze_isp_epochs > 0:
            self._freeze_isp_modules()

        if loss_weight_schedule is not None:
            s = loss_weight_schedule
            self._lws_warmup_iters = s['warmup_iters']
            self._lws_seg_start = s.get('seg_loss_start_iter', s['warmup_iters'])
            self._lws_cosine_end = s['cosine_anneal_end_iter']
            self._lws_enh_w = s.get('enh_loss_weight', [1.0, 0.1])
            self._lws_seg_w = s.get('seg_loss_weight', [0.1, 1.0])
            self._lws_freeze = s.get('freeze_seg_during_warmup', True)
            if self._lws_freeze:
                self._freeze_seg_modules()

        if not segmentation_mode:
            self._freeze_seg_modules()

    def forward(self,
                inputs: Tensor,
                gts: Tensor = None,
                cur_epoch: int = None,
                cur_iter: int = None,
                data_samples: OptSampleList = None,
                mode: str = 'tensor'):
        if mode == 'loss':
            if gts is not None:
                return self.loss(inputs, data_samples, gts)
            return self.loss(
                inputs,
                data_samples,
                cur_epoch=cur_epoch,
                cur_iter=cur_iter)
        if mode == 'predict':
            return self.predict(inputs, data_samples, cur_epoch=cur_epoch)
        if mode == 'tensor':
            return self._forward(inputs, data_samples)
        raise RuntimeError(f'Invalid mode "{mode}". '
                           'Only supports loss, predict and tensor mode')

    # ---- ISP param identification ----
    def _is_isp_param(self, name: str) -> bool:
        if not name.startswith('backbone.'):
            return False
        sub = name[len('backbone.'):]
        return not sub.startswith(self._RESNET_PREFIXES)

    # ---- ISP freeze/unfreeze ----
    def _freeze_isp_modules(self):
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
        print_log(f'[ISP freeze] froze {cnt} ISP parameters', logger='current', level=logging.INFO)

    def _unfreeze_isp_modules(self):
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

    # ---- Seg module freeze/unfreeze ----
    def _freeze_seg_modules(self):
        for module in [self.decode_head]:
            if module is not None:
                module.eval()
                for p in module.parameters():
                    p.requires_grad = False
        if self.with_neck:
            self.neck.eval()
            for p in self.neck.parameters():
                p.requires_grad = False
        self._seg_frozen = True

    def _unfreeze_seg_modules(self):
        for module in [self.decode_head]:
            if module is not None:
                module.train()
                for p in module.parameters():
                    p.requires_grad = True
        if self.with_neck:
            self.neck.train()
            for p in self.neck.parameters():
                p.requires_grad = True
        self._seg_frozen = False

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

    # ---- Loss weight scheduling (cosine annealing, synced from det) ----
    @staticmethod
    def _scale_loss(v, w):
        return [x * w for x in v] if isinstance(v, (list, tuple)) else v * w

    @staticmethod
    def _is_loss_key(key: str) -> bool:
        return 'loss' in key

    def _get_loss_weights(self, cur_iter):
        if cur_iter < self._lws_seg_start:
            return self._lws_enh_w[0], 0.0
        progress = (cur_iter - self._lws_seg_start) / max(self._lws_cosine_end - self._lws_seg_start, 1)
        progress = min(progress, 1.0)
        cosine_factor = 0.5 * (1.0 + math.cos(math.pi * progress))
        enh_w = self._lws_enh_w[1] + (self._lws_enh_w[0] - self._lws_enh_w[1]) * cosine_factor
        seg_w = self._lws_seg_w[1] + (self._lws_seg_w[0] - self._lws_seg_w[1]) * cosine_factor
        return enh_w, seg_w

    @staticmethod
    def _should_skip_enh_loss(enh_w: float) -> bool:
        return enh_w <= 0.0

    # ---- ISP gradient accumulation (synced from det train_step) ----
    def train_step(self, data: Union[dict, tuple, list],
                   optim_wrapper: OptimWrapper,
                   cur_epoch=None,
                   cur_iter=None) -> Dict[str, torch.Tensor]:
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

    # ---- Metadata processing ----
    @staticmethod
    def _dict_to_tensor(metainfo_list, device, dtype=torch.float32):
        keys = ['iso', 'wb', 'white_level', 'black_level', 'ccm', 'exp_time', 'ratio']
        params = {}
        for k in keys:
            vals = [m[k] for m in metainfo_list]
            params[k] = torch.stack(vals).to(device=device, dtype=dtype)
        return params

    def _preprocess_raw(self, batch_inputs, batch_data_samples):
        device = batch_inputs.device
        metainfo_list = [s.metainfo for s in batch_data_samples]
        metainfo = self._dict_to_tensor(
            metainfo_list, device, dtype=batch_inputs.dtype)
        B = batch_inputs.shape[0]
        ratio = metainfo.pop('ratio').view(B, 1, 1, 1)
        batch_inputs = normlize(batch_inputs, metainfo['white_level'], metainfo['black_level'])
        batch_inputs = batch_inputs * ratio
        return batch_inputs, metainfo

    def extract_feat(self, inputs: Tensor) -> List[Tensor]:
        metainfo = getattr(self, '_current_metainfo', None)
        batch_data_samples = getattr(self, '_current_data_samples', None)
        x = self.backbone(inputs, batch_data_samples=batch_data_samples, metainfo=metainfo)
        if isinstance(x, tuple) and len(x) == 2 and x[1] is None:
            x = x[0]
        if self.with_neck:
            x = self.neck(x)
        return x

    # ---- Core loss with loss_weight_schedule support ----
    def loss(self, inputs: Tensor, data_samples: SampleList,
             cur_epoch: int = None, cur_iter: int = None) -> dict:
        if cur_epoch is not None and self.freeze_isp_epochs > 0:
            if cur_epoch < self.freeze_isp_epochs and not self._isp_frozen:
                self._freeze_isp_modules()
            elif cur_epoch >= self.freeze_isp_epochs and self._isp_frozen:
                self._unfreeze_isp_modules()

        inputs, metainfo = self._preprocess_raw(inputs, data_samples)
        self._current_metainfo = metainfo
        self._current_data_samples = data_samples

        backbone_losses = {}
        dev = inputs.device

        if self.loss_weight_schedule is not None and cur_iter is not None:
            enh_w, seg_w = self._get_loss_weights(cur_iter)
            self.backbone.skip_isp_loss = (
                self._isp_frozen or self._should_skip_enh_loss(enh_w))
            in_warmup = (seg_w == 0.0)

            if in_warmup and self._lws_freeze and not self._seg_frozen:
                self._freeze_seg_modules()
            elif not in_warmup and self._seg_frozen:
                self._unfreeze_seg_modules()

            x = self.extract_feat(inputs)

            losses = {}
            if hasattr(self.backbone, '_backbone_losses') and self.backbone._backbone_losses:
                if not self._isp_frozen:
                    for k, v in self.backbone._backbone_losses.items():
                        losses[f'backbone.{k}/value'] = self._scale_loss(v, enh_w)

            if not in_warmup:
                seg_losses = self._decode_head_forward_train(x, data_samples)
                for k, v in seg_losses.items():
                    if self._is_loss_key(k):
                        v = self._scale_loss(v, seg_w)
                    losses[f'{k}/value'] = v
                if self.with_auxiliary_head:
                    aux_losses = self._auxiliary_head_forward_train(x, data_samples)
                    for k, v in aux_losses.items():
                        if self._is_loss_key(k):
                            v = self._scale_loss(v, seg_w)
                        losses[f'{k}/value'] = v

            losses['_sched_weight/enh'] = torch.tensor(enh_w, device=dev)
            losses['_sched_weight/seg'] = torch.tensor(seg_w, device=dev)
        else:
            self.backbone.skip_isp_loss = self._isp_frozen
            x = self.extract_feat(inputs)

            losses = dict()
            if hasattr(self.backbone, '_backbone_losses') and self.backbone._backbone_losses:
                if not self._isp_frozen:
                    losses.update(add_prefix(self.backbone._backbone_losses, 'backbone'))

            if self.segmentation_mode:
                loss_decode = self._decode_head_forward_train(x, data_samples)
                losses.update(loss_decode)
                if self.with_auxiliary_head:
                    loss_aux = self._auxiliary_head_forward_train(x, data_samples)
                    losses.update(loss_aux)

        return losses

    def predict(self, inputs: Tensor,
                data_samples: OptSampleList = None,
                cur_epoch: int = None) -> SampleList:
        if data_samples is not None:
            batch_img_metas = [s.metainfo.copy() for s in data_samples]
        else:
            batch_img_metas = [
                dict(ori_shape=inputs.shape[2:], img_shape=inputs.shape[2:],
                     pad_shape=inputs.shape[2:], padding_size=[0, 0, 0, 0])
            ] * inputs.shape[0]

        inputs, metainfo = self._preprocess_raw(inputs, data_samples)
        self._current_metainfo = metainfo
        self._current_data_samples = data_samples
        prepared_full_vis = self._prepare_full_image_slide_visualization(
            inputs, data_samples, metainfo)

        if prepared_full_vis:
            self._current_data_samples = None
        try:
            seg_logits = self.inference(inputs, batch_img_metas)
        finally:
            self._current_data_samples = data_samples
        return self.postprocess_result(seg_logits, data_samples)

    def _prepare_full_image_slide_visualization(self, inputs: Tensor,
                                                data_samples: OptSampleList,
                                                metainfo: dict) -> bool:
        """Store full-image ISP visualization before slide crops overwrite it."""
        if data_samples is None:
            return False
        if self.test_cfg.get('mode', 'whole') != 'slide':
            return False
        if not hasattr(self.backbone, '_forward_enhance_only'):
            return False

        with torch.no_grad():
            self.backbone._forward_enhance_only(
                inputs, batch_data_samples=data_samples, metainfo=metainfo)
        return any(
            sample.metainfo.get('enhanced_img', None) is not None
            for sample in data_samples)

    def encode_decode(self, inputs: Tensor,
                      batch_img_metas: List[dict]) -> Tensor:
        x = self.extract_feat(inputs)
        seg_logits = self.decode_head.predict(x, batch_img_metas, self.test_cfg)
        return seg_logits

    def _forward(self, inputs: Tensor,
                 data_samples: OptSampleList = None) -> Tensor:
        inputs, metainfo = self._preprocess_raw(inputs, data_samples)
        self._current_metainfo = metainfo
        self._current_data_samples = data_samples
        x = self.extract_feat(inputs)
        return self.decode_head.forward(x)
