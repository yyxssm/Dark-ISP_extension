# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union

from torch import Tensor

from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig

from .base import BaseDetector
from .yola_utils import IIBlock


class YOLABaseDetector(BaseDetector):
    """Single-stage detector with YOLA's illumination invariant front-end."""

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 bbox_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 loss_consistency: ConfigType = dict(
                     type='SmoothL1Loss', loss_weight=1.0, reduction='sum'),
                 kernel_nums: int = 8,
                 kernel_size: int = 3,
                 gtheta: Tuple[float, float] = (0.6, 0.8)) -> None:
        super().__init__(data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.backbone = MODELS.build(backbone)
        if neck is not None:
            self.neck = MODELS.build(neck)

        bbox_head.update(train_cfg=train_cfg)
        bbox_head.update(test_cfg=test_cfg)
        self.bbox_head = MODELS.build(bbox_head)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

        self.iim = IIBlock(
            kernel_nums=kernel_nums, kernel_size=kernel_size, gtheta=gtheta)
        self.loss_consistency = MODELS.build(loss_consistency)

    def _load_from_state_dict(self, state_dict: dict, prefix: str,
                              local_metadata: dict, strict: bool,
                              missing_keys: Union[List[str], str],
                              unexpected_keys: Union[List[str], str],
                              error_msgs: Union[List[str], str]) -> None:
        bbox_head_prefix = prefix + '.bbox_head' if prefix else 'bbox_head'
        bbox_head_keys = [
            k for k in state_dict.keys() if k.startswith(bbox_head_prefix)
        ]
        rpn_head_prefix = prefix + '.rpn_head' if prefix else 'rpn_head'
        rpn_head_keys = [
            k for k in state_dict.keys() if k.startswith(rpn_head_prefix)
        ]
        if len(bbox_head_keys) == 0 and len(rpn_head_keys) != 0:
            for rpn_head_key in rpn_head_keys:
                bbox_head_key = bbox_head_prefix + \
                    rpn_head_key[len(rpn_head_prefix):]
                state_dict[bbox_head_key] = state_dict.pop(rpn_head_key)
        super()._load_from_state_dict(state_dict, prefix, local_metadata,
                                      strict, missing_keys, unexpected_keys,
                                      error_msgs)

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList) -> Union[dict, list]:
        x, feats = self.extract_feat(batch_inputs)
        feat_ii, feat_ii_gma = feats
        losses = self.bbox_head.loss(x, batch_data_samples)
        losses.update(
            {'loss_consist': self.loss_consistency(feat_ii, feat_ii_gma)})
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True) -> SampleList:
        x, _ = self.extract_feat(batch_inputs)
        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(batch_data_samples,
                                                         results_list)
        return batch_data_samples

    def _forward(self,
                 batch_inputs: Tensor,
                 batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        x, _ = self.extract_feat(batch_inputs)
        return self.bbox_head.forward(x)

    def extract_feat(self, batch_inputs: Tensor) -> Tuple[Tensor]:
        out, feats = self.iim(batch_inputs)
        out = self.backbone(out)
        if self.with_neck:
            out = self.neck(out)
        return out, feats


@MODELS.register_module()
class YOLA(YOLABaseDetector):
    r"""YOLA detector wrapper for MMDetection."""

    def __init__(self,
                 backbone: ConfigType,
                 neck: ConfigType,
                 bbox_head: ConfigType,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 init_cfg: OptMultiConfig = None,
                 loss_consistency: ConfigType = dict(
                     type='SmoothL1Loss', loss_weight=1.0, reduction='sum'),
                 kernel_nums: int = 8,
                 kernel_size: int = 3,
                 gtheta: Tuple[float, float] = (0.6, 0.8)) -> None:
        super().__init__(
            backbone=backbone,
            neck=neck,
            bbox_head=bbox_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            init_cfg=init_cfg,
            loss_consistency=loss_consistency,
            kernel_nums=kernel_nums,
            kernel_size=kernel_size,
            gtheta=gtheta)
