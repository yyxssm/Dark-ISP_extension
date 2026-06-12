# Copyright (c) OpenMMLab. All rights reserved.
from typing import List, Tuple, Union
import torch
from torch import Tensor
#from torch.nn.functional import interpolate
import torch.nn.functional as F
from mmdet.registry import MODELS
from mmdet.structures import OptSampleList, SampleList
from mmdet.utils import ConfigType, OptConfigType, OptMultiConfig
from mmdet.models.backbones.LED_Adapter.utils import normlize
from .base import BaseDetector
import torchvision
import os

def check(save_path, bacth_inputs):
    for i in range(bacth_inputs.shape[0]):
        img = bacth_inputs[i,:,:,:].unsqueeze(0)
        print(img.shape)
        torchvision.utils.save_image(img, os.path.join(save_path, str(i) + '.png'))

@MODELS.register_module()
class SingleStageDetector(BaseDetector):
    """Base class for single-stage detectors.

    Single-stage detectors directly and densely predict bounding boxes on the
    output features of the backbone+neck.
    """

    def __init__(self,
                 backbone: ConfigType,
                 neck: OptConfigType = None,
                 bbox_head: OptConfigType = None,
                 train_cfg: OptConfigType = None,
                 test_cfg: OptConfigType = None,
                 data_preprocessor: OptConfigType = None,
                 raw_input_normalize: bool = False,
                 raw_input_mul_ratio: bool = True,
                 init_cfg: OptMultiConfig = None) -> None:
        super().__init__(
            data_preprocessor=data_preprocessor, init_cfg=init_cfg)
        self.raw_input_normalize = raw_input_normalize
        self.raw_input_mul_ratio = raw_input_mul_ratio
        self.backbone = MODELS.build(backbone)
        if neck is not None:
            self.neck = MODELS.build(neck)
        bbox_head.update(train_cfg=train_cfg)
        bbox_head.update(test_cfg=test_cfg)
        self.bbox_head = MODELS.build(bbox_head)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg

    def _load_from_state_dict(self, state_dict: dict, prefix: str,
                              local_metadata: dict, strict: bool,
                              missing_keys: Union[List[str], str],
                              unexpected_keys: Union[List[str], str],
                              error_msgs: Union[List[str], str]) -> None:
        """Exchange bbox_head key to rpn_head key when loading two-stage
        weights into single-stage model."""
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

    def _stack_metainfo_tensor(self, batch_data_samples: SampleList,
                               key: str, device: torch.device,
                               dtype: torch.dtype) -> Tensor:
        values = []
        for data_sample in batch_data_samples:
            if key not in data_sample.metainfo:
                raise KeyError(
                    f'raw_input_normalize=True requires `{key}` in '
                    'data sample metainfo.')
            value = data_sample.metainfo[key]
            if not isinstance(value, torch.Tensor):
                value = torch.as_tensor(value)
            values.append(value.to(device=device, dtype=dtype))
        return torch.stack(values)

    def _normalize_raw_inputs(self, batch_inputs: Tensor,
                              batch_data_samples: OptSampleList) -> Tensor:
        if not self.raw_input_normalize:
            return batch_inputs
        if batch_data_samples is None:
            raise ValueError(
                'raw_input_normalize=True requires batch_data_samples.')

        device = batch_inputs.device
        dtype = batch_inputs.dtype
        b, _, _, _ = batch_inputs.shape
        white_level = self._stack_metainfo_tensor(
            batch_data_samples, 'white_level', device, dtype)
        black_level = self._stack_metainfo_tensor(
            batch_data_samples, 'black_level', device, dtype)

        batch_inputs = normlize(batch_inputs, white_level, black_level)
        if self.raw_input_mul_ratio:
            ratio = self._stack_metainfo_tensor(
                batch_data_samples, 'ratio', device, dtype).view(b, 1, 1, 1)
            batch_inputs = batch_inputs * ratio
        return batch_inputs

    def loss(self, batch_inputs: Tensor,
             batch_data_samples: SampleList,
             cur_epoch=None,
             gts: Tensor = None) -> Union[dict, list]:
        """Calculate losses from a batch of inputs and data samples.

        Args:
            batch_inputs (Tensor): Input images of shape (N, C, H, W).
                These should usually be mean centered and std scaled.
            batch_data_samples (list[:obj:`DetDataSample`]): The batch
                data samples. It usually includes information such
                as `gt_instance` or `gt_panoptic_seg` or `gt_sem_seg`.

        Returns:
            dict: A dictionary of loss components.
        """
        batch_inputs = self._normalize_raw_inputs(
            batch_inputs, batch_data_samples)
        x = self.extract_feat(batch_inputs)
        #x, x_show = self.extract_feat(batch_inputs)
        losses = self.bbox_head.loss(x, batch_data_samples)
        return losses

    def predict(self,
                batch_inputs: Tensor,
                batch_data_samples: SampleList,
                rescale: bool = True,
                cur_epoch: int = None) -> SampleList:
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

        batch_inputs = self._normalize_raw_inputs(
            batch_inputs, batch_data_samples)
        x = self.extract_feat(batch_inputs, batch_data_samples)
    
        results_list = self.bbox_head.predict(
            x, batch_data_samples, rescale=rescale)
        batch_data_samples = self.add_pred_to_datasample(
            batch_data_samples, results_list)
        return batch_data_samples

    def _forward(
            self,
            batch_inputs: Tensor,
            batch_data_samples: OptSampleList = None) -> Tuple[List[Tensor]]:
        """Network forward process. Usually includes backbone, neck and head
        forward without any post-processing.

         Args:
            batch_inputs (Tensor): Inputs with shape (N, C, H, W).
            batch_data_samples (list[:obj:`DetDataSample`]): Each item contains
                the meta information of each image and corresponding
                annotations.

        Returns:
            tuple[list]: A tuple of features from ``bbox_head`` forward.
        """
        #x, x_show = self.extract_feat(batch_inputs)

        batch_inputs = self._normalize_raw_inputs(
            batch_inputs, batch_data_samples)
        x = self.extract_feat(batch_inputs)
        results = self.bbox_head.forward(x)
        return results

    def extract_feat(self, batch_inputs: Tensor, batch_data_samples=None) -> Tuple[Tensor]:
        """Extract features.

        Args:
            batch_inputs (Tensor): Image tensor with shape (N, C, H ,W).

        Returns:
            tuple[Tensor]: Multi-level features that may have
            different resolutions.
        """
        #print(batch_inputs.shape)
        #save_path = r'/home/mil/cui/mmdetection/SHOW/normal/'
        #check(save_path,  batch_inputs)
        x = self.backbone(batch_inputs, batch_data_samples)
        #x_show = self.backbone.pre_encoder(batch_inputs)
        #print(x_show.shape)
        if self.with_neck:
            x = self.neck(x)
        return x
        #return x, x_show
