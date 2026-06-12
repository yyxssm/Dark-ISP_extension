# Copyright (c) OpenMMLab. All rights reserved.
import inspect
from typing import List

import torch
from mmengine.model import BaseTTAModel
from mmengine.structures import PixelData

from mmseg.registry import MODELS
from mmseg.utils import SampleList


@MODELS.register_module()
class SegTTAModel(BaseTTAModel):

    def _module_test_step_kwargs(self, cur_epoch=None, cur_iter=None):
        """Forward loop metadata only when the wrapped model supports it."""
        try:
            params = inspect.signature(self.module.test_step).parameters
        except (TypeError, ValueError):
            return {}

        has_kwargs = any(param.kind == param.VAR_KEYWORD
                         for param in params.values())
        kwargs = {}
        if cur_epoch is not None and (has_kwargs or 'cur_epoch' in params):
            kwargs['cur_epoch'] = cur_epoch
        if cur_iter is not None and (has_kwargs or 'cur_iter' in params):
            kwargs['cur_iter'] = cur_iter
        return kwargs

    def test_step(self, data, cur_epoch=None, cur_iter=None):
        """Get and merge predictions from each test-time augmentation.

        The local mmengine TestLoop passes loop metadata such as ``cur_epoch``.
        Upstream BaseTTAModel does not accept those keyword arguments, so the
        segmentation TTA wrapper handles them here and forwards them only when
        the wrapped segmentor can consume them.
        """
        if isinstance(data, dict):
            num_augs = len(data[next(iter(data))])
            data_list = [{key: value[idx]
                          for key, value in data.items()}
                         for idx in range(num_augs)]
        elif isinstance(data, (tuple, list)):
            num_augs = len(data[0])
            data_list = [[_data[idx] for _data in data]
                         for idx in range(num_augs)]
        else:
            raise TypeError('data given by dataLoader should be a dict, '
                            f'tuple or a list, but got {type(data)}')

        kwargs = self._module_test_step_kwargs(
            cur_epoch=cur_epoch, cur_iter=cur_iter)
        predictions = []
        for aug_data in data_list:
            predictions.append(self.module.test_step(aug_data, **kwargs))
        return self.merge_preds(list(zip(*predictions)))

    def merge_preds(self, data_samples_list: List[SampleList]) -> SampleList:
        """Merge predictions of enhanced data to one prediction.

        Args:
            data_samples_list (List[SampleList]): List of predictions
                of all enhanced data.

        Returns:
            SampleList: Merged prediction.
        """
        predictions = []
        for data_samples in data_samples_list:
            seg_logits = data_samples[0].seg_logits.data
            logits = torch.zeros(seg_logits.shape).to(seg_logits)
            for data_sample in data_samples:
                seg_logit = data_sample.seg_logits.data
                if self.module.out_channels > 1:
                    logits += seg_logit.softmax(dim=0)
                else:
                    logits += seg_logit.sigmoid()
            logits /= len(data_samples)
            if self.module.out_channels == 1:
                seg_pred = (logits > self.module.decode_head.threshold
                            ).to(logits).squeeze(1)
            else:
                seg_pred = logits.argmax(dim=0)
            data_sample.set_data({'pred_sem_seg': PixelData(data=seg_pred)})
            if hasattr(data_samples[0], 'gt_sem_seg'):
                data_sample.set_data(
                    {'gt_sem_seg': data_samples[0].gt_sem_seg})
            data_sample.set_metainfo({'img_path': data_samples[0].img_path})
            predictions.append(data_sample)
        return predictions
