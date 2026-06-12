import os
import sys
from pathlib import Path

import numpy as np
from mmcv.transforms import to_tensor
from mmcv.transforms.base import BaseTransform

from mmseg.registry import TRANSFORMS
from mmseg.structures import SegDataSample
from mmengine.structures import PixelData
from .lis_noise_model import LISAddNoisyImg


_REPO_ROOT = Path(__file__).resolve().parents[4]


@TRANSFORMS.register_module()
class AddLISNoisyImg(BaseTransform):
    """Wrap LIS noisy-pair synthesis for mmseg RGB pipelines."""

    def __init__(self,
                 param_dir=None,
                 model='PGRU',
                 camera='CanonEOS5D4',
                 cfa='bayer',
                 use_255=True,
                 pre_adjust_brightness=False,
                 mode='unprocess_addnoise',
                 fix_noise=False,
                 dark_ratio=(1.0, 1.0),
                 noise_ratio=(10, 100)):
        if param_dir is None:
            param_dir = os.path.join(
                _REPO_ROOT, 'mmdetection_github', 'mmdet', 'datasets',
                'transforms', 'noisemodel', 'camera_params')
        self.noise_model = LISAddNoisyImg(
            param_dir=param_dir,
            model=model,
            camera=camera,
            use_255=use_255,
            pre_adjust_brightness=pre_adjust_brightness,
            mode=mode,
            fix_noise=fix_noise,
            dark_ratio=dark_ratio,
            noise_ratio=noise_ratio,
            only_noise=False)

    def transform(self, results: dict) -> dict:
        return self.noise_model(results)


@TRANSFORMS.register_module()
class PackLISSegInputs(BaseTransform):
    """Pack clean/noisy RGB image pair and seg annotations for LIS DSL."""

    def __init__(self,
                 meta_keys=('img_path', 'seg_map_path', 'ori_shape',
                            'img_shape', 'pad_shape', 'scale_factor', 'flip',
                            'flip_direction', 'reduce_zero_label')):
        self.meta_keys = meta_keys

    @staticmethod
    def _pack_image(image: np.ndarray):
        if len(image.shape) < 3:
            image = np.expand_dims(image, -1)
        if not image.flags.c_contiguous:
            return to_tensor(np.ascontiguousarray(image.transpose(2, 0, 1)))
        image = image.transpose(2, 0, 1)
        return to_tensor(image).contiguous()

    def transform(self, results: dict) -> dict:
        packed_results = dict()
        if 'img' in results:
            packed_results['inputs'] = self._pack_image(results['img'])
        if 'noisy_img' in results:
            packed_results['noisy_inputs'] = self._pack_image(
                results['noisy_img'])

        data_sample = SegDataSample()
        if 'gt_seg_map' in results:
            data = to_tensor(results['gt_seg_map'][None, ...].astype(np.int64))
            data_sample.gt_sem_seg = PixelData(data=data)

        img_meta = {}
        for key in self.meta_keys:
            if key in results:
                img_meta[key] = results[key]
        data_sample.set_metainfo(img_meta)
        packed_results['data_samples'] = data_sample
        return packed_results
