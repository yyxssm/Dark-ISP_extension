# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
import re
import warnings
from typing import Optional, Sequence

import mmcv
import mmengine.fileio as fileio
import numpy as np
import torch
from collections import OrderedDict
from mmengine.dist import all_gather_object, get_rank, is_distributed
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.utils import mkdir_or_exist

from mmseg.registry import HOOKS
from mmseg.structures import SegDataSample
from mmseg.visualization import SegLocalVisualizer


def _get_output_filename(img_path: str, default_ext: str = '.png') -> str:
    """Generate an image filename for visualization output."""
    basename = osp.basename(img_path)
    valid_exts = ('.png', '.jpg', '.jpeg', '.bmp', '.tif', '.tiff')
    if basename.lower().endswith('.npz'):
        return osp.splitext(basename)[0] + default_ext
    if not basename.lower().endswith(valid_exts):
        return basename + default_ext
    return basename


def _safe_filename(name):
    return re.sub(r'[^0-9A-Za-z_.-]+', '_', str(name)).strip('_') or 'dataset'


def _extract_img_id(data_sample):
    img_id = getattr(data_sample, 'img_id', None)
    if img_id is None and hasattr(data_sample, 'metainfo'):
        img_id = data_sample.metainfo.get('img_id', None)
    if img_id is None:
        img_path = getattr(data_sample, 'img_path', None)
        if img_path is None and hasattr(data_sample, 'metainfo'):
            img_path = data_sample.metainfo.get('img_path', None)
        if img_path is not None:
            img_id = osp.splitext(osp.basename(img_path))[0]
    return '' if img_id is None else str(img_id)


def _get_dataset_name(dataset):
    while hasattr(dataset, 'dataset'):
        dataset = dataset.dataset
    if hasattr(dataset, 'datasets') and len(dataset.datasets) == 1:
        dataset = dataset.datasets[0]

    metainfo = getattr(dataset, 'metainfo', None)
    if isinstance(metainfo, dict):
        for key in ('dataset_type', 'dataset_name', 'name'):
            if metainfo.get(key):
                return _safe_filename(metainfo[key])
    return _safe_filename(dataset.__class__.__name__)


def _get_num_classes(runner, data_sample):
    dataset_meta = getattr(runner.test_dataloader.dataset, 'metainfo', {})
    classes = dataset_meta.get('classes', None) if isinstance(
        dataset_meta, dict) else None
    if classes is not None:
        return len(classes)
    max_label = 0
    for field in ('gt_sem_seg', 'pred_sem_seg'):
        if hasattr(data_sample, field):
            seg = getattr(data_sample, field).data
            if seg.numel() > 0:
                max_label = max(max_label, int(seg.max().item()))
    return max_label + 1


def calculate_seg_sample_miou(data_sample,
                              num_classes: int,
                              ignore_index: int = 255):
    if not hasattr(data_sample, 'gt_sem_seg') or not hasattr(
            data_sample, 'pred_sem_seg'):
        return None

    gt = data_sample.gt_sem_seg.data.squeeze().detach().cpu().long()
    pred = data_sample.pred_sem_seg.data.squeeze().detach().cpu().long()
    if gt.shape != pred.shape:
        return None

    valid = gt != ignore_index
    if valid.sum() == 0:
        return None

    ious = []
    for class_id in range(num_classes):
        pred_i = (pred == class_id) & valid
        gt_i = (gt == class_id) & valid
        union = pred_i | gt_i
        if union.any():
            inter = pred_i & gt_i
            ious.append(inter.sum().float() / union.sum().float())
    if not ious:
        return None
    return float(torch.stack(ious).mean().item())


def _to_uint8_rgb(img: np.ndarray) -> np.ndarray:
    """Convert HWC/CHW image arrays into uint8 RGB images."""
    img = np.asarray(img)
    if img.ndim == 2:
        img = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3:
        if img.shape[0] in (1, 3, 4) and img.shape[-1] not in (1, 3, 4):
            img = np.transpose(img, (1, 2, 0))
        if img.shape[-1] == 1:
            img = np.repeat(img, 3, axis=-1)
        elif img.shape[-1] == 4:
            img = np.stack(
                [img[..., 0], (img[..., 1] + img[..., 3]) / 2, img[..., 2]],
                axis=-1)

    img = img.astype(np.float32)
    if img.size > 0 and img.max() <= 1.0:
        img = img * 255.0
    return np.clip(img[..., :3], 0, 255).astype(np.uint8)


def _load_npz_as_rgb(img_path: str) -> np.ndarray:
    """Load RAW npz data as an RGB image for visualization."""
    meta = np.load(img_path, allow_pickle=True)
    try:
        img = meta['im'].copy().astype(np.float32)
        if img.ndim == 3 and img.shape[0] == 4 and img.shape[-1] != 4:
            img = np.transpose(img, (1, 2, 0))

        if img.ndim == 3 and img.shape[-1] == 4 and \
                all(key in meta for key in ('black_level', 'white_level',
                                            'wb')):
            black_level = meta['black_level'].flatten().astype(np.float32)
            white_level = meta['white_level'].flatten().astype(np.float32)
            wb = meta['wb'].flatten().astype(np.float32)
            for i in range(4):
                denom = max(float(white_level[i] - black_level[i]), 1e-6)
                img[..., i] = (img[..., i] - black_level[i]) / denom
                img[..., i] *= wb[i]
            img = np.clip(img, 0, 1)
            img = np.stack(
                [img[..., 0], (img[..., 1] + img[..., 3]) / 2, img[..., 2]],
                axis=-1)
            img = np.power(np.clip(img * 50, 0, 1), 1 / 2.2)
        return _to_uint8_rgb(img)
    finally:
        meta.close()


@HOOKS.register_module()
class SegVisualizationHook(Hook):
    """Segmentation Visualization Hook. Used to visualize validation and
    testing process prediction results.

    In the testing phase:

    1. If ``show`` is True, it means that only the prediction results are
        visualized without storing data, so ``vis_backends`` needs to
        be excluded.
    2. If ``test_out_dir`` is specified, the prediction results will be saved
        to ``test_out_dir`` and vis backends will be skipped.

    Args:
        draw (bool): whether to draw prediction results. If it is False,
            it means that no drawing will be done. Defaults to False.
        interval (int): The interval of visualization. Defaults to 50.
        show (bool): Whether to display the drawn image. Default to False.
        wait_time (float): The interval of show (s). Defaults to 0.
        test_out_dir (str, optional): Directory where painted images will be
            saved in testing process.
        backend_args (dict, Optional): Arguments to instantiate a file backend.
            See https://mmengine.readthedocs.io/en/latest/api/fileio.htm
            for details. Defaults to None.
            Notes: mmcv>=2.0.0rc4, mmengine>=0.2.0 required.
        single_image_source (str, optional): Save one image from
            ``data_sample.metainfo`` instead of the default segmentation
            visualization, e.g. ``enhanced_img_metric_size``.
        single_image_bbox_type (str, optional): Segmentation overlay mode for
            ``single_image_source``. Use ``none`` for a pure image, or
            ``pred``/``gt`` for overlays. Defaults to ``pred``.
    """

    def __init__(self,
                 draw: bool = False,
                 interval: int = 50,
                 show: bool = False,
                 wait_time: float = 0.,
                 test_out_dir: Optional[str] = None,
                 backend_args: Optional[dict] = None,
                 save_only_matched: bool = False,
                 match_miou_thr: float = 0.75,
                 ignore_index: int = 255,
                 single_image_source: Optional[str] = None,
                 single_image_bbox_type: Optional[str] = 'pred'):
        self._visualizer: SegLocalVisualizer = \
            SegLocalVisualizer.get_current_instance()
        self.interval = interval
        self.show = show
        self.test_out_dir = test_out_dir
        self._test_out_dir_resolved = False
        self._test_index = 0
        self._matched_img_ids = []
        self.save_only_matched = save_only_matched
        self.match_miou_thr = match_miou_thr
        self.ignore_index = ignore_index
        self.single_image_source = single_image_source
        self.single_image_bbox_type = single_image_bbox_type
        if self.show or self.test_out_dir:
            # No need to think about vis backends.
            self._visualizer._vis_backends = {}
            if self.show:
                warnings.warn('The show is True, it means that only '
                              'the prediction results are visualized '
                              'without storing data, so vis_backends '
                              'needs to be excluded.')
            if self.test_out_dir:
                warnings.warn('The test_out_dir is not None, it means '
                              'the prediction results will be saved '
                              'without storing data in vis_backends.')

        self.wait_time = wait_time
        self.backend_args = backend_args.copy() if backend_args else None
        self.draw = draw
        if not self.draw:
            warnings.warn('The draw is False, it means that the '
                          'hook for visualization will not take '
                          'effect. The results will NOT be '
                          'visualized or stored.')

    def _load_default_image(self, data_sample: SegDataSample) -> np.ndarray:
        img_path = data_sample.img_path
        img = data_sample.metainfo.get('enhanced_img', None)
        if img is not None:
            return _to_uint8_rgb(img)
        if img_path.endswith('.npz'):
            return _load_npz_as_rgb(img_path)
        img_bytes = fileio.get(img_path, backend_args=self.backend_args)
        return mmcv.imfrombytes(img_bytes, channel_order='rgb')

    def _load_image_by_source(self,
                              source_type: Optional[str],
                              data_sample: SegDataSample):
        """Load an image array from data-sample metainfo by source name."""
        if source_type is None:
            return None

        metainfo = data_sample.metainfo
        img = metainfo.get(source_type, None)
        if img is not None:
            return img

        fallback_keys = {
            'enhanced_img_metric_size': ('enhanced_img',),
            'linear_enhanced_img_metric_size': ('linear_enhanced_img',
                                                'enhanced_img'),
            'linear_local_ccm_img_metric_size': (
                'linear_local_ccm_img', 'linear_enhanced_img_metric_size',
                'linear_enhanced_img', 'enhanced_img'),
        }
        for key in fallback_keys.get(source_type, ()):
            img = metainfo.get(key, None)
            if img is not None:
                return img
        return None

    def _get_single_image_overlay(self, img: np.ndarray,
                                  data_sample: SegDataSample,
                                  seg_type: str) -> np.ndarray:
        classes = self._visualizer.dataset_meta.get('classes', None)
        palette = self._visualizer.dataset_meta.get('palette', None)
        if seg_type == 'gt' and 'gt_sem_seg' in data_sample:
            return self._visualizer._draw_sem_seg(
                img, data_sample.gt_sem_seg, classes, palette)
        if seg_type == 'pred' and 'pred_sem_seg' in data_sample:
            return self._visualizer._draw_sem_seg(
                img, data_sample.pred_sem_seg, classes, palette)
        return img.copy()

    def _create_single_image_visualization(
            self, data_sample: SegDataSample) -> Optional[np.ndarray]:
        """Create one image from ``single_image_source`` without panels."""
        img = self._load_image_by_source(self.single_image_source, data_sample)
        if img is None:
            return None

        img = _to_uint8_rgb(img)
        seg_type = self.single_image_bbox_type
        if isinstance(seg_type, str):
            seg_type = seg_type.lower()

        if seg_type in (None, '', 'none', 'false', 'no'):
            return img
        if seg_type not in ('gt', 'pred'):
            raise ValueError(
                'single_image_bbox_type for segmentation must be one of '
                f"'none', 'gt', or 'pred', but got "
                f'{self.single_image_bbox_type!r}.')
        return self._get_single_image_overlay(img, data_sample, seg_type)

    def _show_or_save_single_image(self, name: str, img: np.ndarray,
                                   out_file: Optional[str],
                                   step: int) -> None:
        if self.show:
            self._visualizer.show(
                img, win_name=name, wait_time=self.wait_time)
        if out_file is not None:
            mmcv.imwrite(mmcv.rgb2bgr(img), out_file)
        elif not self.show:
            self._visualizer.add_image(name, img, step)

    def before_test(self, runner: Runner) -> None:
        self._matched_img_ids = []

    def _get_matched_id_output_dir(self, runner: Runner):
        if self.test_out_dir is not None and self._test_out_dir_resolved:
            return self.test_out_dir
        return osp.join(runner.work_dir, runner.timestamp)

    def after_test_epoch(self,
                         runner: Runner,
                         metrics: Optional[dict] = None) -> None:
        if not self.save_only_matched:
            return

        matched_ids = self._matched_img_ids
        if is_distributed():
            gathered_ids = all_gather_object(matched_ids)
            matched_ids = [
                img_id for rank_ids in gathered_ids for img_id in rank_ids
            ]

        if get_rank() != 0:
            return

        unique_ids = list(OrderedDict((img_id, None) for img_id in matched_ids))
        out_dir = self._get_matched_id_output_dir(runner)
        mkdir_or_exist(out_dir)
        dataset_name = _get_dataset_name(runner.test_dataloader.dataset)
        out_file = osp.join(out_dir, f'{dataset_name}_matched_ids.txt')
        with open(out_file, 'w', encoding='utf-8') as f:
            for img_id in unique_ids:
                f.write(f'{img_id}\n')
        runner.logger.info(
            f'Saved {len(unique_ids)} matched image ids to {out_file}')

    def _after_iter(self,
                    runner: Runner,
                    batch_idx: int,
                    data_batch: dict,
                    outputs: Sequence[SegDataSample],
                    mode: str = 'val') -> None:
        """Run after every ``self.interval`` validation iterations.

        Args:
            runner (:obj:`Runner`): The runner of the validation process.
            batch_idx (int): The index of the current batch in the val loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`SegDataSample`]): Outputs from model.
            mode (str): mode (str): Current mode of runner. Defaults to 'val'.
        """
        if self.draw is False or mode == 'train':
            return

        if mode == 'test' and self.test_out_dir is not None \
                and not self._test_out_dir_resolved:
            self.test_out_dir = osp.join(runner.work_dir, runner.timestamp,
                                         self.test_out_dir)
            mkdir_or_exist(self.test_out_dir)
            self._test_out_dir_resolved = True

        should_visualize = self.every_n_inner_iters(batch_idx, self.interval)
        if mode == 'test' and self.save_only_matched:
            should_visualize = True

        if should_visualize:
            for output in outputs:
                self._test_index += 1
                if mode == 'test' and self.save_only_matched:
                    ignore_index = getattr(
                        runner.test_dataloader.dataset, 'ignore_index',
                        self.ignore_index)
                    miou = calculate_seg_sample_miou(
                        output,
                        num_classes=_get_num_classes(runner, output),
                        ignore_index=ignore_index)
                    if miou is None or miou < self.match_miou_thr:
                        continue
                    self._matched_img_ids.append(_extract_img_id(output))

                img_path = output.img_path
                window_name = f'{mode}_{osp.basename(img_path)}'
                out_file = None
                if mode == 'test' and self.test_out_dir is not None:
                    out_file = osp.join(self.test_out_dir,
                                        _get_output_filename(img_path))

                if self.single_image_source is not None:
                    single_img = self._create_single_image_visualization(
                        output)
                    if single_img is not None:
                        self._show_or_save_single_image(
                            window_name, single_img, out_file,
                            self._test_index
                            if mode == 'test' else runner.iter)
                        continue
                    if not getattr(self, '_missing_single_image_source_warned',
                                   False):
                        warnings.warn(
                            '没有增强图片: could not find single_image_source '
                            f'{self.single_image_source!r} in data sample '
                            'metainfo. This sample will be skipped instead '
                            'of saving a fake enhanced image.')
                        self._missing_single_image_source_warned = True
                    continue

                img = self._load_default_image(output)
                self._visualizer.add_datasample(
                    window_name,
                    img,
                    data_sample=output,
                    show=self.show,
                    wait_time=self.wait_time,
                    out_file=out_file,
                    step=self._test_index if mode == 'test' else runner.iter)
