# Copyright (c) OpenMMLab. All rights reserved.
import os
import os.path as osp
import re
import warnings
from typing import Optional, Sequence

import cv2
import mmcv
import numpy as np
import torch
from copy import deepcopy
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import TwoSlopeNorm
from collections import OrderedDict
import io

from mmengine.fileio import get
from mmengine.dist import all_gather_object, get_rank, is_distributed
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.utils import mkdir_or_exist
from mmengine.visualization import Visualizer

from mmdet.datasets.samplers import TrackImgSampler
from mmdet.registry import HOOKS
from mmdet.structures import DetDataSample, TrackDataSample
from mmdet.structures.bbox import BaseBoxes, bbox_overlaps
from mmdet.visualization.palette import _get_adaptive_scales


def get_output_filename(img_path, default_ext='.png'):
    """Generate output filename with proper image extension"""
    basename = osp.basename(img_path)
    if basename.endswith('.npz'):
        # Replace .npz with image extension
        basename = basename.replace('.npz', default_ext)
    elif not any(basename.endswith(ext) for ext in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff']):
        # Add extension if no valid image extension exists
        basename = basename + default_ext
    return basename


def _safe_filename(name):
    return re.sub(r'[^0-9A-Za-z_.-]+', '_', str(name)).strip('_') or 'dataset'


def _extract_img_id(data_sample):
    img_id = None
    if hasattr(data_sample, 'metainfo'):
        img_id = data_sample.metainfo.get('quality_img_id', None)
    if img_id is None:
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

def process_raw_image_for_visualization(img_path):
    """Process RAW NPZ file for visualization"""
    meta = np.load(img_path, allow_pickle=True)
    img = meta['im'].copy().astype('float32')
    
    # Get metadata for proper RAW processing
    black_level = meta['black_level'].flatten()
    white_level = meta['white_level'].flatten()
    wb = meta['wb'].flatten()
    
    # Convert from (H, W, C) to RGB format if needed
    if img.shape[-1] == 4:  # RGGB format
        # Apply black level subtraction and normalization
        for i in range(4):
            img[:, :, i] = (img[:, :, i] - black_level[i]) / (white_level[i] - black_level[i])
        
        # Clip to valid range
        img = np.clip(img, 0, 1)
        
        # Apply white balance
        for i in range(4):
            img[:, :, i] *= wb[i]
        
        # Convert from RGGB to RGB for visualization
        img_rgb = np.zeros((img.shape[0], img.shape[1], 3), dtype=img.dtype)
        img_rgb[:, :, 0] = img[:, :, 0]  # R
        img_rgb[:, :, 1] = (img[:, :, 1] + img[:, :, 3]) / 2  # G (average of G1 and G2)
        img_rgb[:, :, 2] = img[:, :, 2]  # B
        img = img_rgb
        
        # 调整图片亮度
        brightness = 10
        img = np.clip(img * brightness, 0, 1)
        
        # Apply gamma correction for better visualization
        img = np.power(np.clip(img, 0, 1), 1/2.2)
    
    # Normalize to 0-255 range for visualization
    img = np.clip(img * 255, 0, 255).astype(np.uint8)
    meta.close()
    return img


def _safe_spatial_crop(array):
    """Crop the last row for 2D+ arrays, or return None when data is absent."""
    if array is None:
        return None
    return array[:-1, ...]


def _load_image_from_path(img_path, backend_args=None):
    """Load an RGB image from a regular image path or RAW npz file."""
    if img_path.endswith('.npz'):
        return process_raw_image_for_visualization(img_path)

    img_bytes = get(img_path, backend_args=backend_args)
    return mmcv.imfrombytes(img_bytes, channel_order='rgb')


def _image_id_from_sample(data_sample):
    img_id = data_sample.metainfo.get('quality_img_id', None)
    if img_id is None:
        img_id = data_sample.metainfo.get('img_id', None)
    if img_id is None:
        img_id = osp.splitext(osp.basename(data_sample.img_path))[0]
    return str(img_id)


def _find_image_by_id(root, img_id):
    if root is None:
        return None
    for ext in ('.png', '.jpg', '.jpeg', '.JPG', '.JPEG', '.bmp'):
        path = osp.join(root, f'{img_id}{ext}')
        if osp.exists(path):
            return path
    return None


def _auto_enhanced_path(img_path, img_id):
    candidates = []
    replacements = (
        ('RGB_dark', 'DefaultISP_RGB_600x400'),
        ('Dark_noise_RGB_1200x800', 'DefaultISP_RGB_600x400'),
        ('RAW_dark_npz', 'DefaultISP_RGB_600x400'),
        ('RAW_dark', 'DefaultISP_RGB_600x400'),
    )
    for old, new in replacements:
        if old in img_path:
            root = osp.dirname(img_path.replace(old, new))
            candidates.append(_find_image_by_id(root, img_id))

    if 'LOD' in img_path:
        candidates.append(_find_image_by_id('data/LOD/DefaultISP_RGB_600x400',
                                            img_id))

    for candidate in candidates:
        if candidate is not None and osp.exists(candidate):
            return candidate
    return None


def _to_cpu_tensor(value, dtype=None):
    """Convert BaseBoxes / Tensor / ndarray-like values to a CPU tensor."""
    if isinstance(value, BaseBoxes):
        value = value.tensor
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu()
    else:
        tensor = torch.as_tensor(value)
    if dtype is not None:
        tensor = tensor.to(dtype=dtype)
    return tensor


def _shape_hw(shape):
    if shape is None or len(shape) < 2:
        return None
    return int(shape[0]), int(shape[1])


def _rescale_bbox_tensor(bboxes, from_shape, to_shape):
    """Rescale xyxy boxes from one image shape to another."""
    from_hw = _shape_hw(from_shape)
    to_hw = _shape_hw(to_shape)
    if from_hw is None or to_hw is None:
        return bboxes
    from_h, from_w = from_hw
    to_h, to_w = to_hw
    if from_h <= 0 or from_w <= 0 or (from_h, from_w) == (to_h, to_w):
        return bboxes

    scale = bboxes.new_tensor(
        [to_w / from_w, to_h / from_h, to_w / from_w, to_h / from_h])
    return bboxes * scale


def _rescale_instances_bboxes_(instances, from_shape, to_shape):
    """In-place bbox rescale for visualization-only data sample copies."""
    if instances is None or 'bboxes' not in instances:
        return
    from_hw = _shape_hw(from_shape)
    to_hw = _shape_hw(to_shape)
    if from_hw is None or to_hw is None or from_hw == to_hw:
        return
    from_h, from_w = from_hw
    to_h, to_w = to_hw
    if from_h <= 0 or from_w <= 0:
        return

    bboxes = instances.bboxes
    x_scale = to_w / from_w
    y_scale = to_h / from_h
    if isinstance(bboxes, BaseBoxes):
        bboxes.rescale_((x_scale, y_scale))
    elif isinstance(bboxes, torch.Tensor):
        scale = bboxes.new_tensor([x_scale, y_scale, x_scale, y_scale])
        instances.bboxes = bboxes * scale
    else:
        scale = np.array([x_scale, y_scale, x_scale, y_scale],
                         dtype=np.float32)
        instances.bboxes = np.asarray(bboxes) * scale


def _choose_bbox_source_shape(bboxes, metainfo, default_shape,
                              bbox_source='auto'):
    """Infer whether boxes are in img_shape or ori_shape coordinates."""
    img_shape = _shape_hw(metainfo.get('img_shape', None))
    ori_shape = _shape_hw(metainfo.get('ori_shape', None))
    if bbox_source == 'img_shape':
        return img_shape or default_shape
    if bbox_source == 'ori_shape':
        return ori_shape or default_shape
    if img_shape is None or ori_shape is None or img_shape == ori_shape:
        return default_shape

    bboxes = _to_cpu_tensor(bboxes, dtype=torch.float32)
    if bboxes.numel() == 0:
        return default_shape
    bboxes = bboxes.reshape(-1, 4)
    max_x = float(bboxes[:, 0::2].max())
    max_y = float(bboxes[:, 1::2].max())
    img_h, img_w = img_shape

    # In configs where Resize runs before LoadAnnotations, GT boxes are loaded
    # from XML after resizing and remain in the original image coordinate
    # system. If they exceed img_shape, do not scale them up again.
    if max_x > img_w + 1 or max_y > img_h + 1:
        return ori_shape
    return default_shape


def _align_bboxes_for_visualization(data_sample,
                                    image_shape,
                                    bbox_type,
                                    gt_bbox_source='auto'):
    """Match data-sample bbox coordinates to the image being visualized."""
    metainfo = data_sample.metainfo
    if bbox_type == 'gt' and 'gt_instances' in data_sample:
        gt_source_shape = _choose_bbox_source_shape(
            data_sample.gt_instances.bboxes, metainfo,
            metainfo.get('img_shape', None), gt_bbox_source)
        _rescale_instances_bboxes_(data_sample.gt_instances,
                                   gt_source_shape, image_shape)
    elif bbox_type == 'pred' and 'pred_instances' in data_sample:
        # Detector predict() returns rescaled boxes in ori_shape coordinates.
        _rescale_instances_bboxes_(data_sample.pred_instances,
                                   metainfo.get('ori_shape', None),
                                   image_shape)


def _target_visual_shape(data_sample):
    """Use the detection/original image size as the shared panel size."""
    metainfo = data_sample.metainfo
    return (_shape_hw(metainfo.get('ori_shape', None))
            or _shape_hw(metainfo.get('img_shape', None)))


def _resize_image_to_shape(img, target_shape):
    if target_shape is None:
        return img
    target_h, target_w = target_shape
    if img.shape[:2] == (target_h, target_w):
        return img
    return cv2.resize(img, (target_w, target_h),
                      interpolation=cv2.INTER_CUBIC)


def is_detection_sample_matched(data_sample: DetDataSample,
                                iou_thr: float = 0.75,
                                score_thr: Optional[float] = 0.3,
                                class_aware: bool = True,
                                one_to_one: bool = True,
                                allow_empty_gt: bool = False,
                                allow_extra_preds: bool = True,
                                gt_bbox_source: str = 'auto'):
    """Check whether every GT box has a matched prediction in one image.

    This helper is intended for visualization filtering. It uses IoU as the
    per-box matching criterion, so ``iou_thr=0.75`` corresponds to AP75-style
    localization matching for a single image.

    Args:
        data_sample (DetDataSample): A detection sample with ``gt_instances``
            and ``pred_instances``.
        iou_thr (float): Minimum IoU for a GT-pred pair to match.
        score_thr (float, optional): Minimum prediction score to consider. If
            None, all predictions are considered.
        class_aware (bool): If True, GT and prediction labels must be equal.
        one_to_one (bool): If True, one prediction can match at most one GT.
        allow_empty_gt (bool): Whether images without GT boxes pass.
        allow_extra_preds (bool): Whether unmatched predictions are allowed.

    Returns:
        tuple[bool, dict]: Pass flag and compact matching details.
    """
    gt_instances = getattr(data_sample, 'gt_instances', None)
    pred_instances = getattr(data_sample, 'pred_instances', None)

    details = dict(
        gt_count=0,
        pred_count=0,
        considered_pred_count=0,
        matched_count=0,
        missing_gt_indices=[],
        unmatched_pred_indices=[],
        max_ious_per_gt=[],
        reason=None,
    )

    if gt_instances is None or not hasattr(gt_instances, 'bboxes'):
        return allow_empty_gt, details

    gt_bboxes = _to_cpu_tensor(gt_instances.bboxes, dtype=torch.float32)
    if gt_bboxes.numel() == 0:
        return allow_empty_gt, details
    gt_bboxes = gt_bboxes.reshape(-1, 4)
    gt_source_shape = _choose_bbox_source_shape(
        gt_bboxes, data_sample.metainfo, data_sample.metainfo.get(
            'img_shape', None), gt_bbox_source)
    gt_bboxes = _rescale_bbox_tensor(
        gt_bboxes,
        gt_source_shape,
        data_sample.metainfo.get('ori_shape', None))
    details['gt_count'] = int(gt_bboxes.shape[0])

    if pred_instances is None or not hasattr(pred_instances, 'bboxes'):
        details['missing_gt_indices'] = list(range(details['gt_count']))
        return False, details

    pred_bboxes = _to_cpu_tensor(pred_instances.bboxes, dtype=torch.float32)
    if pred_bboxes.numel() == 0:
        details['missing_gt_indices'] = list(range(details['gt_count']))
        return False, details
    pred_bboxes = pred_bboxes.reshape(-1, 4)
    details['pred_count'] = int(pred_bboxes.shape[0])

    pred_keep = torch.ones(pred_bboxes.shape[0], dtype=torch.bool)
    if score_thr is not None and hasattr(pred_instances, 'scores'):
        pred_scores = _to_cpu_tensor(pred_instances.scores, dtype=torch.float32)
        pred_keep = pred_scores >= score_thr
    kept_pred_indices = torch.nonzero(pred_keep, as_tuple=False).flatten()
    pred_bboxes = pred_bboxes[pred_keep]
    details['considered_pred_count'] = int(pred_bboxes.shape[0])

    if pred_bboxes.numel() == 0:
        details['missing_gt_indices'] = list(range(details['gt_count']))
        return False, details

    overlaps = bbox_overlaps(gt_bboxes, pred_bboxes)

    if class_aware:
        if not hasattr(gt_instances, 'labels') or not hasattr(
                pred_instances, 'labels'):
            details['missing_gt_indices'] = list(range(details['gt_count']))
            details['reason'] = 'missing_labels_for_class_aware_matching'
            return False, details
        gt_labels = _to_cpu_tensor(gt_instances.labels)
        pred_labels = _to_cpu_tensor(pred_instances.labels)[pred_keep]
        label_match = gt_labels[:, None] == pred_labels[None, :]
        overlaps = overlaps.masked_fill(~label_match, -1)

    max_ious = overlaps.max(dim=1).values
    details['max_ious_per_gt'] = [
        round(float(iou), 4) if float(iou) >= 0 else 0.0 for iou in max_ious
    ]

    candidate_gt, candidate_pred = torch.nonzero(
        overlaps >= iou_thr, as_tuple=True)

    matched_gt = set()
    matched_pred = set()
    if candidate_gt.numel() > 0:
        candidate_ious = overlaps[candidate_gt, candidate_pred]
        order = torch.argsort(candidate_ious, descending=True)
        for idx in order.tolist():
            gt_idx = int(candidate_gt[idx])
            pred_idx = int(candidate_pred[idx])
            if gt_idx in matched_gt:
                continue
            if one_to_one and pred_idx in matched_pred:
                continue
            matched_gt.add(gt_idx)
            matched_pred.add(pred_idx)

    details['matched_count'] = len(matched_gt)
    details['missing_gt_indices'] = [
        idx for idx in range(details['gt_count']) if idx not in matched_gt
    ]
    details['unmatched_pred_indices'] = [
        int(kept_pred_indices[idx]) for idx in range(len(kept_pred_indices))
        if idx not in matched_pred
    ]

    all_gt_matched = details['matched_count'] == details['gt_count']
    no_extra_preds = (
        allow_extra_preds or len(details['unmatched_pred_indices']) == 0)
    return all_gt_matched and no_extra_preds, details

@HOOKS.register_module()
class DetVisualizationHook(Hook):
    """Detection Visualization Hook. Used to visualize validation and testing
    process prediction results.

    In the testing phase:

    1. If ``show`` is True, it means that only the prediction results are
        visualized without storing data, so ``vis_backends`` needs to
        be excluded.
    2. If ``test_out_dir`` is specified, it means that the prediction results
        need to be saved to ``test_out_dir``. In order to avoid vis_backends
        also storing data, so ``vis_backends`` needs to be excluded.
    3. ``vis_backends`` takes effect if the user does not specify ``show``
        and `test_out_dir``. You can set ``vis_backends`` to WandbVisBackend or
        TensorboardVisBackend to store the prediction result in Wandb or
        Tensorboard.

    Args:
        draw (bool): whether to draw prediction results. If it is False,
            it means that no drawing will be done. Defaults to False.
        interval (int): The interval of visualization. Defaults to 50.
        score_thr (float): The threshold to visualize the bboxes
            and masks. Defaults to 0.3.
        show (bool): Whether to display the drawn image. Default to False.
        wait_time (float): The interval of show (s). Defaults to 0.
        test_out_dir (str, optional): directory where painted images
            will be saved in testing process.
        backend_args (dict, optional): Arguments to instantiate the
            corresponding backend. Defaults to None.
        fig_cell_width (float): Width of each subplot cell in inches. The total
            figure width will be fig_cell_width * column_num. Defaults to 4.0.
        fig_cell_height (float): Height of each subplot cell in inches. The total
            figure height will be fig_cell_height * row_num. Defaults to 3.0.
        fig_dpi (int): DPI (dots per inch) for saving figures. Higher DPI means
            higher resolution. Defaults to 100.
    """

    def __init__(self,
                 draw: bool = False,
                 interval: int = 50,
                 score_thr: float = 0.3,
                 show: bool = False,
                 wait_time: float = 0.,
                 test_out_dir: Optional[str] = None,
                 backend_args: dict = None,
                 fig_cell_width: float = 5.0,
                 fig_cell_height: float = 4.0,
                 fig_dpi: int = 200,
                 save_only_matched: bool = False,
                 match_iou_thr: float = 0.75,
                 match_score_thr: Optional[float] = None,
                 match_class_aware: bool = True,
                 match_one_to_one: bool = True,
                 match_allow_empty_gt: bool = False,
                 match_allow_extra_preds: bool = True,
                 compare_dark_enhanced: bool = False,
                 dark_image_root: Optional[str] = None,
                 normal_image_root: Optional[str] = None,
                 enhanced_image_root: Optional[str] = None,
                 enhanced_title: str = 'Enhanced / Reference',
                 single_image_source: Optional[str] = None,
                 single_image_bbox_type: str = 'pred',
                 gt_bbox_source: str = 'auto'):
        self._visualizer: Visualizer = Visualizer.get_current_instance()
        self.interval = interval
        self.score_thr = score_thr
        self.show = show
        if self.show:
            # No need to think about vis backends.
            self._visualizer._vis_backends = {}
            warnings.warn('The show is True, it means that only '
                          'the prediction results are visualized '
                          'without storing data, so vis_backends '
                          'needs to be excluded.')

        self.wait_time = wait_time
        self.backend_args = backend_args
        self.draw = draw
        self.test_out_dir = test_out_dir
        self._resolved_test_out_dir = None
        self._test_index = 0
        self._matched_img_ids = []
        
        # 图片尺寸配置参数
        self.fig_cell_width = fig_cell_width    # 每个子图单元格的宽度（英寸）
        self.fig_cell_height = fig_cell_height  # 每个子图单元格的高度（英寸）
        self.fig_dpi = fig_dpi                  # 保存图片的DPI（分辨率）

        # 测试可视化筛选：只有GT全部被预测框匹配时才保存图片。
        self.save_only_matched = save_only_matched
        self.match_iou_thr = match_iou_thr
        self.match_score_thr = match_score_thr
        self.match_class_aware = match_class_aware
        self.match_one_to_one = match_one_to_one
        self.match_allow_empty_gt = match_allow_empty_gt
        self.match_allow_extra_preds = match_allow_extra_preds
        self.compare_dark_enhanced = compare_dark_enhanced
        self.dark_image_root = dark_image_root
        self.enhanced_image_root = enhanced_image_root or normal_image_root
        self.enhanced_title = enhanced_title
        self.single_image_source = single_image_source
        self.single_image_bbox_type = single_image_bbox_type
        self.gt_bbox_source = gt_bbox_source
        
        # 多子图可视化配置 - 使用OrderedDict定义布局
        self.visualization_config = OrderedDict([
            ('rgb_dark', {
                # 'title': 'RGB Dark (Input)',
                'title': 'RGB Dark',
                'source': 'dark_img',  # 原始输入图片
                'bbox_type': 'gt',     # 显示GT bbox
                'position': 0          # 位置索引
            }),
            ('rgb_normal', {
                # 'title': 'RGB Normal (Reference / GT)',
                'title': 'RGB Normal',
                'source': 'normal_img',    # normal图片
                'bbox_type': 'gt',     # 显示GT bbox
                'position': 1          # 位置索引
            }),
            ('linear_enhanced', {
                # 'title': 'Linear Enhanced (Pred)',
                'title': 'Linear Enhanced',
                'source': 'linear_enhanced_img',  # 线性增强后图片
                'bbox_type': 'pred',   # 显示预测bbox
                'position': 3          # 位置索引
            }),
            ('enhanced', {
                # 'title': 'Enhanced (Pred)',
                'title': 'Enhanced',
                'source': 'enhanced_img',  # 非线性增强后图片
                'bbox_type': 'pred',   # 显示预测bbox
                'position': 2          # 位置索引
            })
        ])
        
        # 布局参数
        self.layout_params = {
            'horizontal': True,      # 水平排列
            'spacing': 5,           # 子图间距
            'title_height': 40,     # 标题区域高度
            'metrics_position': 'top_right',  # PSNR/SSIM位置
            'font_scale_base': 1.5, # 基础字体大小
            'background_alpha': 0.7 # 背景透明度
        }


        # # debug 论文实验可视化，只输出模型结果图
        self.visualization_config = OrderedDict([
            ('enhanced', {
                # 'title': 'Enhanced (Pred)',
                'title': 'Enhanced',
                'source': 'enhanced_img',  # 非线性增强后图片
                'bbox_type': 'pred',   # 显示预测bbox
                'position': 0          # 位置索引
            })
            
            # # debug 只可视化无噪图片
            # ('rgb_normal', {
            #     'title': 'RGB Normal',
            #     'source': 'normal_img',
            #     'bbox_type': 'gt',
            #     'position': 0
            # })
        ])
        # 布局参数
        self.layout_params = {
            'horizontal': True,      # 水平排列
            'spacing': 5,           # 子图间距
            'title_height': 0,     # 标题区域高度
            'metrics_position': 'top_right',  # PSNR/SSIM位置
            'font_scale_base': 1.5, # 基础字体大小
            'background_alpha': 0.7 # 背景透明度
        }


    def before_test(self, runner: Runner) -> None:
        self._matched_img_ids = []

    def _get_matched_id_output_dir(self, runner: Runner):
        if self._resolved_test_out_dir is not None:
            return self._resolved_test_out_dir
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
    
    def _add_metrics_to_image(self, img, psnr_value, ssim_value, lpips_value=None, niqe_value=None, brisque_value=None):
        """在图片上添加PSNR、SSIM、LPIPS、NIQE、BRISQUE指标信息"""
        # 确保图片是numpy数组格式
        if not isinstance(img, np.ndarray):
            img = np.array(img)
        
        # 复制图片以避免修改原图
        img_with_text = img.copy()
        
        # 获取图片尺寸
        h, w = img_with_text.shape[:2]
        
        # 设置文本参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.6, min(w, h) / 800)  # 根据图片大小调整字体大小
        thickness = max(1, int(font_scale * 2))
        
        # 准备文本内容
        texts = [
            f"PSNR: {psnr_value:.2f} dB",
            f"SSIM: {ssim_value:.4f}",
        ]
        
        # 添加新的指标（如果可用）
        if lpips_value is not None and lpips_value > 0:
            texts.append(f"LPIPS: {lpips_value:.4f}")
        if niqe_value is not None and niqe_value > 0:
            texts.append(f"NIQE: {niqe_value:.4f}")
        if brisque_value is not None and brisque_value > 0:
            texts.append(f"BRISQUE: {brisque_value:.2f}")
        
        # 计算所有文本的最大宽度和总高度
        margin = 10
        line_spacing = 10
        max_width = 0
        text_heights = []
        
        for text in texts:
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
            max_width = max(max_width, text_w)
            text_heights.append(text_h)
        
        # 计算背景尺寸
        bg_width = max_width + 2 * margin
        bg_height = sum(text_heights) + (len(texts) + 1) * margin + (len(texts) - 1) * line_spacing
        
        # 绘制文本背景（半透明黑色矩形）
        overlay = img_with_text.copy()
        cv2.rectangle(overlay, (0, 0), (bg_width, bg_height), (0, 0, 0), -1)
        
        # 混合背景
        alpha = 0.7  # 透明度
        img_with_text = cv2.addWeighted(img_with_text, 1 - alpha, overlay, alpha, 0)
        
        # 绘制所有文本（白色）
        y_pos = margin
        for text, text_h in zip(texts, text_heights):
            y_pos += text_h
            cv2.putText(img_with_text, text, (margin, y_pos), font, font_scale, (255, 255, 255), thickness)
            y_pos += margin + line_spacing
        
        return img_with_text
    
    def _add_metrics_to_panel(self, panel_img, metrics_dict, panel_type='enhanced'):
        """
        在单个面板的右上角添加指标信息
        
        Args:
            panel_img: 面板图像 numpy array [H, W, C]
            metrics_dict: 指标字典，包含 psnr, ssim, lpips, niqe, brisque, noise_level
            panel_type: 面板类型 'dark', 'normal', 'enhanced'
        
        Returns:
            带有指标的面板图像
        """
        if metrics_dict is None:
            return panel_img
            
        if not isinstance(panel_img, np.ndarray):
            panel_img = np.array(panel_img)
        
        img_with_metrics = panel_img.copy()
        h, w = img_with_metrics.shape[:2]
        
        # 设置文本参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.4, min(w, h) / 1000)
        thickness = max(1, int(font_scale * 2))
        
        # 根据面板类型准备文本内容
        texts = []
        if panel_type == 'normal':
            # Normal/DefaultISP 只显示无参考指标
            if metrics_dict.get('niqe', 0) > 0:
                texts.append(f"NIQE: {metrics_dict['niqe']:.2f}")
            if metrics_dict.get('brisque', 0) > 0:
                texts.append(f"BRISQUE: {metrics_dict['brisque']:.1f}")
            if metrics_dict.get('noise_level', 0) > 0:
                texts.append(f"Noise: {metrics_dict['noise_level']:.1f}")
        else:
            # dark 和 enhanced 显示完整指标
            if metrics_dict.get('psnr', 0) > 0:
                texts.append(f"PSNR: {metrics_dict['psnr']:.2f}")
            if metrics_dict.get('ssim', 0) > 0:
                texts.append(f"SSIM: {metrics_dict['ssim']:.4f}")
            if metrics_dict.get('lpips', 0) > 0:
                texts.append(f"LPIPS: {metrics_dict['lpips']:.4f}")
            if metrics_dict.get('niqe', 0) > 0:
                texts.append(f"NIQE: {metrics_dict['niqe']:.2f}")
            if metrics_dict.get('brisque', 0) > 0:
                texts.append(f"BRISQUE: {metrics_dict['brisque']:.1f}")
            if metrics_dict.get('noise_level', 0) > 0:
                texts.append(f"Noise: {metrics_dict['noise_level']:.1f}")
        
        if not texts:
            return panel_img
        
        # 计算文本尺寸
        margin = 5
        line_spacing = 3
        max_width = 0
        text_heights = []
        
        for text in texts:
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
            max_width = max(max_width, text_w)
            text_heights.append(text_h)
        
        # 计算背景尺寸和位置（右上角）
        bg_width = max_width + 2 * margin
        bg_height = sum(text_heights) + (len(texts) + 1) * margin + (len(texts) - 1) * line_spacing
        bg_x1 = w - bg_width
        bg_y1 = 0
        
        # 绘制半透明背景
        overlay = img_with_metrics.copy()
        cv2.rectangle(overlay, (bg_x1, bg_y1), (w, bg_height), (0, 0, 0), -1)
        alpha = 0.6
        img_with_metrics = cv2.addWeighted(img_with_metrics, 1 - alpha, overlay, alpha, 0)
        
        # 绘制文本（白色）
        text_x = w - max_width - margin
        y_pos = margin
        for text, text_h in zip(texts, text_heights):
            y_pos += text_h
            cv2.putText(img_with_metrics, text, (text_x, y_pos), font, font_scale, (255, 255, 255), thickness)
            y_pos += margin + line_spacing
        
        return img_with_metrics
    
    def _load_image_by_source(self, source_type, data_sample):
        """根据source类型加载对应的图片"""
        metainfo = data_sample.metainfo

        if source_type == 'dark_img':
            img = metainfo.get('dark_img')
            if img is not None:
                return img
            return self._load_compare_image(data_sample, self.dark_image_root)

        elif source_type == 'normal_img':
            img = metainfo.get('normal_img')
            if img is not None:
                return img
            normal_img_id_offset = 0
            # normal_img_id_offset = -1  # debug LOD RGB_normal: use img_id - 1.
            return self._load_compare_image(
                data_sample,
                self.enhanced_image_root,
                auto_enhanced=True,
                img_id_offset=normal_img_id_offset)

        elif source_type == 'enhanced_img':
            return metainfo.get('enhanced_img')

        elif source_type == 'enhanced_img_metric_size':
            img = metainfo.get('enhanced_img_metric_size')
            if img is not None:
                return img
            return metainfo.get('enhanced_img')

        elif source_type == 'linear_enhanced_img':
            return metainfo.get('linear_enhanced_img')

        elif source_type == 'linear_enhanced_img_metric_size':
            return metainfo.get('linear_enhanced_img_metric_size')

        else:
            raise ValueError(f"Unknown source type: {source_type}")

    def _has_multi_panel_sources(self, data_sample):
        """Whether the sample contains the custom enhanced-image metadata."""
        metainfo = data_sample.metainfo
        keys = ('dark_img', 'normal_img', 'enhanced_img', 'linear_enhanced_img')
        return any(metainfo.get(key) is not None for key in keys)

    def _get_visualized_image(self, img, data_sample, bbox_type='gt'):
        """
        使用MMDetection现有的可视化系统来绘制bbox
        """
        # 确保图片是numpy数组
        if not isinstance(img, np.ndarray):
            img = np.array(img)
        img = _resize_image_to_shape(img, _target_visual_shape(data_sample))
        
        # 创建data_sample的副本，避免修改原始数据
        vis_data_sample = deepcopy(data_sample)
        _align_bboxes_for_visualization(vis_data_sample, img.shape[:2],
                                        bbox_type, self.gt_bbox_source)
        
        # 使用现有的可视化器绘制
        self._visualizer.add_datasample(
            name='temp_vis',
            image=img,
            data_sample=vis_data_sample,
            show=False,  # 不显示，只获取图像
            wait_time=0,
            pred_score_thr=self.score_thr,
            out_file=None,
            step=0,
            draw_gt=bbox_type == 'gt',
            draw_pred=bbox_type == 'pred',
        )
        
        # 获取绘制后的图像
        vis_img = self._visualizer.get_image()
        
        return vis_img

    def _load_compare_image(self,
                            data_sample,
                            root=None,
                            auto_enhanced=False,
                            img_id_offset=0):
        """Load an RGB image for two-panel dark/enhanced comparison."""
        img_id = _image_id_from_sample(data_sample)
        if img_id_offset != 0:
            img_id = str(int(img_id) + img_id_offset)
        img_path = None
        if root is not None:
            img_path = _find_image_by_id(root, img_id)
        elif auto_enhanced:
            img_path = _auto_enhanced_path(data_sample.img_path, img_id)
        else:
            img_path = data_sample.img_path

        if img_path is None or not osp.exists(img_path):
            return None
        return _load_image_from_path(img_path, backend_args=self.backend_args)

    def _create_dark_enhanced_comparison(self, data_sample):
        """Create dark/defaultISP/enhanced comparison visualization."""
        dark_img = self._load_compare_image(data_sample, self.dark_image_root)
        defaultisp_img = self._load_compare_image(
            data_sample, self.enhanced_image_root, auto_enhanced=True)
        enhanced_img = data_sample.metainfo.get('enhanced_img', None)
        if dark_img is None or defaultisp_img is None:
            return None

        dark_vis = self._get_visualized_image(dark_img, data_sample, 'gt')
        defaultisp_vis = self._get_visualized_image(defaultisp_img,
                                                    data_sample, 'gt')
        dark_metrics = data_sample.metainfo.get('dark_metrics', None)
        defaultisp_metrics = data_sample.metainfo.get('normal_metrics', None)
        if dark_metrics is not None:
            dark_vis = self._add_metrics_to_panel(
                dark_vis, dark_metrics, 'enhanced')
        if defaultisp_metrics is not None:
            defaultisp_vis = self._add_metrics_to_panel(
                defaultisp_vis, defaultisp_metrics, 'normal')

        panels = [dark_vis, defaultisp_vis]
        panel_info = [
            dict(title='Dark Image', position=0),
            dict(title='DefaultISP Image', position=1),
        ]
        if enhanced_img is not None:
            enhanced_vis = self._get_visualized_image(enhanced_img,
                                                      data_sample, 'pred')
            enhanced_metrics = data_sample.metainfo.get(
                'enhanced_metrics', None)
            if enhanced_metrics is not None:
                enhanced_vis = self._add_metrics_to_panel(
                    enhanced_vis, enhanced_metrics, 'enhanced')
            panels.append(enhanced_vis)
            panel_info.append(dict(title=self.enhanced_title, position=2))

        return self._combine_panels(panels, panel_info)

    def _create_single_image_visualization(self, data_sample):
        """Create a one-panel visualization from a configured image source."""
        img = self._load_image_by_source(self.single_image_source, data_sample)
        if img is None:
            return None
        if (self.single_image_bbox_type in (None, 'none')
                and self.single_image_source.endswith('_metric_size')):
            vis_img = img
        else:
            vis_img = self._get_visualized_image(
                img, data_sample, self.single_image_bbox_type)
        source_to_metrics = {
            'dark_img': (data_sample.metainfo.get('dark_metrics'), 'dark'),
            'normal_img': (data_sample.metainfo.get('normal_metrics'),
                           'normal'),
            'linear_enhanced_img': (
                data_sample.metainfo.get('linear_metrics'), 'enhanced'),
            'enhanced_img': (
                data_sample.metainfo.get('enhanced_metrics'), 'enhanced'),
        }
        metrics, panel_type = source_to_metrics.get(
            self.single_image_source, (None, 'enhanced'))
        
        # debug 注释掉下面2行，就不会出现指标面板，方便查看纯净的图片效果
        # if metrics is not None:
        #     vis_img = self._add_metrics_to_panel(vis_img, metrics, panel_type)
        return vis_img
            
    def _create_multi_panel_visualization(self, data_sample,
                                          psnr_value=None, ssim_value=None, 
                                          lpips_value=None, niqe_value=None, brisque_value=None,
                                          noise_level_value=None):
        """创建多面板可视化图片，根据visualization_config配置，每个面板显示对应指标"""
        metainfo = data_sample.metainfo
        has_multi_panel_sources = self._has_multi_panel_sources(data_sample)

        if not has_multi_panel_sources:
            base_img = _load_image_from_path(data_sample.img_path,
                                             backend_args=self.backend_args)
            return self._get_visualized_image(base_img, data_sample, 'pred')

        # 获取四种图像的完整指标
        enhanced_metrics = metainfo.get('enhanced_metrics', None)
        linear_metrics = metainfo.get('linear_metrics', None)
        dark_metrics = metainfo.get('dark_metrics', None)
        normal_metrics = metainfo.get('normal_metrics', None)
        
        # source类型到指标字典和面板类型的映射
        source_to_metrics = {
            'dark_img': (dark_metrics, 'dark'),
            'normal_img': (normal_metrics, 'normal'),
            'linear_enhanced_img': (linear_metrics, 'enhanced'),  # linear也显示完整指标
            'enhanced_img': (enhanced_metrics, 'enhanced')
        }
        
        # 收集所有子图
        panels = []
        panel_info = []
        visualization_config = self.visualization_config
        if self.compare_dark_enhanced:
            visualization_config = OrderedDict([
                ('rgb_dark', {
                    'title': 'Dark Image',
                    'source': 'dark_img',
                    'bbox_type': 'gt',
                    'position': 0
                }),
                ('defaultisp', {
                    'title': 'DefaultISP Image',
                    'source': 'normal_img',
                    'bbox_type': 'gt',
                    'position': 1
                }),
                ('enhanced', {
                    'title': self.enhanced_title,
                    'source': 'enhanced_img',
                    'bbox_type': 'pred',
                    'position': 2
                })
            ])
        
        for panel_name, config in visualization_config.items():
            # 加载对应的图片
            img = self._load_image_by_source(config['source'], data_sample)
            if img is None:
                continue
            metrics_dict, panel_type = source_to_metrics.get(
                config['source'], (None, 'enhanced'))
            
            # 使用现有可视化系统绘制bbox
            img_with_bbox = self._get_visualized_image(img, data_sample, config['bbox_type'])
            
            # 调整图片尺寸（以第一张图为基准）
            if len(panels) == 0:
                base_height, base_width = img_with_bbox.shape[:2]
            else:
                img_with_bbox = cv2.resize(img_with_bbox, (base_width, base_height))
            
            # 为每个面板添加对应的指标
            # vis debug
            if metrics_dict is not None:
                img_with_bbox = self._add_metrics_to_panel(
                    img_with_bbox, metrics_dict, panel_type)
            
            panels.append(img_with_bbox)
            panel_info.append({
                'name': panel_name,
                'title': config['title'],
                'position': config['position']
            })

        if not panels:
            base_img = _load_image_from_path(data_sample.img_path,
                                             backend_args=self.backend_args)
            return self._get_visualized_image(base_img, data_sample, 'pred')
        
        # 根据position排序
        sorted_panels = sorted(zip(panels, panel_info), key=lambda x: x[1]['position'])
        panels = [p[0] for p in sorted_panels]
        panel_info = [p[1] for p in sorted_panels]
        
        # 创建拼接图片
        combined_img = self._combine_panels(panels, panel_info)
        
        return combined_img
    
    def _combine_panels(self, panels, panel_info):
        """拼接多个面板"""
        if not panels:
            return np.zeros((100, 100, 3), dtype=np.uint8)
        
        num_panels = len(panels)
        panel_height, panel_width = panels[0].shape[:2]
        
        # 计算布局
        if self.layout_params['horizontal']:
            # 水平排列
            spacing = self.layout_params['spacing']
            title_height = self.layout_params['title_height']
            
            # 计算总尺寸
            total_width = num_panels * panel_width + (num_panels - 1) * spacing
            total_height = panel_height + title_height
            
            # 创建画布
            combined = np.ones((total_height, total_width, 3), dtype=np.uint8) * 255
            
            # 拼接图片和添加标题
            for i, (panel, info) in enumerate(zip(panels, panel_info)):
                x_offset = i * (panel_width + spacing)
                y_offset = title_height
                
                # 粘贴图片
                combined[y_offset:y_offset + panel_height, x_offset:x_offset + panel_width] = panel
                
                # 添加标题
                if title_height > 0 and info.get('title'):
                    self._add_panel_title(combined, info['title'], x_offset,
                                          panel_width, title_height)
                
                # 添加分隔线（除了最后一个）
                if i < num_panels - 1:
                    sep_x = x_offset + panel_width + spacing // 2
                    cv2.line(combined, (sep_x, 0), (sep_x, total_height), (200, 200, 200), 2)
        else:
            # 垂直排列（未来扩展）
            # TODO: 实现垂直布局
            combined = panels[0]  # 暂时返回第一个面板
        
        return combined
    
    def _add_panel_title(self, combined_img, title, x_offset, panel_width, title_height):
        """为面板添加标题"""
        if title_height <= 0 or not title:
            return
        
        # 设置字体参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = self.layout_params['font_scale_base']
        thickness = 2
        
        # 计算文本尺寸和位置
        (text_w, text_h), _ = cv2.getTextSize(title, font, font_scale, thickness)
        text_x = x_offset + (panel_width - text_w) // 2
        text_y = (title_height + text_h) // 2
        
        # 绘制标题背景
        bg_color = (240, 240, 240)  # 浅灰色背景
        cv2.rectangle(combined_img, (x_offset, 0), (x_offset + panel_width, title_height), bg_color, -1)
        
        # 绘制标题文本
        cv2.putText(combined_img, title, (text_x, text_y), font, font_scale, (0, 0, 0), thickness)
    
    def _add_metrics_to_combined_image(self, combined_img, psnr_value, ssim_value,
                                       lpips_value=None, niqe_value=None, brisque_value=None,
                                       noise_level_value=None):
        """在拼接图片上添加PSNR、SSIM、LPIPS、NIQE、BRISQUE指标"""
        
        # 获取图片尺寸
        h, w = combined_img.shape[:2]
        
        # 设置文本参数
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = self.layout_params['font_scale_base'] * 2
        thickness = 2
        
        # 准备文本内容
        texts = [
            f"PSNR: {psnr_value:.2f} dB",
            f"SSIM: {ssim_value:.4f}",
        ]
        
        # 添加新的指标（如果可用）
        if lpips_value is not None and lpips_value > 0:
            texts.append(f"LPIPS: {lpips_value:.4f}")
        if niqe_value is not None and niqe_value > 0:
            texts.append(f"NIQE: {niqe_value:.4f}")
        if brisque_value is not None and brisque_value > 0:
            texts.append(f"BRISQUE: {brisque_value:.2f}")
        if noise_level_value is not None and noise_level_value > 0:
            texts.append(f"Noise Level: {noise_level_value:.2f}")
        
        # 计算所有文本的最大宽度
        margin = 15
        line_spacing = 10
        max_width = 0
        text_heights = []
        
        for text in texts:
            (text_w, text_h), _ = cv2.getTextSize(text, font, font_scale, thickness)
            max_width = max(max_width, text_w)
            text_heights.append(text_h)
        
        # 设置位置（右上角）
        metrics_x = w - max_width - margin
        
        # 绘制背景
        overlay = combined_img.copy()
        bg_width = max_width + 2 * margin
        bg_height = sum(text_heights) + (len(texts) + 1) * margin + (len(texts) - 1) * line_spacing
        bg_x1 = w - bg_width
        bg_y1 = 0
        bg_x2 = w
        bg_y2 = bg_height
        
        cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (0, 0, 0), -1)
        
        # 混合背景
        alpha = self.layout_params['background_alpha']
        combined_img = cv2.addWeighted(combined_img, 1 - alpha, overlay, alpha, 0)
        
        # 绘制所有文本（白色）
        y_pos = margin
        for text, text_h in zip(texts, text_heights):
            y_pos += text_h
            cv2.putText(combined_img, text, (metrics_x, y_pos), font, font_scale, (255, 255, 255), thickness)
            y_pos += margin + line_spacing
        
        return combined_img
    
    def _create_second_row_visualization(self, data_sample, target_width=None):
        """
        创建第二行的大图可视化
        Args:
            data_sample: 包含数据的data_sample
            target_width: 目标宽度，用于和上面的检测结果图对齐
        Returns:
            numpy array: 第二行图像 (H, W, 3) RGB格式，如果没有数据返回None
        """
        metainfo = data_sample.metainfo
        
        glo_ccm = metainfo.get('glo_tensor', None)
        default_linear_enhanced_image = metainfo.get('default_linear_enhanced_image', None)
        linear_local_ccm_image = metainfo.get('linear_local_ccm_image', None)
        linear_enhanced_image = metainfo.get('linear_enhanced_image', None)
        if (glo_ccm is None and default_linear_enhanced_image is None
                and linear_local_ccm_image is None
                and linear_enhanced_image is None):
            return None
        num_imgs = 4
        
        # 创建figure
        fig = plt.figure(figsize=(self.fig_cell_width * num_imgs, self.fig_cell_height))
        gs = fig.add_gridspec(1, num_imgs)
        
        cur_col = 0
        # if default_linear_enhanced_image is not None:
        #     ax = fig.add_subplot(gs[0, cur_col])
        #     ax.imshow(default_linear_enhanced_image)
        #     ax.set_title('Default Linear Enhanced', fontsize=10)
        #     ax.axis('off')
        #     cur_col += 1
        
        if linear_local_ccm_image is not None:
            ax = fig.add_subplot(gs[0, cur_col])
            ax.imshow(linear_local_ccm_image)
            ax.set_title('Pred Linear Local CCM Image', fontsize=10)
            ax.axis('off')
            cur_col += 1
            
            ax = fig.add_subplot(gs[0, cur_col])
            ax.imshow(linear_local_ccm_image ** (1/5.2))
            ax.set_title('Pred Linear Local CCM Image ** (1/5.2)', fontsize=10)
            ax.axis('off')
            cur_col += 1
            
            if glo_ccm is not None and glo_ccm.shape[0] == 9:
                H, W, _ = linear_local_ccm_image.shape  # [H, W, 3]
                glo_ccm = np.array(glo_ccm).max(1, keepdims=True).max(2, keepdims=True)  # [9, 1, 1]
                glo_ccm = np.tile(glo_ccm, (1, H, W))  # [9, H, W]
                glo_ccm = glo_ccm.transpose(1, 2, 0).reshape(H, W, 3, 3)  # [H, W, 3, 3]
                glo_lin_img = glo_ccm @ linear_local_ccm_image[..., np.newaxis]
                glo_lin_img = np.clip(glo_lin_img, a_min=0, a_max=None)
                glo_lin_img = glo_lin_img.squeeze(-1)
                ax = fig.add_subplot(gs[0, cur_col])
                ax.imshow(glo_lin_img ** (1/5.2))
                ax.set_title('Pred max Global CCM @ Linear Local CCM Image ** (1/5.2)', fontsize=10)
                ax.axis('off')
                cur_col += 1
            
        if linear_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, cur_col])
            ax.imshow(linear_enhanced_image ** (1/5.2))
            ax.set_title('Pred Linear Enhanced Image ** (1/5.2)', fontsize=10)
            ax.axis('off')
            cur_col += 1
        plt.tight_layout()
        
        # 转换为图像
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        combined = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        buf.close()
        plt.close(fig)
        
        # 调整大小
        if target_width is not None and combined.shape[1] != target_width:
            scale = target_width / combined.shape[1]
            combined = cv2.resize(combined, (target_width, int(combined.shape[0] * scale)))
        
        return combined
    
    def residual_vis(self, data_sample, target_width=None):
        """可视化残差的rgb, ycbcr三通道"""
        metainfo = data_sample.metainfo
        
        # 计算有效图片数量
        default_linear_enhanced_image = metainfo.get('default_linear_enhanced_image', None)
        default_enhanced_image = metainfo.get('default_enhanced_image', None)
        linear_residual = metainfo.get('linear_residual', None)
        nonlinear_residual = metainfo.get('nonlinear_residual', None)
        num_imgs = 4
        
        # 创建figure
        fig = plt.figure(figsize=(self.fig_cell_width * num_imgs, self.fig_cell_height))
        gs = fig.add_gridspec(1, num_imgs)
        
        ax = fig.add_subplot(gs[0, 0])
        im = ax.imshow(default_linear_enhanced_image)
        ax.set_title(f'DefaultISP Linear Enhanced', fontsize=10)
        ax.axis('off')
        
        ax = fig.add_subplot(gs[0, 1])
        im = ax.imshow(default_enhanced_image)
        ax.set_title(f'DefaultISP Nonlinear Enhanced', fontsize=10)
        ax.axis('off')
        
        if linear_residual is not None:
            ax = fig.add_subplot(gs[0, 2])
            im = ax.imshow(linear_residual)
            ax.set_title(f'Pred Linear Residual', fontsize=10)
            ax.axis('off')
        
        # Default ISP Enhanced Intensity
        if nonlinear_residual is not None:
            ax = fig.add_subplot(gs[0, 3])
            im = ax.imshow(nonlinear_residual)
            ax.set_title(f'Pred Nonlinear Residual', fontsize=10)
            ax.axis('off')
        
        plt.tight_layout()
        
        # 转换为图像
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        combined = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        buf.close()
        plt.close(fig)
        
        # 调整大小
        if target_width is not None and combined.shape[1] != target_width:
            scale = target_width / combined.shape[1]
            combined = cv2.resize(combined, (target_width, int(combined.shape[0] * scale)))
        
        return combined

    def denoise_residual_vis(self, data_sample, target_width=None):
        """可视化残差的rgb, ycbcr三通道"""
        metainfo = data_sample.metainfo
        
        # 计算有效图片数量
        default_linear_enhanced_image = metainfo.get('default_linear_enhanced_image', None)
        default_enhanced_image = metainfo.get('default_enhanced_image', None)
        linear_enhanced_image = metainfo.get('linear_enhanced_image', None)
        nonlinear_enhanced_image = metainfo.get('nonlinear_enhanced_image', None)
        num_imgs = 4
        
        # 创建figure
        fig = plt.figure(figsize=(self.fig_cell_width * num_imgs, self.fig_cell_height))
        gs = fig.add_gridspec(1, num_imgs)
        
        if linear_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, 0])
            im = ax.imshow(100 * (default_linear_enhanced_image - linear_enhanced_image))
            ax.set_title(f'100 * (Default Linear Enhanced - Pred Linear Enhanced)', fontsize=10)
            ax.axis('off')
        
            ax = fig.add_subplot(gs[0, 1])
            im = ax.imshow(100 * (linear_enhanced_image - default_linear_enhanced_image))
            ax.set_title(f'100 * (Pred Linear Enhanced - Default Linear Enhanced)', fontsize=10)
            ax.axis('off')
        
        if nonlinear_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, 2])
            im = ax.imshow(10 * (default_enhanced_image - nonlinear_enhanced_image))
            ax.set_title(f'10 * (Default Enhanced - Pred Nonlinear Enhanced)', fontsize=10)
            ax.axis('off')
        
            # Default ISP Enhanced Intensity
            ax = fig.add_subplot(gs[0, 3])
            im = ax.imshow(10 * (nonlinear_enhanced_image - default_enhanced_image))
            ax.set_title(f'10 * (Pred Nonlinear Enhanced - Default Enhanced)', fontsize=10)
            ax.axis('off')

        plt.tight_layout()
        
        # 转换为图像
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        combined = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        buf.close()
        plt.close(fig)
        
        # 调整大小
        if target_width is not None and combined.shape[1] != target_width:
            scale = target_width / combined.shape[1]
            combined = cv2.resize(combined, (target_width, int(combined.shape[0] * scale)))
        
        return combined

    
    def _create_third_row_visualization(self, data_sample, target_width=None):
        """
        创建第三行的大图可视化（使用matplotlib，带colorbar）
        Args:
            data_sample: 包含数据的data_sample
            target_width: 目标宽度，用于和上面的检测结果图对齐
        Returns:
            numpy array: 第三行图像 (H, W, 3) RGB格式，如果没有数据返回None
        """
        metainfo = data_sample.metainfo
        
        # 收集要显示的图片
        images_to_show = []
        titles = []
        cmaps = []  # 每个图对应的colormap
        
        # Default ISP Linear Enhanced Intensity
        if 'default_linear_enhanced_ycbcr' in metainfo:
            img = metainfo['default_linear_enhanced_ycbcr'][..., 0]
            if img is not None:
                images_to_show.append(img)
                titles.append('Default Linear Enhanced\nGray Image')
                cmaps.append('gray')  # gray colormap显示强度
        
        # Default Linear Enhanced Dark Mask
        if 'chromaticity_default_linear_enhanced_dark_mask' in metainfo:
            img = metainfo['chromaticity_default_linear_enhanced_dark_mask']
            if img is not None:
                images_to_show.append(img)
                titles.append('Chromaticity Mask\nDefault Linear Enhanced')
                cmaps.append('gray')  # 使用gray colormap显示mask
        
        # Default Linear Enhanced Dark Mask
        if 'exposure_default_linear_enhanced_dark_mask' in metainfo:
            img = metainfo['exposure_default_linear_enhanced_dark_mask']
            if img is not None:
                images_to_show.append(img)
                titles.append('Exposure Mask\nDefault Linear Enhanced')
                cmaps.append('gray')  # 使用gray colormap显示mask
        
        # Default ISP Enhanced Intensity
        if 'default_enhanced_ycbcr' in metainfo:
            img = metainfo['default_enhanced_ycbcr'][..., 0]
            if img is not None:
                images_to_show.append(img)
                titles.append('Default Enhanced\nGray Image')
                cmaps.append('gray')
        
        # Default Enhanced Dark Mask
        if 'default_enhanced_dark_mask' in metainfo:
            img = metainfo['default_enhanced_dark_mask']
            if img is not None:
                images_to_show.append(img)
                titles.append('Default Enhanced\nDark Mask')
                cmaps.append('gray')
        
        # 如果没有图片可显示，返回None
        if len(images_to_show) == 0:
            return None
        
        # 使用matplotlib创建figure
        num_imgs = len(images_to_show)
        # 使用可配置的单元格尺寸，总尺寸随子图数量自动放大
        fig_width = self.fig_cell_width * num_imgs
        fig_height = self.fig_cell_height
        
        fig, axes = plt.subplots(1, num_imgs, figsize=(fig_width, fig_height))
        
        # 如果只有一个图，axes不是数组，需要转换
        if num_imgs == 1:
            axes = [axes]
        
        # 绘制每个子图
        for i, (img, title, cmap) in enumerate(zip(images_to_show, titles, cmaps)):
            ax = axes[i]
            
            # 处理图像维度
            if len(img.shape) == 3:
                # 如果是3通道，转换为单通道（取平均或者灰度）
                if img.shape[2] == 3:
                    img_gray = np.mean(img, axis=2)
                else:
                    img_gray = img[:, :, 0]
            else:
                img_gray = img
            
            # 显示图像
            vmin, vmax = img_gray.min(), img_gray.max()
            im = ax.imshow(img_gray, cmap=cmap, aspect='auto', vmin=vmin, vmax=vmax)
            
            # 添加标题（显示数值范围）
            ax.set_title(f'{title}\nMin: {vmin:.4f}, Max: {vmax:.4f}, Mean: {np.mean(img_gray):.4f}', 
                        fontsize=11, pad=10)
            ax.axis('off')
            
            # 添加colorbar
            cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=9)
        
        # 调整布局
        plt.tight_layout()
        
        # 转换figure为numpy数组
        fig.canvas.draw()
        buf = io.BytesIO()
        # 使用可配置的DPI保存，DPI越高图片越清晰
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        img_arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
        buf.close()
        plt.close(fig)
        
        # 解码为图像
        combined = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        combined = cv2.cvtColor(combined, cv2.COLOR_BGR2RGB)
        
        # 如果指定了目标宽度，调整大小
        if target_width is not None and combined.shape[1] != target_width:
            scale = target_width / combined.shape[1]
            new_h = int(combined.shape[0] * scale)
            combined = cv2.resize(combined, (target_width, new_h))
        
        return combined
    
    def defaultISP_ycbcr_vis(self, data_sample, target_width=None):
        """可视化defaultISP的rgb, ycbcr三通道"""
        metainfo = data_sample.metainfo
        
        # 计算有效图片数量
        default_enhanced_image = metainfo.get('default_enhanced_image')
        default_enhanced_ycbcr = metainfo.get('default_enhanced_ycbcr')
        num_imgs = 4
        
        # 创建figure
        fig = plt.figure(figsize=(self.fig_cell_width * num_imgs, self.fig_cell_height))
        gs = fig.add_gridspec(1, num_imgs)
        idx = 0
        
        if default_enhanced_image is not None:
            img = default_enhanced_image
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, aspect='auto')
            ax.set_title(f'DefaultISP Nonlinear Enhanced', fontsize=10)
            ax.axis('off')
            idx += 1
        
        # Default ISP Enhanced Intensity
        if default_enhanced_ycbcr is not None:
            img = default_enhanced_ycbcr[..., 0]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='gray', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Default Enhanced Y\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
            img = default_enhanced_ycbcr[..., 1]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='Blues_r', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Default Enhanced Cb\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
            img = default_enhanced_ycbcr[..., 2]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='Reds_r', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Default Enhanced Cr\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
        plt.tight_layout()
        
        # 转换为图像
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        combined = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        buf.close()
        plt.close(fig)
        
        # 调整大小
        if target_width is not None and combined.shape[1] != target_width:
            scale = target_width / combined.shape[1]
            combined = cv2.resize(combined, (target_width, int(combined.shape[0] * scale)))
        
        return combined

    def pred_nonlienar_residual_vis(self, data_sample, target_width=None):
        """可视化pred的非线性残差rgb, ycbcr三通道"""
        metainfo = data_sample.metainfo
        
        # 计算有效图片数量
        nonlinear_residual = metainfo.get('nonlinear_residual')
        pred_nonlinear_residual_ycbcr = metainfo.get('pred_nonlinear_residual_ycbcr')
        num_imgs = 4
        
        # 创建figure
        fig = plt.figure(figsize=(self.fig_cell_width * num_imgs, self.fig_cell_height))
        gs = fig.add_gridspec(1, num_imgs)
        idx = 0
        
        if nonlinear_residual is not None:
            img = nonlinear_residual
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, aspect='auto')
            ax.set_title(f'Pred Nonlinear Residual', fontsize=10)
            ax.axis('off')
            idx += 1
        
        # Default ISP Enhanced Intensity
        if pred_nonlinear_residual_ycbcr is not None:
            img = pred_nonlinear_residual_ycbcr[..., 0]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='gray', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Pred Nonlinear Residual Y\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
            img = pred_nonlinear_residual_ycbcr[..., 1]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='Blues_r', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Pred Nonlinear Residual Cb\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
            img = pred_nonlinear_residual_ycbcr[..., 2]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='Reds_r', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Pred Nonlinear Residual Cr\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
        plt.tight_layout()
        
        # 转换为图像
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        combined = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        buf.close()
        plt.close(fig)
        
        # 调整大小
        if target_width is not None and combined.shape[1] != target_width:
            scale = target_width / combined.shape[1]
            combined = cv2.resize(combined, (target_width, int(combined.shape[0] * scale)))
        
        return combined

    def pred_nonlienar_vis(self, data_sample, target_width=None):
        """可视化pred的非线性rgb, ycbcr三通道"""
        metainfo = data_sample.metainfo
        
        # 计算有效图片数量
        nonlinear_enhanced_image = metainfo.get('nonlinear_enhanced_image')
        pred_nonlinear_enhanced_ycbcr = metainfo.get('pred_nonlinear_enhanced_ycbcr')
        num_imgs = 4
        
        # 创建figure
        fig = plt.figure(figsize=(self.fig_cell_width * num_imgs, self.fig_cell_height))
        gs = fig.add_gridspec(1, num_imgs)
        idx = 0
        
        if nonlinear_enhanced_image is not None:
            img = nonlinear_enhanced_image
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, aspect='auto')
            ax.set_title(f'Pred Nonlinear', fontsize=10)
            ax.axis('off')
            idx += 1
        
        # Default ISP Enhanced Intensity
        if pred_nonlinear_enhanced_ycbcr is not None:
            img = pred_nonlinear_enhanced_ycbcr[..., 0]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='gray', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Pred Nonlinear Y\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
            img = pred_nonlinear_enhanced_ycbcr[..., 1]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='Blues_r', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Pred Nonlinear Cb\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
            img = pred_nonlinear_enhanced_ycbcr[..., 2]
            ax = fig.add_subplot(gs[0, idx])
            im = ax.imshow(img, cmap='Reds_r', aspect='auto', vmin=0, vmax=1)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title(f'Pred Nonlinear Cr\nMin: {img.min():.4f}, Max: {img.max():.4f}, Mean: {img.mean():.4f}', fontsize=10)
            ax.axis('off')
            idx += 1
        
        plt.tight_layout()
        
        # 转换为图像
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        combined = cv2.cvtColor(cv2.imdecode(np.frombuffer(buf.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        buf.close()
        plt.close(fig)
        
        # 调整大小
        if target_width is not None and combined.shape[1] != target_width:
            scale = target_width / combined.shape[1]
            combined = cv2.resize(combined, (target_width, int(combined.shape[0] * scale)))
        
        return combined


    def _create_comprehensive_analysis_figure(self, data_sample, target_width=None):
        """
        根据存储的综合分析数据生成可视化图
        Args:
            data_sample: 包含综合分析数据的data_sample
            target_width: 目标宽度，用于和检测结果图对齐
        Returns:
            numpy array: 综合分析图 (H, W, 3) RGB格式
        """
        metainfo = data_sample.metainfo
        
        # 检查是否有综合分析数据
        if not metainfo.get('has_comprehensive_analysis', False):
            return None
        
        # 提取数据
        local_ccm = metainfo.get('local_tensor', None)  # [12, H, W] numpy  # local ccm
        glo_ccm = metainfo.get('glo_tensor', None)  # [12, H, W] numpy  # global ccm
        r_list = metainfo.get('r_list', None)  # list of [C, H, W] numpy
        nonlinear_residual = metainfo.get('nonlinear_residual', None)  # [3, H, W] numpy
        linear_enhanced_ccm = metainfo.get('linear_enhanced_ccm', None)  # [12, H, W]  # global + local ccm
        default_enhanced_image = metainfo.get('default_enhanced_image', None)
        linear_enhanced_image = metainfo.get('linear_enhanced_image')
        linear_residual = metainfo.get('linear_residual')
        gray_img = metainfo.get('gray_img', None)
        img_type_for_loss = metainfo.get('img_type_for_loss', None)
        nonlinear_enhanced_image = metainfo.get('nonlinear_enhanced_image')
        dark_rgb = metainfo.get('dark_rgb_model_size')
        normal_img = metainfo.get('normal_img')  # 这个可能是从之前的_store_enhanced_images存的
        patch_exposure_map = _safe_spatial_crop(
            metainfo.get('patch_exposure_map', None))
        default_patch_exposure_map = _safe_spatial_crop(
            metainfo.get('default_patch_exposure_map', None))  # 原图曝光度map
        chrom_linear_map = metainfo.get('chrom_linear_map', None)
        chrom_nonlinear_map = metainfo.get('chrom_nonlinear_map', None)
        pred_linear_enhanced_ycbcr = metainfo.get('pred_linear_enhanced_ycbcr', None)
        pred_nonlinear_enhanced_ycbcr = metainfo.get('pred_nonlinear_enhanced_ycbcr', None)
        default_linear_enhanced_ycbcr = metainfo.get('default_linear_enhanced_ycbcr', None)
        default_enhanced_ycbcr = metainfo.get('default_enhanced_ycbcr', None)
        pred_nonlinear_residual_ycbcr = metainfo.get('pred_nonlinear_residual_ycbcr', None)
        loss_tv_linear_enh_xdim = metainfo.get('loss_tv_linear_enh_xdim', None)
        loss_tv_linear_enh_ydim = metainfo.get('loss_tv_linear_enh_ydim', None)
        loss_tv_default_linear_enh_xdim = metainfo.get('loss_tv_default_linear_enh_xdim', None)
        loss_tv_default_linear_enh_ydim = metainfo.get('loss_tv_default_linear_enh_ydim', None)
        loss_tv_nonlinear_y_xdim = metainfo.get('loss_tv_nonlinear_y_xdim', None)
        loss_tv_nonlinear_y_ydim = metainfo.get('loss_tv_nonlinear_y_ydim', None)
        loss_tv_nonlinear_enh_xdim = metainfo.get('loss_tv_nonlinear_enh_xdim', None)
        loss_tv_nonlinear_enh_ydim = metainfo.get('loss_tv_nonlinear_enh_ydim', None)
        loss_tv_default_enh_xdim = metainfo.get('loss_tv_default_enh_xdim', None)
        loss_tv_default_enh_ydim = metainfo.get('loss_tv_default_enh_ydim', None)
        loss_L_spa_map = metainfo.get('loss_L_spa_map', None)
        loss_contrast_preserve_nonlinear_map = metainfo.get('loss_contrast_preserve_nonlinear_map', None)
        loss_L_spa_4D_cosine_linear_local_ccm_map = metainfo.get('loss_L_spa_4D_cosine_linear_local_ccm_map', None)
        loss_L_spa_4D_cosine_linear_global_ccm_map = metainfo.get('loss_L_spa_4D_cosine_linear_global_ccm_map', None)
        loss_L_spa_4D_cosine_nonlinear_map = metainfo.get('loss_L_spa_4D_cosine_nonlinear_map', None)
        hessian_glo_ccm_loss_map = metainfo.get('hessian_glo_ccm_loss_map', None)
        hessian_nonlinear_loss_map = metainfo.get('hessian_nonlinear_loss_map', None)
        patch_loss_map = metainfo.get('patch_loss_map', None)
        
        loss_scale = 10  # 可视化loss的pixel级别可视化的时候，对RGB像素做多大程度scale的放大
        
        # 计算行数
        # local_ccm存在时: 1(图像对比) + 2(12通道) + 1(关键通道叠加) + 3(r_list) = 7行
        # local_ccm不存在时: 1(图像对比) + 3(r_list) = 4行
        has_r_list = r_list is not None and len(r_list) > 0
        row_num = 1
        if has_r_list:
            row_num += 3
        if local_ccm is not None:
            row_num += 2
        if glo_ccm is not None and glo_ccm.shape[-1] > 1:
            row_num += 1
        row = 0
        if linear_enhanced_ccm is not None:
            row_num += 1
        column_num = 16
        
        # 创建figure - 使用可配置的单元格尺寸，总尺寸随行列数自动放大
        fig_width = self.fig_cell_width * column_num
        fig_height = self.fig_cell_height * row_num
        
        import matplotlib
        # matplotlib.use('Agg')  # 使用非GUI后端避免内存限制
        # 使用较低的figure DPI避免Tkinter内存限制，然后在保存时使用高DPI获得清晰图像
        fig_dpi_display = 72  # 显示时的DPI，较低值避免内存问题
        fig = plt.figure(figsize=(fig_width, fig_height), dpi=fig_dpi_display)

        gs = fig.add_gridspec(row_num, column_num, hspace=0.3, wspace=0.25)
        
        img_id = metainfo.get('quality_img_id', metainfo.get('img_id',
                                                             'unknown'))
        title_text = f'Comprehensive Analysis - {img_id}\n'
        info_dict = data_sample.metainfo.get('info_dict', None)
        if info_dict is not None:
            info_text = ''
            for k, v in info_dict.items():
                info_text += f"{k}: "
                for v_k, v_v in v.items():
                    info_text += f"{v_k}: {v_v:.4f}    "
                info_text += "\n"
            title_text += f"{info_text}"
        fig.suptitle(title_text, fontsize=14, y=0.98)
        
        # ========== 第0行：图像对比 ==========
        # Dark Image
        if dark_rgb is not None:
            ax = fig.add_subplot(gs[0, 0])
            ax.imshow(dark_rgb, aspect='auto')
            ax.set_title('Dark (Model Size)', fontsize=10)
            ax.axis('off')
        
        # Normal Image
        if normal_img is not None:
            ax = fig.add_subplot(gs[0, 1])
            normal_vis = normal_img.astype(np.float32) / 255.0 if normal_img.max() > 1 else normal_img
            if dark_rgb is not None:
                normal_vis = cv2.resize(normal_vis, (dark_rgb.shape[1], dark_rgb.shape[0]))
            ax.imshow(normal_vis, aspect='auto')
            ax.set_title('Normal (Reference)', fontsize=10)
            ax.axis('off')
        
        # Default ISP
        if default_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, 2])
            ax.imshow(np.clip(default_enhanced_image, 0, 1), aspect='auto')
            ax.set_title('Default ISP', fontsize=10)
            ax.axis('off')
        
        # Linear Enhanced
        if linear_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, 3])
            ax.imshow(np.clip(linear_enhanced_image, 0, 1), aspect='auto')
            ax.set_title('+ Linear Enhanced', fontsize=10)
            ax.axis('off')
        
        # Linear Residual
        if linear_residual is not None:
            ax = fig.add_subplot(gs[0, 4])
            ax.imshow(np.clip(linear_residual, 0, 1), aspect='auto')
            ax.set_title('Linear Residual', fontsize=10)
            ax.axis('off')
        
        if gray_img is not None:
            ax = fig.add_subplot(gs[0, 5])
            im = ax.imshow(gray_img, cmap='gray', aspect='auto')
            ax.set_title(f'{img_type_for_loss.upper()} Enhanced Gray', fontsize=10)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.axis('off')
        
        # Nonlinear Enhanced
        if nonlinear_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, 6])
            ax.imshow(np.clip(nonlinear_enhanced_image, 0, 1), aspect='auto')
            ax.set_title('+ Nonlinear Enhanced', fontsize=10)
            ax.axis('off')
        
        # Residual
        if nonlinear_residual is not None:
            ax = fig.add_subplot(gs[0, 7])
            ax.imshow(nonlinear_residual, aspect='auto')
            ax.set_title('Nonlinear Residual', fontsize=10)
            ax.axis('off')
        
        if pred_nonlinear_residual_ycbcr is not None:
            ax = fig.add_subplot(gs[0, 8])
            im = ax.imshow(pred_nonlinear_residual_ycbcr[..., 0], cmap='gray', aspect='auto')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title('Pred Nonlinear Residual Y', fontsize=10)
            ax.axis('off')
            
            ax = fig.add_subplot(gs[0, 9])
            im = ax.imshow(pred_nonlinear_residual_ycbcr[..., 1], cmap='gray', aspect='auto')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title('Pred Nonlinear Residual Cb', fontsize=10)
            ax.axis('off')
            
            ax = fig.add_subplot(gs[0, 10])
            im = ax.imshow(pred_nonlinear_residual_ycbcr[..., 2], cmap='gray', aspect='auto')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title('Pred Nonlinear Residual Cr', fontsize=10)
            ax.axis('off')
        
        if linear_enhanced_ccm is not None:
            # ========== 第1行：12个通道 ==========
            colors = ['darkblue', 'blue', 'lightblue', 'white', 'yellow', 'orange', 'red']
            cmap_ch = LinearSegmentedColormap.from_list('custom', colors, N=256)
            
            for i in range(12):
                row = 1 + (i // column_num)
                col = i % column_num
                ax = fig.add_subplot(gs[row, col])
                ch_map = linear_enhanced_ccm[i]
                vmin, vmax = ch_map.min(), ch_map.max()
                # norm_map = (ch_map - vmin) / (vmax - vmin + 1e-8)
                im = ax.imshow(ch_map, cmap=cmap_ch, aspect='auto', vmin=vmin, vmax=vmax)
                ax.set_title(f'Final CCM Ch{i+1}: [{vmin:.3f}, {vmax:.3f}]\nMean: {np.mean(ch_map):.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
                i += 1
            row = 1 + (i // column_num)
            col = i % column_num
            # Overall activation - 使用蓝-透明-红colormap
            ax = fig.add_subplot(gs[row, col+1])
            colors_btr = ['blue', 'lightblue', 'white', 'lightcoral', 'red']
            cmap_btr = LinearSegmentedColormap.from_list('blue_transparent_red', colors_btr, N=256)
            im = ax.imshow(np.mean(linear_enhanced_ccm, axis=0), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Final CCM Mean Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            ax = fig.add_subplot(gs[row, col+2])
            im = ax.imshow(np.max(linear_enhanced_ccm, axis=0), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Final CCM Max Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            ax = fig.add_subplot(gs[row, col+3])
            im = ax.imshow(np.linalg.norm(linear_enhanced_ccm, axis=1), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Final CCM Norm Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        cur_row = row + 1
        if local_ccm is not None:
            # ========== 第2行：12个通道==========
            colors = ['darkblue', 'blue', 'lightblue', 'white', 'yellow', 'orange', 'red']
            cmap_ch = LinearSegmentedColormap.from_list('custom', colors, N=256)
            
            for i in range(12):
                row = cur_row + (i // column_num)
                col = i % column_num
                ax = fig.add_subplot(gs[row, col])
                ch_map = local_ccm[i]
                vmin, vmax = ch_map.min(), ch_map.max()
                # norm_map = (ch_map - vmin) / (vmax - vmin + 1e-8)
                im = ax.imshow(ch_map, cmap=cmap_ch, aspect='auto', vmin=vmin, vmax=vmax)
                ax.set_title(f'Local CCM Ch{i+1}: [{vmin:.3f}, {vmax:.3f}]\nMean: {np.mean(ch_map):.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            i += 1
            row = cur_row + (i // column_num)
            col = i % column_num
            
            if glo_ccm is not None:
                glo_ccm_num = glo_ccm.shape[0]
                ax = fig.add_subplot(gs[row, col])
                ax.axis('off')
                glo_values = glo_ccm.squeeze()  # (12,) or (12, h, w)
                text_content = ""
                if glo_values.ndim == 1:
                    for ch_idx in range(glo_ccm_num):
                        text_content += f"\nCh{ch_idx+1}: {glo_values[ch_idx]:.4f}"
                elif glo_values.ndim == 3:
                    for ch_idx in range(glo_ccm_num):
                        text_content += f"\nCh{ch_idx+1} Mean: {np.mean(glo_values[ch_idx]):.4f}"
                ax.text(0.5, 0.5, text_content, ha='center', va='center', 
                       fontsize=9, family='monospace',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
                ax.set_title('Global CCM Channel Values', fontsize=10)
            
            # Overall activation - 使用蓝-透明-红colormap
            ax = fig.add_subplot(gs[row, col+1])
            colors_btr = ['blue', 'lightblue', 'white', 'lightcoral', 'red']
            cmap_btr = LinearSegmentedColormap.from_list('blue_transparent_red', colors_btr, N=256)
            im = ax.imshow(np.mean(local_ccm, axis=0), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Local CCM Mean Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            ax = fig.add_subplot(gs[row, col+2])
            im = ax.imshow(np.max(local_ccm, axis=0), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Local CCM Max Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            ax = fig.add_subplot(gs[row, col+3])
            im = ax.imshow(np.linalg.norm(local_ccm, axis=1), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Local CCM Norm Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            # ========== Global CCM 3D 可视化 ==========
        if glo_ccm is not None:
            glo_values = glo_ccm.squeeze()
            if glo_values.ndim == 3:
                cur_row_glo = cur_row + 1
                colors_glo = ['darkblue', 'blue', 'lightblue', 'white', 'yellow', 'orange', 'red']
                cmap_glo = LinearSegmentedColormap.from_list('custom_glo', colors_glo, N=256)
                
                for glo_i in range(glo_ccm_num):
                    row_glo = cur_row_glo + (glo_i // column_num)
                    col_glo = glo_i % column_num
                    ax = fig.add_subplot(gs[row_glo, col_glo])
                    ch_map = glo_values[glo_i]
                    vmin, vmax = ch_map.min(), ch_map.max()
                    im = ax.imshow(ch_map, cmap=cmap_glo, aspect='auto', vmin=vmin, vmax=vmax)
                    ax.set_title(f'Global CCM Ch{glo_i+1}: [{vmin:.3f}, {vmax:.3f}]\nMean: {np.mean(ch_map):.3f}', fontsize=9)
                    ax.axis('off')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                
                # Global CCM Overall activation
                glo_i += 2
                row_glo = cur_row_glo + (glo_i // column_num)
                col_glo = glo_i % column_num
                colors_btr = ['blue', 'lightblue', 'white', 'lightcoral', 'red']
                cmap_btr = LinearSegmentedColormap.from_list('blue_transparent_red', colors_btr, N=256)
                
                ax = fig.add_subplot(gs[row_glo, col_glo])
                im = ax.imshow(np.mean(glo_values, axis=0), cmap=cmap_btr, aspect='auto')
                ax.set_title('Overall Global CCM Mean Activation', fontsize=10)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                
                ax = fig.add_subplot(gs[row_glo, col_glo+1])
                im = ax.imshow(np.max(glo_values, axis=0), cmap=cmap_btr, aspect='auto')
                ax.set_title('Overall Global CCM Max Activation', fontsize=10)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                
                ax = fig.add_subplot(gs[row_glo, col_glo+2])
                im = ax.imshow(np.linalg.norm(glo_values, axis=1), cmap=cmap_btr, aspect='auto')
                ax.set_title('Overall Global CCM Norm Activation', fontsize=10)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                
                cur_row = row_glo
        
            row = cur_row

        # ========== 第3行：关键通道叠加和统计==========
        selected_chs = [0]
        cur_row = row + 1
        i = -1
        # for i, ch in enumerate(selected_chs):
        #     ax = fig.add_subplot(gs[cur_row, i])
        #     overlay = dark_rgb.copy()
        #     attn = local_ccm[ch]
        #     attn_norm = (attn - attn.min()) / (attn.max() - attn.min() + 1e-8)
        #     overlay[:, :, 0] = overlay[:, :, 0] * 0.4 + attn_norm * 0.6
        #     ax.imshow(overlay, aspect='auto')
        #     ax.set_title(f'Ch{ch+1} Overlay\nMax: {attn.max():.3f}', fontsize=9)
        #     ax.axis('off')
        
        # 原图（defaultISP）曝光度map
        if default_patch_exposure_map is not None:
            # 计算统一的colorbar范围，方便对比
            vmin_exp = default_patch_exposure_map.min()
            vmax_exp = default_patch_exposure_map.max()
            if patch_exposure_map is not None:
                vmin_exp = min(vmin_exp, patch_exposure_map.min())
                vmax_exp = max(vmax_exp, patch_exposure_map.max())
            
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(default_patch_exposure_map, cmap='viridis', aspect='auto', vmin=vmin_exp, vmax=vmax_exp)
            mean_exp = default_patch_exposure_map.mean()
            ax.set_title(f'Default Exposure Map\nMean: {mean_exp:.3f}', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # 增强后曝光度map
        if patch_exposure_map is not None:
            # 如果有default map，使用相同的colorbar范围
            vmin_exp = patch_exposure_map.min()
            vmax_exp = patch_exposure_map.max()
            if default_patch_exposure_map is not None:
                vmin_exp = min(vmin_exp, default_patch_exposure_map.min())
                vmax_exp = max(vmax_exp, default_patch_exposure_map.max())
            
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(patch_exposure_map, cmap='viridis', aspect='auto', vmin=vmin_exp, vmax=vmax_exp)
            mean_exp = patch_exposure_map.mean()
            ax.set_title(f'Enhanced Exposure Map\nMean: {mean_exp:.3f}', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
            # 分布图对比（两者在同一张图上）
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            pos = ax.get_position()
            shrink = 0.75
            ax.set_position([
                pos.x0 + pos.width*(1-shrink)/2,
                pos.y0 + pos.height*(1-shrink)/2,
                pos.width*shrink,
                pos.height*shrink
            ])
            colors_dist = plt.cm.tab10(np.linspace(0, 1, 12))
            if default_patch_exposure_map is not None:
                # 确保两个直方图使用相同的 bins
                bin_edges = np.linspace(min(patch_exposure_map.min(), default_patch_exposure_map.min()), 
                                        max(patch_exposure_map.max(), default_patch_exposure_map.max()), 
                                        26)  # 设置25个bins, 实际上会生成25个区间
                
                ax.hist(default_patch_exposure_map.flatten(), bins=bin_edges, alpha=0.5, 
                    label='Default', color=colors_dist[4], density=False)
            ax.hist(patch_exposure_map.flatten(), bins=bin_edges, alpha=0.5, 
                label='Enhanced', color=colors_dist[0], density=False)
            ax.legend(fontsize=7, loc='upper right')
            ax.set_title('Exposure Distribution', fontsize=9)
        
        if patch_loss_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(patch_loss_map[0, :25, :38], cmap='viridis', aspect='auto')
            ax.set_title(f'Patch Exposure Loss Map, mean: {patch_loss_map[0, :25, :38].mean():.3f}', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        if loss_L_spa_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_L_spa_map * 1e6, cmap='viridis', aspect='auto',
                            vmin=0, vmax=1)
            ax.set_title('L_spa Loss Map * 1e6', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        if loss_contrast_preserve_nonlinear_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_contrast_preserve_nonlinear_map * 1e6, cmap='viridis', aspect='auto',
                            vmin=0, vmax=1)
            ax.set_title('Contrast Preserve Loss Map * 1e6', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        if chrom_linear_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(chrom_linear_map, cmap='viridis', aspect='auto', vmin=0, vmax=1)
            ax.set_title('Chromaticity Linear Map', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            # 分布图（无colorbar）
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            # 调整位置和大小，直方图稍微小一些
            pos = ax.get_position()
            shrink = 0.75
            ax.set_position([
                pos.x0 + pos.width*(1-shrink)/2,
                pos.y0 + pos.height*(1-shrink)/2,
                pos.width*shrink,
                pos.height*shrink
            ])
            colors_dist = plt.cm.tab10(np.linspace(0, 1, 12))
            ax.hist(chrom_linear_map.flatten(), bins=25, alpha=0.6, 
                label='Chromaticity Linear', color=colors_dist[0], density=False)
            ax.set_title('Chromaticity Linear Distribution', fontsize=9)
            
        if chrom_nonlinear_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(chrom_nonlinear_map, cmap='viridis', aspect='auto', vmin=0, vmax=1)
            ax.set_title('Chromaticity Nonlinear Map', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            # 分布图（无colorbar）
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            # 调整位置和大小，直方图稍微小一些
            pos = ax.get_position()
            shrink = 0.75
            ax.set_position([
                pos.x0 + pos.width*(1-shrink)/2,
                pos.y0 + pos.height*(1-shrink)/2,
                pos.width*shrink,
                pos.height*shrink
            ])
            colors_dist = plt.cm.tab10(np.linspace(0, 1, 12))
            ax.hist(chrom_nonlinear_map.flatten(), bins=25, alpha=0.6, 
                label='Chromaticity Nonlinear', color=colors_dist[0], density=False)
            ax.set_title('Chromaticity Nonlinear Distribution', fontsize=9)
        
        if loss_tv_nonlinear_y_xdim is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_tv_nonlinear_y_xdim, cmap='viridis', aspect='auto')
            ax.set_title(f'Loss TV Nonlinear (Res) Y Xdim\nMin: {loss_tv_nonlinear_y_xdim.min():.3f} Max: {loss_tv_nonlinear_y_xdim.max():.3f}', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_tv_nonlinear_y_ydim, cmap='viridis', aspect='auto')
            ax.set_title(f'Loss TV Nonlinear (Res) Y Ydim\nMin: {loss_tv_nonlinear_y_ydim.min():.3f} Max: {loss_tv_nonlinear_y_ydim.max():.3f}', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        if hessian_glo_ccm_loss_map is not None:
            i += 1
            for j in range(0, min(column_num-i, glo_ccm_num)):
                ax = fig.add_subplot(gs[cur_row, i+j])
                im = ax.imshow(hessian_glo_ccm_loss_map[j, :393, :593], vmin=0, vmax=1, aspect='auto')
                ax.set_title(f'Hessian Glo CCM Loss Map Ch{j+1}\nmean: {hessian_glo_ccm_loss_map[j, :393, :593].mean():.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # # 分布图（无colorbar）
        # ax = fig.add_subplot(gs[row+1, 4])
        # colors_dist = plt.cm.tab10(np.linspace(0, 1, 12))
        # for i in range(12):
        #     ax.hist(local_ccm[i].flatten(), bins=25, alpha=0.6, 
        #            label=f'Ch{i+1}', color=colors_dist[i], density=True)
        # ax.set_title('Linear Module Distribution', fontsize=9)
        # ax.set_xlabel('Value')
        # ax.set_ylabel('Density')
        # ax.legend(fontsize=5, ncol=2, bbox_to_anchor=(1.05, 1), loc='upper left')
        # ax.grid(True, alpha=0.3)
        
        # # 箱线图（无colorbar）
        # ax = fig.add_subplot(gs[row+1, 6:8])
        # ch_data = [local_ccm[i].flatten() for i in range(12)]
        # bp = ax.boxplot(ch_data, labels=[f'{i+1}' for i in range(12)], 
        #                patch_artist=True, showmeans=True)
        # colors_box = plt.cm.Set3(np.linspace(0, 1, 12))
        # for patch, color in zip(bp['boxes'], colors_box):
        #     patch.set_facecolor(color)
        #     patch.set_alpha(0.7)
        # ax.set_title('Channel Distribution (Boxplot)', fontsize=9)
        # ax.set_xlabel('Channel')
        # ax.set_ylabel('Value')
        # ax.grid(True, alpha=0.3)
        
        cur_row = cur_row+1
        # ========== 非线性权重可视化（有colorbar）==========
        if r_list is not None and len(r_list) > 0:
            rgb_names = ['R', 'G', 'B']
            # start_row = 1
            # if local_ccm is not None:
            #     start_row += 3
            # if linear_enhanced_ccm is not None:
            #     start_row += 2
            for j in range(min(len(r_list), 3)):
                r = r_list[j]  # [C, H, W]
                if r.shape[0] == 1:
                    tmp_min, tmp_max = 0, 5.0
                else:
                    tmp_min, tmp_max = 0, 1
                for i in range(min(r.shape[0], column_num)):
                    ax = fig.add_subplot(gs[cur_row + j, i])
                    im = ax.imshow(r[i], vmin=tmp_min, vmax=tmp_max, aspect='auto')
                    ax.set_title(f'Nonlinear {rgb_names[j]} W{i+1}\nMin: {r[i].min():.3f} Max: {r[i].max():.3f}', fontsize=9)
                    ax.axis('off')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
                if hessian_nonlinear_loss_map is not None and r.shape[0] == 1:
                    i += 1
                    ax = fig.add_subplot(gs[cur_row + j, i])
                    im = ax.imshow(hessian_nonlinear_loss_map[i, :393, :593], aspect='auto', vmin=0, vmax=1)
                    ax.set_title(f'Hessian Nonlinear Loss Map\nmean: {hessian_nonlinear_loss_map[i].mean():.3f}', fontsize=9)
                    ax.axis('off')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        if loss_L_spa_4D_cosine_linear_local_ccm_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_L_spa_4D_cosine_linear_local_ccm_map[:99, :149], cmap='viridis', aspect='auto')
            ax.set_title(f'L_spa_4D_cosine Loss Map Linear Local CCM Y Channel\nmean: {loss_L_spa_4D_cosine_linear_local_ccm_map[:99, :149].mean():.3f}', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if loss_L_spa_4D_cosine_linear_global_ccm_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_L_spa_4D_cosine_linear_global_ccm_map[:99, :149], cmap='viridis', aspect='auto')
            ax.set_title(f'L_spa_4D_cosine Loss Map Linear Global CCM Y Channel\nmean: {loss_L_spa_4D_cosine_linear_global_ccm_map[:99, :149].mean():.3f}', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if loss_L_spa_4D_cosine_nonlinear_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_L_spa_4D_cosine_nonlinear_map[:99, :149], cmap='viridis', aspect='auto')
            ax.set_title(f'L_spa_4D_cosine Loss Map Nonlinear Y Channel\nmean: {loss_L_spa_4D_cosine_nonlinear_map[:99, :149].mean():.3f}', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        if loss_tv_nonlinear_enh_xdim is not None:
            for i in range(0, 3):
                tmp_row = cur_row + i
                # 线性层 tv loss xdim
                # pred ISP  xdim
                ax = fig.add_subplot(gs[tmp_row, 10])
                im = ax.imshow(loss_tv_linear_enh_xdim[..., i], cmap='gray_r', aspect='auto')
                ax.set_title(f'Loss TV Linear RGB Xdim\nMin: {loss_tv_linear_enh_xdim.min():.3f} Max: {loss_tv_linear_enh_xdim.max():.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                # default ISP  xdim
                ax = fig.add_subplot(gs[tmp_row, 11])
                im = ax.imshow(loss_tv_default_linear_enh_xdim[..., i], cmap='gray_r', aspect='auto')
                ax.set_title(f'Loss TV Default Linear RGB Xdim\nMin: {loss_tv_default_linear_enh_xdim.min():.3f} Max: {loss_tv_default_linear_enh_xdim.max():.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                # residual, pred - default  xdim
                ax = fig.add_subplot(gs[tmp_row, 12])
                diff = loss_tv_linear_enh_xdim[..., i] - loss_tv_default_linear_enh_xdim[..., i]
                abs_max = np.max(np.abs(diff))
                norm = TwoSlopeNorm(vcenter=0, vmin=-abs_max, vmax=abs_max)
                # im = ax.imshow(diff, cmap='gray_r', aspect='auto')
                im = ax.imshow(10*diff, cmap=cmap_ch, aspect='auto', norm=norm)
                ax.set_title(f'Loss TV Residual RGB Xdim, pred - default\nMin: {(loss_tv_nonlinear_enh_xdim - loss_tv_default_enh_xdim).min():.3f} Max: {(loss_tv_nonlinear_enh_xdim - loss_tv_default_enh_xdim).max():.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                # 非线型层 tv loss
                # # pred ISP  xdim
                # ax = fig.add_subplot(gs[tmp_row, 10])
                # im = ax.imshow(loss_tv_nonlinear_enh_xdim[..., i], cmap='gray_r', aspect='auto')
                # ax.set_title(f'Loss TV Nonlinear RGB Xdim\nMin: {loss_tv_nonlinear_enh_xdim.min():.3f} Max: {loss_tv_nonlinear_enh_xdim.max():.3f}', fontsize=9)
                # ax.axis('off')
                # plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                # # default ISP  xdim
                # ax = fig.add_subplot(gs[tmp_row, 11])
                # im = ax.imshow(loss_tv_default_enh_xdim[..., i], cmap='gray_r', aspect='auto')
                # ax.set_title(f'Loss TV Default RGB Xdim\nMin: {loss_tv_default_enh_xdim.min():.3f} Max: {loss_tv_default_enh_xdim.max():.3f}', fontsize=9)
                # ax.axis('off')
                # plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                # # residual, pred - default  xdim
                # ax = fig.add_subplot(gs[tmp_row, 12])
                # diff = loss_tv_nonlinear_enh_xdim[..., i] - loss_tv_default_enh_xdim[..., i]
                # abs_max = np.max(np.abs(diff))
                # norm = TwoSlopeNorm(vcenter=0, vmin=-abs_max, vmax=abs_max)
                # # im = ax.imshow(diff, cmap='gray_r', aspect='auto')
                # im = ax.imshow(10*diff, cmap=cmap_ch, aspect='auto', norm=norm)
                # ax.set_title(f'Loss TV Residual RGB Xdim, pred - default\nMin: {(loss_tv_nonlinear_enh_xdim - loss_tv_default_enh_xdim).min():.3f} Max: {(loss_tv_nonlinear_enh_xdim - loss_tv_default_enh_xdim).max():.3f}', fontsize=9)
                # ax.axis('off')
                # plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                # pred ISP  ydim
                ax = fig.add_subplot(gs[tmp_row, 13])
                im = ax.imshow(loss_tv_nonlinear_enh_ydim[..., i], cmap='gray_r', aspect='auto')
                ax.set_title(f'Loss TV Nonlinear RGB Ydim\nMin: {loss_tv_nonlinear_enh_ydim.min():.3f} Max: {loss_tv_nonlinear_enh_ydim.max():.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
                # default ISP  ydim
                ax = fig.add_subplot(gs[tmp_row, 14])
                im = ax.imshow(loss_tv_default_enh_ydim[..., i], cmap='gray_r', aspect='auto')
                ax.set_title(f'Loss TV Default Nonlinear RGB Ydim\nMin: {loss_tv_default_enh_ydim.min():.3f} Max: {loss_tv_default_enh_ydim.max():.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            
                # residual, pred - default  ydim
                ax = fig.add_subplot(gs[tmp_row, 15])
                diff = loss_tv_nonlinear_enh_ydim[..., i] - loss_tv_default_enh_ydim[..., i]
                abs_max = np.max(np.abs(diff))
                norm = TwoSlopeNorm(vcenter=0, vmin=-abs_max, vmax=abs_max)
                im = ax.imshow(10*diff, cmap=cmap_ch, aspect='auto', norm=norm)
                ax.set_title(f'Loss TV Residual Nonlinear RGB Ydim, pred - default\nMin: {diff.min():.3f} Max: {diff.max():.3f}', fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        # # 可视化defaultISP和增强后图片的ycbcr三通道，暂时不用
        # if default_linear_enhanced_ycbcr is not None:
        #     ax = fig.add_subplot(gs[5, 9])
        #     im = ax.imshow(np.clip(default_linear_enhanced_ycbcr[..., 0], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Default Linear Enhanced Y', fontsize=10)
        #     ax.axis('off')
        #     ax = fig.add_subplot(gs[5, 10])
        #     im = ax.imshow(np.clip(default_linear_enhanced_ycbcr[..., 1], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Default Linear Enhanced Cb', fontsize=10)
        #     ax.axis('off')
        #     ax = fig.add_subplot(gs[5, 11])
        #     im = ax.imshow(np.clip(default_linear_enhanced_ycbcr[..., 2], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Default Linear Enhanced Cr', fontsize=10)
        #     ax.axis('off')
        # if default_enhanced_ycbcr is not None:
        #     ax = fig.add_subplot(gs[5, 12])
        #     im = ax.imshow(np.clip(default_enhanced_ycbcr[..., 0], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Default Enhanced Y', fontsize=10)
        #     ax.axis('off')
        #     ax = fig.add_subplot(gs[5, 13])
        #     im = ax.imshow(np.clip(default_enhanced_ycbcr[..., 1], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Default Enhanced Cb', fontsize=10)
        #     ax.axis('off')
        #     ax = fig.add_subplot(gs[5, 14])
        #     im = ax.imshow(np.clip(default_enhanced_ycbcr[..., 2], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Default Enhanced Cr', fontsize=10)
        #     ax.axis('off')
        # if pred_linear_enhanced_ycbcr is not None:
        #     ax = fig.add_subplot(gs[6, 9])
        #     im = ax.imshow(np.clip(pred_linear_enhanced_ycbcr[..., 0], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Pred Linear Enhanced Y', fontsize=10)
        #     ax.axis('off')
        #     ax = fig.add_subplot(gs[6, 10])
        #     im = ax.imshow(np.clip(pred_linear_enhanced_ycbcr[..., 1], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Pred Linear Enhanced Cb', fontsize=10)
        #     ax.axis('off')
        #     ax = fig.add_subplot(gs[6, 11])
        #     im = ax.imshow(np.clip(pred_linear_enhanced_ycbcr[..., 2], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Pred Linear Enhanced Cr', fontsize=10)
        #     ax.axis('off')
        # if pred_nonlinear_enhanced_ycbcr is not None:
        #     ax = fig.add_subplot(gs[6, 12])
        #     im = ax.imshow(np.clip(pred_nonlinear_enhanced_ycbcr[..., 0], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Pred Nonlinear Enhanced Y', fontsize=10)
        #     ax.axis('off')
        #     ax = fig.add_subplot(gs[6, 13])
        #     im = ax.imshow(np.clip(pred_nonlinear_enhanced_ycbcr[..., 1], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Pred Nonlinear Enhanced Cb', fontsize=10)
        #     ax.axis('off')
        #     ax = fig.add_subplot(gs[6, 14])
        #     im = ax.imshow(np.clip(pred_nonlinear_enhanced_ycbcr[..., 2], 0, 1), vmin=0, vmax=1,
        #                    aspect='auto')
        #     plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        #     ax.set_title('Pred Nonlinear Enhanced Cr', fontsize=10)
        #     ax.axis('off')
        
        # 转换figure为numpy数组
        fig.tight_layout()
        fig.canvas.draw()
        
        # 获取图像数据 - 使用可配置的DPI保存，DPI越高图片越清晰
        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        img_arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
        buf.close()
        plt.close(fig)
        
        # 解码为图像
        analysis_img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        analysis_img = cv2.cvtColor(analysis_img, cv2.COLOR_BGR2RGB)
        
        # 如果指定了目标宽度，调整大小
        if target_width is not None and analysis_img.shape[1] != target_width:
            scale = target_width / analysis_img.shape[1]
            new_h = int(analysis_img.shape[0] * scale)
            analysis_img = cv2.resize(analysis_img, (target_width, new_h))
        
        return analysis_img

    def after_val_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                       outputs: Sequence[DetDataSample]) -> None:
        """Run after every ``self.interval`` validation iterations.

        Args:
            runner (:obj:`Runner`): The runner of the validation process.
            batch_idx (int): The index of the current batch in the val loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`DetDataSample`]]): A batch of data samples
                that contain annotations and predictions.
        """
        if self.draw is False:
            return

        # There is no guarantee that the same batch of images
        # is visualized for each evaluation.
        total_curr_iter = runner.iter + batch_idx

        # Visualize only the first data
        img_path = outputs[0].img_path
        img = _load_image_from_path(img_path, backend_args=self.backend_args)

        if total_curr_iter % self.interval == 0:
            self._visualizer.add_datasample(
                osp.basename(img_path) if self.show else 'val_img',
                img,
                data_sample=outputs[0],
                show=self.show,
                wait_time=self.wait_time,
                pred_score_thr=self.score_thr,
                step=total_curr_iter)

    def after_test_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                        outputs: Sequence[DetDataSample]) -> None:
        """Run after every testing iterations.

        Args:
            runner (:obj:`Runner`): The runner of the testing process.
            batch_idx (int): The index of the current batch in the val loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`DetDataSample`]): A batch of data samples
                that contain annotations and predictions.
        """
        vis_detail = False
        # vis_detail = True
        
        if self.draw is False:
            return

        if self.test_out_dir is not None:
            if self._resolved_test_out_dir is None:
                self._resolved_test_out_dir = osp.join(
                    runner.work_dir, runner.timestamp, self.test_out_dir)
            mkdir_or_exist(self._resolved_test_out_dir)

        for data_sample in outputs:
            self._test_index += 1

            if self.save_only_matched:
                matched, _ = is_detection_sample_matched(
                    data_sample,
                    iou_thr=self.match_iou_thr,
                    score_thr=self.score_thr if self.match_score_thr is None
                    else self.match_score_thr,
                    class_aware=self.match_class_aware,
                    one_to_one=self.match_one_to_one,
                    allow_empty_gt=self.match_allow_empty_gt,
                    allow_extra_preds=self.match_allow_extra_preds,
                    gt_bbox_source=self.gt_bbox_source)
                if not matched:
                    continue
                self._matched_img_ids.append(_extract_img_id(data_sample))

            img_path = data_sample.img_path
            # print(img_path)
            # img_path = img_path.replace('dark', 'dark_raw_adapter')
            # print(osp.basename(img_path))
            
            # 获取增强图片和指标信息
            psnr_value = data_sample.metainfo.get('psnr', None)
            ssim_value = data_sample.metainfo.get('ssim', None)
            lpips_value = data_sample.metainfo.get('lpips', None)
            niqe_value = data_sample.metainfo.get('niqe', None)
            brisque_value = data_sample.metainfo.get('brisque', None)
            pred_enh_noise_level = data_sample.metainfo.get('pred_enh_noise_level', None)

            out_file = None
            if self._resolved_test_out_dir is not None:
                out_file = get_output_filename(img_path)
                out_file = osp.join(self._resolved_test_out_dir, out_file)

            if self.single_image_source is not None:
                single_img = self._create_single_image_visualization(
                    data_sample)
                if single_img is not None:
                    if self.show:
                        plt.imshow(single_img)
                        plt.show(block=False)
                        plt.pause(self.wait_time)
                    if out_file is not None:
                        img_bgr = cv2.cvtColor(single_img, cv2.COLOR_RGB2BGR)
                        mmcv.imwrite(img_bgr, out_file)
                    continue
                if not getattr(self, '_missing_single_image_source_warned',
                               False):
                    warnings.warn(
                        f'Could not find single_image_source '
                        f'{self.single_image_source!r} in data sample '
                        'metainfo. This sample will be skipped instead of '
                        'falling back to the input image.')
                    self._missing_single_image_source_warned = True
                continue

            if not self._has_multi_panel_sources(data_sample):
                compare_img = None
                if (self.compare_dark_enhanced or self.dark_image_root
                        or self.enhanced_image_root):
                    compare_img = self._create_dark_enhanced_comparison(
                        data_sample)

                if compare_img is not None:
                    if self.show:
                        plt.imshow(compare_img)
                        plt.show(block=False)
                        plt.pause(self.wait_time)
                    if out_file is not None:
                        img_bgr = cv2.cvtColor(compare_img, cv2.COLOR_RGB2BGR)
                        mmcv.imwrite(img_bgr, out_file)
                    continue

                img = _load_image_from_path(
                    img_path, backend_args=self.backend_args)
                self._visualizer.add_datasample(
                    osp.basename(img_path) if self.show else 'test_img',
                    img,
                    data_sample=data_sample,
                    show=self.show,
                    wait_time=self.wait_time,
                    pred_score_thr=self.score_thr,
                    out_file=out_file,
                    step=self._test_index)
                continue

            analysis_img = second_row_img = third_row_img = defaultISP_ycbcr_img \
                = pred_nonlienar_residual_img = pred_nonlienar_img = residual_img = \
                    denoised_residual_img = None

            # 创建多面板可视化图片（检测结果带bbox）
            det_img = self._create_multi_panel_visualization(
                data_sample,
                psnr_value,
                ssim_value,
                lpips_value,
                niqe_value,
                brisque_value,
                pred_enh_noise_level
            )

            # 是否可视化详细分析图
            if vis_detail:
                # 先检查是否有综合分析数据，如果有，以它为基准确定目标宽度
                analysis_img = self._create_comprehensive_analysis_figure(
                    data_sample, 
                    target_width=None  # 不指定目标宽度，让它按照配置的尺寸生成
                )
                # 如果有综合分析图，以它的宽度为基准
                target_width = analysis_img.shape[1] if analysis_img is not None else det_img.shape[1]
            else:
                # 如果没有详细分析图，以顶部图片为基准
                target_width = det_img.shape[1]
            
            if det_img.shape[1] != target_width:
                scale = target_width / det_img.shape[1]
                new_h = int(det_img.shape[0] * scale)
                det_img = cv2.resize(det_img, (target_width, new_h))
            
            # 创建中间一行大图，对齐到目标宽度
            # second_row_img = self._create_second_row_visualization(
            #     data_sample,
            #     target_width=target_width
            # )
            
            # residual_img = self.residual_vis(
            #     data_sample,
            #     target_width=target_width
            # )
            
            # denoised_residual_img = self.denoise_residual_vis(
            #     data_sample,
            #     target_width=target_width
            # )
            
            # 创建中间一行大图（用于显示暗像素和亮度分布），对齐到目标宽度
            # third_row_img = self._create_third_row_visualization(
            #     data_sample,
            #     target_width=target_width
            # )

            # # 可视化defaultISP的rgb图片、ycbcr三通道
            # defaultISP_ycbcr_img = self.defaultISP_ycbcr_vis(
            #     data_sample,
            #     target_width=target_width
            # )
            
            # # 可视化pred的非线性残差rgb, ycbcr三通道
            # pred_nonlienar_residual_img = self.pred_nonlienar_residual_vis(
            #     data_sample,
            #     target_width=target_width
            # )
            
            # # 可视化pred的非线性rgb, ycbcr三通道
            # pred_nonlienar_img = self.pred_nonlienar_vis(
            #     data_sample,
            #     target_width=target_width
            # )
            
            # 按照顺序拼接：上面3个大图 -> 中间新加的1行大图 -> 下面的分析小图
            img_parts = [det_img]
            if second_row_img is not None:
                img_parts.append(second_row_img)
            if third_row_img is not None:
                img_parts.append(third_row_img)
            if residual_img is not None:
                img_parts.append(residual_img)
            if denoised_residual_img is not None:
                img_parts.append(denoised_residual_img)
            if defaultISP_ycbcr_img is not None:
                img_parts.append(defaultISP_ycbcr_img)
            if pred_nonlienar_residual_img is not None:
                img_parts.append(pred_nonlienar_residual_img)
            if pred_nonlienar_img is not None:
                img_parts.append(pred_nonlienar_img)
            if analysis_img is not None:
                img_parts.append(analysis_img)
            
            img = np.vstack(img_parts)
            
            if self.show:
                plt.imshow(img)
                plt.show(block=False)
                plt.pause(self.wait_time)
            if out_file is not None:
                # img是RGB格式，mmcv.imwrite默认期望BGR格式，需要转换
                img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
                mmcv.imwrite(img_bgr, out_file)

            # self._visualizer.add_datasample(
            #     osp.basename(img_path) if self.show else 'test_img',
            #     img,
            #     data_sample=data_sample,
            #     show=self.show,
            #     wait_time=self.wait_time,
            #     pred_score_thr=self.score_thr,
            #     out_file=out_file,
            #     step=self._test_index)


@HOOKS.register_module()
class TrackVisualizationHook(Hook):
    """Tracking Visualization Hook. Used to visualize validation and testing
    process prediction results.

    In the testing phase:

    1. If ``show`` is True, it means that only the prediction results are
        visualized without storing data, so ``vis_backends`` needs to
        be excluded.
    2. If ``test_out_dir`` is specified, it means that the prediction results
        need to be saved to ``test_out_dir``. In order to avoid vis_backends
        also storing data, so ``vis_backends`` needs to be excluded.
    3. ``vis_backends`` takes effect if the user does not specify ``show``
        and `test_out_dir``. You can set ``vis_backends`` to WandbVisBackend or
        TensorboardVisBackend to store the prediction result in Wandb or
        Tensorboard.

    Args:
        draw (bool): whether to draw prediction results. If it is False,
            it means that no drawing will be done. Defaults to False.
        frame_interval (int): The interval of visualization. Defaults to 30.
        score_thr (float): The threshold to visualize the bboxes
            and masks. Defaults to 0.3.
        show (bool): Whether to display the drawn image. Default to False.
        wait_time (float): The interval of show (s). Defaults to 0.
        test_out_dir (str, optional): directory where painted images
            will be saved in testing process.
        backend_args (dict): Arguments to instantiate a file client.
            Defaults to ``None``.
    """

    def __init__(self,
                 draw: bool = False,
                 frame_interval: int = 30,
                 score_thr: float = 0.3,
                 show: bool = False,
                 wait_time: float = 0.,
                 test_out_dir: Optional[str] = None,
                 backend_args: dict = None) -> None:
        self._visualizer: Visualizer = Visualizer.get_current_instance()
        self.frame_interval = frame_interval
        self.score_thr = score_thr
        self.show = show
        if self.show:
            # No need to think about vis backends.
            self._visualizer._vis_backends = {}
            warnings.warn('The show is True, it means that only '
                          'the prediction results are visualized '
                          'without storing data, so vis_backends '
                          'needs to be excluded.')

        self.wait_time = wait_time
        self.backend_args = backend_args
        self.draw = draw
        self.test_out_dir = test_out_dir
        self.image_idx = 0

    def after_val_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                       outputs: Sequence[TrackDataSample]) -> None:
        """Run after every ``self.interval`` validation iteration.

        Args:
            runner (:obj:`Runner`): The runner of the validation process.
            batch_idx (int): The index of the current batch in the val loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`TrackDataSample`]): Outputs from model.
        """
        if self.draw is False:
            return

        assert len(outputs) == 1, \
            'only batch_size=1 is supported while validating.'

        sampler = runner.val_dataloader.sampler
        if isinstance(sampler, TrackImgSampler):
            if self.every_n_inner_iters(batch_idx, self.frame_interval):
                total_curr_iter = runner.iter + batch_idx
                track_data_sample = outputs[0]
                self.visualize_single_image(track_data_sample[0],
                                            total_curr_iter)
        else:
            # video visualization DefaultSampler
            if self.every_n_inner_iters(batch_idx, 1):
                track_data_sample = outputs[0]
                video_length = len(track_data_sample)

                for frame_id in range(video_length):
                    if frame_id % self.frame_interval == 0:
                        total_curr_iter = runner.iter + self.image_idx + \
                                          frame_id
                        img_data_sample = track_data_sample[frame_id]
                        self.visualize_single_image(img_data_sample,
                                                    total_curr_iter)
                self.image_idx = self.image_idx + video_length

    def after_test_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                        outputs: Sequence[TrackDataSample]) -> None:
        """Run after every testing iteration.

        Args:
            runner (:obj:`Runner`): The runner of the testing process.
            batch_idx (int): The index of the current batch in the test loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`TrackDataSample`]): Outputs from model.
        """
        if self.draw is False:
            return

        assert len(outputs) == 1, \
            'only batch_size=1 is supported while testing.'

        if self.test_out_dir is not None:
            self.test_out_dir = osp.join(runner.work_dir, runner.timestamp,
                                         self.test_out_dir)
            mkdir_or_exist(self.test_out_dir)

        sampler = runner.test_dataloader.sampler
        if isinstance(sampler, TrackImgSampler):
            if self.every_n_inner_iters(batch_idx, self.frame_interval):
                track_data_sample = outputs[0]
                self.visualize_single_image(track_data_sample[0], batch_idx)
        else:
            # video visualization DefaultSampler
            if self.every_n_inner_iters(batch_idx, 1):
                track_data_sample = outputs[0]
                video_length = len(track_data_sample)

                for frame_id in range(video_length):
                    if frame_id % self.frame_interval == 0:
                        img_data_sample = track_data_sample[frame_id]
                        self.visualize_single_image(img_data_sample,
                                                    self.image_idx + frame_id)
                self.image_idx = self.image_idx + video_length

    def visualize_single_image(self, img_data_sample: DetDataSample,
                               step: int) -> None:
        """
        Args:
            img_data_sample (DetDataSample): single image output.
            step (int): The index of the current image.
        """
        img_path = img_data_sample.img_path
        
        # Handle .npz files differently from regular image files
        if img_path.endswith('.npz'):
            img = process_raw_image_for_visualization(img_path)
        else:
            # Regular image file processing
            img_bytes = get(img_path, backend_args=self.backend_args)
            img = mmcv.imfrombytes(img_bytes, channel_order='rgb')

        out_file = None
        if self.test_out_dir is not None:
            video_name = img_path.split('/')[-3]
            mkdir_or_exist(osp.join(self.test_out_dir, video_name))
            out_file = osp.join(self.test_out_dir, video_name,
                                get_output_filename(img_path))

        self._visualizer.add_datasample(
            osp.basename(img_path) if self.show else 'test_img',
            img,
            data_sample=img_data_sample,
            show=self.show,
            wait_time=self.wait_time,
            pred_score_thr=self.score_thr,
            out_file=out_file,
            step=step)


def draw_all_character(visualizer, characters, w):
    start_index = 2
    y_index = 5
    for char in characters:
        if isinstance(char, str):
            visualizer.draw_texts(
                str(char),
                positions=np.array([start_index, y_index]),
                colors=(0, 0, 0),
                font_families='monospace')
            start_index += len(char) * 8
        else:
            visualizer.draw_texts(
                str(char[0]),
                positions=np.array([start_index, y_index]),
                colors=char[1],
                font_families='monospace')
            start_index += len(char[0]) * 8

        if start_index > w - 10:
            start_index = 2
            y_index += 15

    drawn_text = visualizer.get_image()
    return drawn_text


@HOOKS.register_module()
class GroundingVisualizationHook(DetVisualizationHook):

    def after_test_iter(self, runner: Runner, batch_idx: int, data_batch: dict,
                        outputs: Sequence[DetDataSample]) -> None:
        """Run after every testing iterations.

        Args:
            runner (:obj:`Runner`): The runner of the testing process.
            batch_idx (int): The index of the current batch in the val loop.
            data_batch (dict): Data from dataloader.
            outputs (Sequence[:obj:`DetDataSample`]): A batch of data samples
                that contain annotations and predictions.
        """
        if self.draw is False:
            return

        if self.test_out_dir is not None:
            self.test_out_dir = osp.join(runner.work_dir, runner.timestamp,
                                         self.test_out_dir)
            mkdir_or_exist(self.test_out_dir)

        for data_sample in outputs:
            data_sample = data_sample.cpu()

            self._test_index += 1

            img_path = data_sample.img_path
            
            # Handle .npz files differently from regular image files
            if img_path.endswith('.npz'):
                img = process_raw_image_for_visualization(img_path)
            else:
                # Regular image file processing
                img_bytes = get(img_path, backend_args=self.backend_args)
                img = mmcv.imfrombytes(img_bytes, channel_order='rgb')

            out_file = None
            if self.test_out_dir is not None:
                out_file = get_output_filename(img_path)
                out_file = osp.join(self.test_out_dir, out_file)

            text = data_sample.text
            if isinstance(text, str):  # VG
                gt_instances = data_sample.gt_instances
                tokens_positive = data_sample.tokens_positive
                if 'phrase_ids' in data_sample:
                    # flickr30k
                    gt_labels = data_sample.phrase_ids
                else:
                    gt_labels = gt_instances.labels
                gt_bboxes = gt_instances.get('bboxes', None)
                if gt_bboxes is not None and isinstance(gt_bboxes, BaseBoxes):
                    gt_instances.bboxes = gt_bboxes.tensor
                print(gt_labels, tokens_positive, gt_bboxes, img_path)
                pred_instances = data_sample.pred_instances
                pred_instances = pred_instances[
                    pred_instances.scores > self.score_thr]
                pred_labels = pred_instances.labels
                pred_bboxes = pred_instances.bboxes
                pred_scores = pred_instances.scores

                max_label = 0
                if len(gt_labels) > 0:
                    max_label = max(gt_labels)
                if len(pred_labels) > 0:
                    max_label = max(max(pred_labels), max_label)

                max_label = int(max(max_label, 0))
                palette = np.random.randint(0, 256, size=(max_label + 1, 3))
                bbox_palette = [tuple(c) for c in palette]
                # bbox_palette = get_palette('random', max_label + 1)
                if len(gt_labels) >= len(pred_labels):
                    colors = [bbox_palette[label] for label in gt_labels]
                else:
                    colors = [bbox_palette[label] for label in pred_labels]

                self._visualizer.set_image(img)

                for label, bbox, color in zip(gt_labels, gt_bboxes, colors):
                    self._visualizer.draw_bboxes(
                        bbox, edge_colors=color, face_colors=color, alpha=0.3)
                    self._visualizer.draw_bboxes(
                        bbox, edge_colors=color, alpha=1)

                drawn_img = self._visualizer.get_image()

                new_image = np.ones(
                    (100, img.shape[1], 3), dtype=np.uint8) * 255
                self._visualizer.set_image(new_image)

                if tokens_positive == -1:  # REC
                    gt_tokens_positive = [[]]
                else:  # Phrase Grounding
                    gt_tokens_positive = [
                        tokens_positive[label] for label in gt_labels
                    ]
                split_by_character = [char for char in text]
                characters = []
                start_index = 0
                end_index = 0
                for w in split_by_character:
                    end_index += len(w)
                    is_find = False
                    for i, positive in enumerate(gt_tokens_positive):
                        for p in positive:
                            if start_index >= p[0] and end_index <= p[1]:
                                characters.append([w, colors[i]])
                                is_find = True
                                break
                        if is_find:
                            break
                    if not is_find:
                        characters.append([w, (0, 0, 0)])
                    start_index = end_index

                drawn_text = draw_all_character(self._visualizer, characters,
                                                img.shape[1])
                drawn_gt_img = np.concatenate((drawn_img, drawn_text), axis=0)

                self._visualizer.set_image(img)

                for label, bbox, color in zip(pred_labels, pred_bboxes,
                                              colors):
                    self._visualizer.draw_bboxes(
                        bbox, edge_colors=color, face_colors=color, alpha=0.3)
                    self._visualizer.draw_bboxes(
                        bbox, edge_colors=color, alpha=1)
                print(pred_labels, pred_bboxes, pred_scores, colors)
                areas = (pred_bboxes[:, 3] - pred_bboxes[:, 1]) * (
                    pred_bboxes[:, 2] - pred_bboxes[:, 0])
                scales = _get_adaptive_scales(areas)
                score = [str(round(s.item(), 2)) for s in pred_scores]
                font_sizes = [int(13 * scales[i]) for i in range(len(scales))]
                self._visualizer.draw_texts(
                    score,
                    pred_bboxes[:, :2].int(),
                    colors=(255, 255, 255),
                    font_sizes=font_sizes,
                    bboxes=[{
                        'facecolor': 'black',
                        'alpha': 0.8,
                        'pad': 0.7,
                        'edgecolor': 'none'
                    }] * len(pred_bboxes))

                drawn_img = self._visualizer.get_image()

                new_image = np.ones(
                    (100, img.shape[1], 3), dtype=np.uint8) * 255
                self._visualizer.set_image(new_image)
                drawn_text = draw_all_character(self._visualizer, characters,
                                                img.shape[1])
                drawn_pred_img = np.concatenate((drawn_img, drawn_text),
                                                axis=0)
                drawn_img = np.concatenate((drawn_gt_img, drawn_pred_img),
                                           axis=1)

                if self.show:
                    self._visualizer.show(
                        drawn_img,
                        win_name=osp.basename(img_path),
                        wait_time=self.wait_time)
                if out_file is not None:
                    mmcv.imwrite(drawn_img[..., ::-1], out_file)
                else:
                    self.add_image('test_img', drawn_img, self._test_index)
            else:  # OD
                self._visualizer.add_datasample(
                    osp.basename(img_path) if self.show else 'test_img',
                    img,
                    data_sample=data_sample,
                    show=self.show,
                    wait_time=self.wait_time,
                    pred_score_thr=self.score_thr,
                    out_file=out_file,
                    step=self._test_index)
