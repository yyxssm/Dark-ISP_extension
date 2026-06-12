"""RAW-aware Segmentation Visualization Hook.

Reuses utility functions from det framework's visualization_hook for
RAW image processing, while adapting to SegDataSample for seg tasks.

Layout:
  Row 1: Pure images (dark, defaultISP, enhanced)
  Row 2: Images with segmentation overlay
         - dark / defaultISP use GT segmentation
         - enhanced uses predicted segmentation
"""
import io
import os.path as osp
import warnings
from typing import Optional, Sequence

import cv2
import mmcv
import numpy as np
import torch
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import TwoSlopeNorm
from collections import OrderedDict
from copy import deepcopy

from mmengine.fileio import get
from mmengine.hooks import Hook
from mmengine.runner import Runner
from mmengine.utils import mkdir_or_exist

from mmseg.registry import HOOKS
from mmseg.structures import SegDataSample

from mmdet.engine.hooks.visualization_hook import (
    get_output_filename,
    process_raw_image_for_visualization,
)
from .visualization_hook import (
    _extract_img_id,
    _get_dataset_name,
    _get_num_classes,
    calculate_seg_sample_miou,
)
from mmengine.dist import all_gather_object, get_rank, is_distributed


@HOOKS.register_module()
class SegRAWVisualizationHook(Hook):
    """Segmentation visualization hook with RAW image support and multi-panel comparison.

    Creates a 2-row × N-column visualization by default:
      Row 1: Pure images
      Row 2: Images with segmentation overlay (GT for dark/normal, Pred for enhanced)

    When ``vis_detail=True``, an extra analysis row will be appended below
    the main visualization for ISP intermediate comparisons.

    Args:
        draw (bool): Whether to draw prediction results. Defaults to False.
        interval (int): The interval of visualization. Defaults to 50.
        show (bool): Whether to display the drawn image. Defaults to False.
        wait_time (float): The interval of show (s). Defaults to 0.
        test_out_dir (str, optional): Directory to save visualization results.
        backend_args (dict, optional): Arguments for file backend.
        overlay_alpha (float): Opacity of segmentation overlay. Defaults to 0.5.
        mask_ignore_regions (bool): Whether to mark ignore regions with a
            neutral color in segmentation overlays. For prediction overlays,
            the ignore mask is taken from GT annotations when available.
            Defaults to True.
        mask_ignore_large_only (bool): Whether prediction overlays should mask
            only large ignore regions while preserving thin ignored boundaries.
            Defaults to True.
        ignore_region_open_kernel (int): Morphological opening kernel used to
            remove thin ignore boundaries before masking prediction overlays.
            Defaults to 7.
        ignore_region_min_area (int): Minimum opened ignore component area to
            be masked in prediction overlays. Defaults to 1024.
        ignore_region_color (Sequence[int]): RGB color used for ignored
            regions. Defaults to neutral gray ``(128, 128, 128)``.
        ignore_region_alpha (float): Opacity of the ignore-region color.
            Defaults to 0.65.
        num_classes (int): Number of segmentation classes. Defaults to 150.
        vis_detail (bool): Whether to append detailed ISP analysis panels.
            Defaults to False.
        visualization_config (dict, optional): Panel configuration.
        fig_cell_width (float): Width of each detail subplot cell in inches.
            Defaults to 5.0.
        fig_cell_height (float): Height of each detail subplot cell in inches.
            Defaults to 4.0.
        fig_dpi (int): DPI for detail figures. Defaults to 200.
        calculate_image_quality (bool): Whether to calculate and print image
            quality metrics from images stored in data sample metainfo.
        quality_normal_image_root (str, optional): Reference/default ISP image
            root used by reference metrics.
        quality_dark_image_root (str, optional): Dark image root used by the
            printed comparison table.
    """

    def __init__(self,
                 draw: bool = False,
                 interval: int = 50,
                 show: bool = False,
                 wait_time: float = 0.,
                 test_out_dir: Optional[str] = None,
                 backend_args: Optional[dict] = None,
                 overlay_alpha: float = 0.5,
                 mask_ignore_regions: bool = True,
                 mask_ignore_large_only: bool = True,
                 ignore_region_open_kernel: int = 7,
                 ignore_region_min_area: int = 1024,
                 ignore_region_color: Sequence[int] = (128, 128, 128),
                 ignore_region_alpha: float = 0.65,
                 num_classes: int = 150,
                 vis_detail: bool = False,
                 visualization_config: Optional[dict] = None,
                 fig_cell_width: float = 5.0,
                 fig_cell_height: float = 4.0,
                 fig_dpi: int = 200,
                 save_only_matched: bool = False,
                 match_miou_thr: float = 0.75,
                 ignore_index: int = 255,
                 single_image_source: Optional[str] = None,
                 single_image_bbox_type: Optional[str] = 'pred',
                 calculate_image_quality: bool = False,
                 quality_normal_image_root: Optional[str] = None,
                 quality_dark_image_root: Optional[str] = None,
                 quality_use_input_as_enhanced: bool = False,
                 metrics_print_interval: int = 5,
                 quality_metric_types: Optional[Sequence[str]] = None):
        self.interval = interval
        self.show = show
        self.wait_time = wait_time
        self.backend_args = backend_args
        self.draw = draw
        self.test_out_dir = test_out_dir
        self.overlay_alpha = overlay_alpha
        self.mask_ignore_regions = mask_ignore_regions
        self.mask_ignore_large_only = mask_ignore_large_only
        self.ignore_region_open_kernel = ignore_region_open_kernel
        self.ignore_region_min_area = ignore_region_min_area
        self.ignore_region_color = ignore_region_color
        self.ignore_region_alpha = ignore_region_alpha
        self.num_classes = num_classes
        self.vis_detail = vis_detail
        self._test_index = 0
        self._matched_img_ids = []
        self._test_out_dir_resolved = False
        self.fig_cell_width = fig_cell_width
        self.fig_cell_height = fig_cell_height
        self.fig_dpi = fig_dpi
        self.save_only_matched = save_only_matched
        self.match_miou_thr = match_miou_thr
        self.ignore_index = ignore_index
        self.single_image_source = single_image_source
        self.single_image_bbox_type = single_image_bbox_type
        self.calculate_image_quality = calculate_image_quality
        self.quality_normal_image_root = quality_normal_image_root
        self.quality_dark_image_root = quality_dark_image_root
        self.quality_use_input_as_enhanced = quality_use_input_as_enhanced
        self.metrics_print_interval = metrics_print_interval
        if isinstance(quality_metric_types, str):
            quality_metric_types = (quality_metric_types, )
        self.quality_metric_types = tuple(
            quality_metric_types or ('niqe', 'brisque', 'noise_level'))
        self._quality_metrics_ready = False
        self._quality_metrics_disabled = False
        self._quality_missing_source_warned = False
        self._last_quality_print_num = 0
        self.quality_metrics_accumulator = {
            'enhanced_psnr': [], 'enhanced_ssim': [], 'enhanced_lpips': [],
            'enhanced_niqe': [], 'enhanced_brisque': [],
            'enhanced_noise_level': [],
            'linear_psnr': [], 'linear_ssim': [], 'linear_lpips': [],
            'linear_niqe': [], 'linear_brisque': [],
            'linear_noise_level': [],
            'linear_local_ccm_psnr': [], 'linear_local_ccm_ssim': [],
            'linear_local_ccm_lpips': [], 'linear_local_ccm_niqe': [],
            'linear_local_ccm_brisque': [],
            'linear_local_ccm_noise_level': [],
            'dark_psnr': [], 'dark_ssim': [], 'dark_lpips': [],
            'dark_niqe': [], 'dark_brisque': [], 'dark_noise_level': [],
            'normal_niqe': [], 'normal_brisque': [],
            'normal_noise_level': [],
        }

        # 默认可视化配置
        if visualization_config is None:
            self.visualization_config = OrderedDict([
                ('dark', {'source': 'dark_img', 'title': 'Dark Image',
                          'seg_type': None, 'position': 0,
                          'overlay_source': 'default_linear_enhanced_image'}),  # default_linear_enhanced_image
                ('normal', {'source': 'normal_img', 'title': 'DefaultISP (GT)',
                            'seg_type': 'gt', 'position': 1}),
                ('enhanced', {'source': 'enhanced_img', 'title': 'Enhanced (Pred)',
                              'seg_type': 'pred', 'position': 2}),
                ('enhanced linear', {'source': 'linear_enhanced_img', 'title': 'Enhanced Linear (Pred)',
                        'seg_type': 'pred', 'position': 3}),
            ])
        else:
            self.visualization_config = OrderedDict(
                sorted(visualization_config.items(),
                       key=lambda x: x[1].get('position', 0)))

        # 布局参数
        self.layout_params = {
            'spacing': 5,
            'title_height': 30,
            'row_label_width': 0,
            'font_scale_base': 0.7,
        }

        if not self.draw:
            warnings.warn('The draw is False, visualization hook will not take effect.')

    def before_test(self, runner: Runner) -> None:
        self._matched_img_ids = []
        self._last_quality_print_num = 0
        for values in self.quality_metrics_accumulator.values():
            values.clear()

    def _get_matched_id_output_dir(self, runner: Runner):
        if self.test_out_dir is not None and self._test_out_dir_resolved:
            return self.test_out_dir
        return osp.join(runner.work_dir, runner.timestamp)

    def after_test_epoch(self,
                         runner: Runner,
                         metrics: Optional[dict] = None) -> None:
        if self.calculate_image_quality:
            self._print_quality_metrics_stats(force=True)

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

    # ------------------------------------------------------------------ #
    #  Image loading helpers
    # ------------------------------------------------------------------ #
    def _load_image(self, img_path):
        if img_path.endswith('.npz'):
            return process_raw_image_for_visualization(img_path)
        img_bytes = get(img_path, backend_args=self.backend_args)
        return mmcv.imfrombytes(img_bytes, channel_order='rgb')

    def _load_image_by_source(self, source_type, data_sample):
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

    @staticmethod
    def _to_float_image(img):
        if img is None:
            return None
        if not isinstance(img, np.ndarray):
            img = np.array(img)
        img = img.astype(np.float32)
        if img.max() > 1.0:
            img = img / 255.0
        return np.clip(img, 0.0, 1.0)

    @staticmethod
    def _to_uint8_rgb(img):
        if img is None:
            return None
        if not isinstance(img, np.ndarray):
            img = np.array(img)
        if img.ndim == 2:
            img = np.stack([img, img, img], axis=-1)
        if img.ndim != 3:
            return None
        if img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        elif img.shape[2] > 3:
            if img.shape[2] >= 4:
                img = img.astype(np.float32)
                img = np.stack(
                    [img[..., 0], (img[..., 1] + img[..., 3]) / 2,
                     img[..., 2]],
                    axis=-1)
            else:
                img = img[..., :3]
        if img.dtype != np.uint8:
            img = img.astype(np.float32)
            if img.size > 0 and img.max() <= 1.0:
                img = img * 255.0
            img = np.clip(img, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(img)

    # ------------------------------------------------------------------ #
    #  Reusable image quality metrics
    # ------------------------------------------------------------------ #
    def _init_quality_metrics(self):
        if self._quality_metrics_ready:
            return True
        if self._quality_metrics_disabled:
            return False

        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._quality_device = device
        self.quality_psnr_metric = None
        self.quality_ssim_metric = None
        self.quality_lpips_metric = None
        self.quality_niqe_metric = None
        self.quality_brisque_metric = None

        try:
            from torchmetrics.image import (PeakSignalNoiseRatio,
                                            StructuralSimilarityIndexMeasure)
            self.quality_psnr_metric = PeakSignalNoiseRatio(
                data_range=1.0).to(device)
            self.quality_ssim_metric = StructuralSimilarityIndexMeasure(
                data_range=1.0).to(device)
        except Exception as e:
            warnings.warn(f'PSNR/SSIM metrics are not available: {e}')

        try:
            from piqa import LPIPS
            self.quality_lpips_metric = LPIPS(
                network='vgg', reduction='mean').to(device)
        except Exception as e:
            warnings.warn(f'LPIPS metric is not available: {e}')

        try:
            from pyiqa import create_metric
            self.quality_niqe_metric = create_metric('niqe', device=device)
            self.quality_brisque_metric = create_metric(
                'brisque', device=device)
        except Exception as e:
            warnings.warn(f'NIQE/BRISQUE metrics are not available: {e}')

        for metric in (self.quality_psnr_metric, self.quality_ssim_metric,
                       self.quality_lpips_metric, self.quality_niqe_metric,
                       self.quality_brisque_metric):
            if metric is not None and hasattr(metric, 'eval'):
                metric.eval()

        self._quality_metrics_ready = True
        return True

    @staticmethod
    def _unwrap_model(model):
        for _ in range(3):
            if hasattr(model, 'module') and not hasattr(model, 'backbone'):
                model = model.module
            else:
                break
        return model

    def _resolve_quality_roots(self, runner: Runner):
        normal_root = self.quality_normal_image_root
        dark_root = self.quality_dark_image_root
        model = self._unwrap_model(runner.model)
        backbone = getattr(model, 'backbone', None)

        if normal_root is None and backbone is not None:
            normal_root = getattr(backbone, 'normal_image_root', None)
        if dark_root is None and backbone is not None:
            dark_root = getattr(backbone, 'dark_image_root', None)
        return normal_root, dark_root

    @staticmethod
    def _try_load_reference_image(img_id, img_path, image_root):
        if not image_root:
            return None

        candidates = []
        if 'LOD' in img_path:
            try:
                candidates.append(osp.join(image_root, f'{int(img_id)}.png'))
            except Exception:
                pass
        if 'NOD' in img_path:
            candidates.append(osp.join(image_root, f'{img_id}.png'))
        for ext in ('.png', '.jpg', '.jpeg'):
            candidates.append(osp.join(image_root, f'{img_id}{ext}'))

        for candidate in candidates:
            if osp.exists(candidate):
                img = cv2.imread(candidate)
                if img is not None:
                    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return None

    @staticmethod
    def _im2patch(im, pch_size, stride=1):
        pch_h = pch_w = pch_size
        stride_h = stride_w = stride
        c, h, w = im.shape
        num_h = len(range(0, h - pch_h + 1, stride_h))
        num_w = len(range(0, w - pch_w + 1, stride_w))
        num_pch = num_h * num_w
        pch = np.zeros((c, pch_h * pch_w, num_pch), dtype=im.dtype)
        kk = 0
        for ii in range(pch_h):
            for jj in range(pch_w):
                temp = im[:, ii:h - pch_h + ii + 1:stride_h,
                          jj:w - pch_w + jj + 1:stride_w]
                pch[:, kk, :] = temp.reshape((c, num_pch))
                kk += 1
        return pch.reshape((c, pch_h, pch_w, num_pch))

    @classmethod
    def _estimate_noise(cls, im, pch_size=8):
        if im.ndim == 3 and im.shape[2] == 3:
            im = im.transpose((2, 0, 1))
        elif im.ndim == 2:
            im = np.expand_dims(im, axis=0)

        if im.shape[0] != 3:
            return 0.0
        pch = cls._im2patch(im, pch_size, 3)
        num_pch = pch.shape[3]
        pch = pch.reshape((-1, num_pch))

        mu = pch.mean(axis=1, keepdims=True)
        x = pch - mu
        sigma_x = np.matmul(x, x.transpose()) / num_pch
        sig_value, _ = np.linalg.eigh(sigma_x)
        sig_value.sort()

        d = pch.shape[0]
        for ii in range(-1, -d - 1, -1):
            tau = np.mean(sig_value[:ii])
            if np.sum(sig_value[:ii] > tau) == np.sum(sig_value[:ii] < tau):
                return np.sqrt(max(tau, 0))
        return np.sqrt(max(sig_value[0], 0))

    def _image_to_metric_tensor(self, img):
        img = self._to_uint8_rgb(img)
        if img is None:
            return None
        return (torch.from_numpy(img).float().permute(2, 0, 1)
                .unsqueeze(0).to(self._quality_device) / 255.0)

    @staticmethod
    def _npz_value_to_numpy(meta, key, channels, default):
        if key not in meta:
            return np.full((1, 1, channels), default, dtype=np.float32)
        value = np.asarray(meta[key], dtype=np.float32).reshape(-1)
        if value.size == 1:
            value = np.full((channels, ), float(value[0]), dtype=np.float32)
        elif value.size != channels:
            value = np.resize(value, channels).astype(np.float32)
        return value.reshape(1, 1, channels)

    @staticmethod
    def _as_hwc_image(img):
        img = np.asarray(img)
        if img.ndim == 3 and img.shape[0] in (1, 3, 4) and \
                img.shape[-1] not in (1, 3, 4):
            img = np.transpose(img, (1, 2, 0))
        return img

    def _load_input_as_quality_image(self, img_path):
        if not img_path:
            return None
        if img_path.lower().endswith('.npz'):
            meta = np.load(img_path, allow_pickle=True)
            try:
                key = 'im' if 'im' in meta else meta.files[0]
                img = self._as_hwc_image(meta[key]).astype(np.float32)
                if img.ndim != 3:
                    return None
                channels = img.shape[-1]
                if 'black_level' in meta or 'white_level' in meta:
                    black = self._npz_value_to_numpy(
                        meta, 'black_level', channels, 0.0)
                    white = self._npz_value_to_numpy(
                        meta, 'white_level', channels, 1.0)
                    denom = np.maximum(white - black, 1e-6)
                    img = np.clip((img - black) / denom, 0.0, 1.0)
                elif img.size > 0 and img.max() > 1.0:
                    img = img / max(float(img.max()), 1e-6)

                if channels >= 4:
                    img = np.stack(
                        [img[..., 0], (img[..., 1] + img[..., 3]) * 0.5,
                         img[..., 2]],
                        axis=-1)
                elif channels == 1:
                    img = np.repeat(img, 3, axis=-1)
                elif channels >= 3:
                    img = img[..., :3]
                else:
                    return None
                return self._to_uint8_rgb(img)
            finally:
                meta.close()
        return self._load_image(img_path)

    def _calculate_one_image_quality(self, img, normal_img=None,
                                     is_reference=False):
        img = self._to_uint8_rgb(img)
        if img is None:
            return None

        metrics = {
            'psnr': 0.0,
            'ssim': 0.0,
            'lpips': 0.0,
            'niqe': 0.0,
            'brisque': 0.0,
            'noise_level': 0.0,
        }

        img_tensor = self._image_to_metric_tensor(img)
        if img_tensor is None:
            return metrics

        if normal_img is not None and not is_reference:
            h, w = img.shape[:2]
            ref = self._to_uint8_rgb(normal_img)
            ref = cv2.resize(ref, (w, h), interpolation=cv2.INTER_AREA)
            ref_tensor = self._image_to_metric_tensor(ref)
            try:
                with torch.no_grad():
                    if self.quality_psnr_metric is not None:
                        metrics['psnr'] = float(
                            self.quality_psnr_metric(
                                img_tensor, ref_tensor).item())
                    if self.quality_ssim_metric is not None:
                        metrics['ssim'] = float(
                            self.quality_ssim_metric(
                                img_tensor, ref_tensor).item())
                    if self.quality_lpips_metric is not None:
                        metrics['lpips'] = float(
                            self.quality_lpips_metric(
                                img_tensor, ref_tensor).item())
            except Exception as e:
                warnings.warn(f'Failed to calculate reference metrics: {e}')

        try:
            with torch.no_grad():
                if self.quality_niqe_metric is not None:
                    metrics['niqe'] = float(
                        self.quality_niqe_metric(img_tensor).item())
                if self.quality_brisque_metric is not None:
                    metrics['brisque'] = float(
                        self.quality_brisque_metric(img_tensor).item())
            metrics['noise_level'] = float(
                self._estimate_noise(img.astype(np.float32) / 255.0,
                                     pch_size=8)) * 255.0
        except Exception as e:
            warnings.warn(f'Failed to calculate no-reference metrics: {e}')

        return metrics

    def _get_quality_source_image(self, data_sample, keys):
        for key in keys:
            img = self._load_image_by_source(key, data_sample)
            if img is not None:
                return img
        return None

    def _calculate_image_quality(self, data_sample, runner: Runner):
        if not self.calculate_image_quality:
            return
        if not self._init_quality_metrics():
            return

        img_path = data_sample.metainfo.get('img_path', '')
        img_id = osp.splitext(osp.basename(img_path))[0]
        normal_root, dark_root = self._resolve_quality_roots(runner)
        normal_img = self._try_load_reference_image(
            img_id, img_path, normal_root)
        dark_img = self._try_load_reference_image(img_id, img_path, dark_root)

        enhanced_img = self._get_quality_source_image(
            data_sample, ('enhanced_img_metric_size', 'enhanced_img'))
        if enhanced_img is None and self.quality_use_input_as_enhanced:
            enhanced_img = self._load_input_as_quality_image(img_path)
            if enhanced_img is not None:
                data_sample.set_metainfo({
                    'enhanced_img': enhanced_img,
                    'enhanced_img_metric_size': enhanced_img.copy(),
                })
        linear_img = self._get_quality_source_image(
            data_sample, ('linear_enhanced_img_metric_size',
                          'linear_enhanced_img'))
        linear_local_ccm_img = self._get_quality_source_image(
            data_sample, ('linear_local_ccm_img_metric_size',
                          'linear_local_ccm_img'))

        images = OrderedDict()
        if dark_img is not None:
            images['dark'] = (dark_img, False)
        if normal_img is not None:
            images['normal'] = (normal_img, True)
        if linear_local_ccm_img is not None:
            images['linear_local_ccm'] = (linear_local_ccm_img, False)
        if linear_img is not None:
            images['linear'] = (linear_img, False)
        if enhanced_img is not None:
            images['enhanced'] = (enhanced_img, False)

        if not images:
            if not self._quality_missing_source_warned:
                warnings.warn(
                    'Image quality metrics are enabled, but no supported '
                    'image source was found in data sample metainfo.')
                self._quality_missing_source_warned = True
            return

        vis_data = {}
        if normal_img is not None:
            vis_data['normal_img'] = self._to_uint8_rgb(normal_img)
        if dark_img is not None:
            vis_data['dark_img'] = self._to_uint8_rgb(dark_img)

        for prefix, (img, is_reference) in images.items():
            metrics = self._calculate_one_image_quality(
                img, normal_img=normal_img, is_reference=is_reference)
            if metrics is None:
                continue
            vis_data[f'{prefix}_metrics'] = metrics
            for metric_name, value in metrics.items():
                acc_key = f'{prefix}_{metric_name}'
                if acc_key not in self.quality_metrics_accumulator:
                    self.quality_metrics_accumulator[acc_key] = []
                self.quality_metrics_accumulator[acc_key].append(value)

        if vis_data:
            data_sample.set_metainfo(vis_data)
        self._maybe_print_quality_metrics()

    def _maybe_print_quality_metrics(self):
        num_images = max(
            (len(v) for v in self.quality_metrics_accumulator.values()),
            default=0)
        if num_images == 0:
            return
        interval = self.metrics_print_interval
        if interval > 0 and (num_images == 1 or num_images % interval == 0):
            self._print_quality_metrics_stats()

    def _print_quality_metrics_stats(self, force=False):
        num_images = max(
            (len(v) for v in self.quality_metrics_accumulator.values()),
            default=0)
        if num_images == 0 or num_images == self._last_quality_print_num:
            return
        if not force and self.metrics_print_interval <= 0:
            return

        image_types = [
            ('Dark', 'dark'),
            ('DefaultISP', 'normal'),
            ('Linear Local CCM', 'linear_local_ccm'),
            ('Linear Enhanced', 'linear'),
            ('Nonlinear Enhanced', 'enhanced'),
        ]
        metric_types = self.quality_metric_types
        name_w = 20
        col_w = 10

        def _get_vals(prefix, metric):
            vals = self.quality_metrics_accumulator.get(
                f'{prefix}_{metric}', [])
            return vals if vals else None

        def _fmt(value):
            return f'{value:{col_w}.4f}' if value is not None else '-'.center(
                col_w)

        header = f"{'Image Type':<{name_w}}"
        sep = '-' * name_w
        for metric_name in metric_types:
            header += f" | {metric_name.upper():^{col_w}}"
            sep += '-+-' + '-' * col_w

        msg = f"\n{'=' * len(sep)}\n[Current Image #{num_images}]\n"
        msg += f"{header}\n{sep}"
        for display_name, prefix in image_types:
            row = f"{display_name:<{name_w}}"
            for metric_name in metric_types:
                vals = _get_vals(prefix, metric_name)
                row += f" | {_fmt(vals[-1] if vals is not None else None)}"
            msg += f"\n{row}"

        stat_funcs = {'mean': np.mean, 'std': np.std}
        sub_w = col_w
        total_sub_w = sub_w * len(stat_funcs) + len(stat_funcs) - 1
        msg += f"\n{'-' * len(sep)}\n"
        msg += f"[Accumulated Stats - {num_images} images]\n"
        msg += f"{'Image Type':<{name_w}}"
        sub_header = ' ' * name_w
        for metric_name in metric_types:
            msg += f" | {metric_name.upper():^{total_sub_w}}"
            sub_header += (
                f" | {' '.join(f'{s:^{sub_w}}' for s in stat_funcs)}")

        msg += f"\n{sub_header}\n{sep}"
        for display_name, prefix in image_types:
            row = f"{display_name:<{name_w}}"
            for metric_name in metric_types:
                vals = _get_vals(prefix, metric_name)
                if vals is not None:
                    parts = ' '.join(
                        f'{func(vals):{sub_w}.4f}'
                        for func in stat_funcs.values())
                else:
                    parts = ' '.join('-'.center(sub_w)
                                     for _ in stat_funcs)
                row += f" | {parts}"
            msg += f"\n{row}"

        msg += f"\n{'=' * len(sep)}"
        self._last_quality_print_num = num_images
        print(msg)

    # ------------------------------------------------------------------ #
    #  Segmentation overlay
    # ------------------------------------------------------------------ #
    @staticmethod
    def _get_palette(num_classes):
        state = np.random.RandomState(42)
        return state.randint(0, 256, size=(num_classes, 3)).tolist()

    def _colorize_mask(self, seg_map):
        palette = self._get_palette(self.num_classes)
        color_mask = np.zeros((*seg_map.shape, 3), dtype=np.uint8)
        for label_id in range(min(self.num_classes, seg_map.max() + 1)):
            color_mask[seg_map == label_id] = palette[label_id]
        return color_mask

    def _resize_binary_mask(self, mask, target_shape):
        if mask is None:
            return None
        mask = mask.astype(np.uint8)
        h_img, w_img = target_shape[:2]
        if mask.shape[:2] != (h_img, w_img):
            mask = cv2.resize(mask, (w_img, h_img),
                              interpolation=cv2.INTER_NEAREST)
        return mask.astype(bool)

    def _invalid_label_mask(self, seg_map):
        return ((seg_map == self.ignore_index) | (seg_map < 0)
                | (seg_map >= self.num_classes))

    def _large_ignore_mask(self, ignore_mask):
        """Keep only thick/large ignore areas for prediction visualization."""
        ignore_mask = ignore_mask.astype(np.uint8)
        if ignore_mask.max() == 0:
            return ignore_mask.astype(bool)

        kernel_size = int(self.ignore_region_open_kernel or 0)
        if kernel_size > 1:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            ignore_mask = cv2.morphologyEx(
                ignore_mask, cv2.MORPH_OPEN, kernel)

        min_area = int(self.ignore_region_min_area or 0)
        if min_area <= 1:
            return ignore_mask.astype(bool)

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            ignore_mask, connectivity=8)
        large_mask = np.zeros_like(ignore_mask, dtype=bool)
        for label_id in range(1, num_labels):
            if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
                large_mask[labels == label_id] = True
        return large_mask

    def _valid_label_mask(self, seg_map, large_ignore_only=False):
        invalid_mask = self._invalid_label_mask(seg_map)
        if large_ignore_only:
            invalid_mask = self._large_ignore_mask(invalid_mask)
        return ~invalid_mask

    def _get_gt_valid_mask(self, data_sample, large_ignore_only=False):
        if not hasattr(data_sample, 'gt_sem_seg'):
            return None
        gt_map = data_sample.gt_sem_seg.data.squeeze(0).cpu().numpy()
        return self._valid_label_mask(
            gt_map, large_ignore_only=large_ignore_only)

    def _overlay_seg_on_image(self, img, seg_map, valid_mask=None):
        color_mask = self._colorize_mask(seg_map)
        h_img, w_img = img.shape[:2]
        h_seg, w_seg = color_mask.shape[:2]
        if (h_img, w_img) != (h_seg, w_seg):
            color_mask = cv2.resize(color_mask, (w_img, h_img),
                                    interpolation=cv2.INTER_NEAREST)
        valid_mask = self._resize_binary_mask(valid_mask, img.shape)
        overlay = (img.astype(np.float32) * (1 - self.overlay_alpha)
                   + color_mask.astype(np.float32) * self.overlay_alpha)
        overlay = np.clip(overlay, 0, 255).astype(np.uint8)
        if valid_mask is not None:
            ignore_mask = ~valid_mask
            ignore_color = np.asarray(
                self.ignore_region_color, dtype=np.float32).reshape(-1)
            if ignore_color.size != 3:
                ignore_color = np.resize(ignore_color, 3)
            ignore_alpha = float(np.clip(self.ignore_region_alpha, 0.0, 1.0))
            ignore_overlay = (
                img.astype(np.float32) * (1 - ignore_alpha)
                + ignore_color.reshape(1, 1, 3) * ignore_alpha)
            ignore_overlay = np.clip(ignore_overlay, 0, 255).astype(np.uint8)
            overlay[ignore_mask] = ignore_overlay[ignore_mask]
        return overlay

    def _get_seg_overlay(self, img, data_sample, seg_type='pred'):
        """Overlay GT or Pred segmentation on image."""
        if img is None:
            return None
        if not isinstance(img, np.ndarray):
            img = np.array(img)

        seg_map = None
        if seg_type == 'gt' and hasattr(data_sample, 'gt_sem_seg'):
            seg_map = data_sample.gt_sem_seg.data.squeeze(0).cpu().numpy()
        elif seg_type == 'pred' and hasattr(data_sample, 'pred_sem_seg'):
            seg_map = data_sample.pred_sem_seg.data.squeeze(0).cpu().numpy()

        if seg_map is not None:
            valid_mask = None
            if self.mask_ignore_regions:
                if seg_type == 'gt':
                    valid_mask = self._valid_label_mask(seg_map)
                elif seg_type == 'pred':
                    valid_mask = self._get_gt_valid_mask(
                        data_sample,
                        large_ignore_only=self.mask_ignore_large_only)
            return self._overlay_seg_on_image(img, seg_map, valid_mask)
        return img.copy()

    def _create_single_image_visualization(self, data_sample):
        """Create one image from ``single_image_source`` without panels."""
        img = self._load_image_by_source(self.single_image_source, data_sample)
        if img is None:
            return None

        img = self._to_uint8_rgb(img)
        if img is None:
            return None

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
        return self._get_seg_overlay(img, data_sample, seg_type)

    # ------------------------------------------------------------------ #
    #  Metrics overlay
    # ------------------------------------------------------------------ #
    def _add_metrics_to_panel(self, panel_img, metrics_dict, panel_type='enhanced'):
        if metrics_dict is None or panel_img is None:
            return panel_img
        if not isinstance(panel_img, np.ndarray):
            panel_img = np.array(panel_img)

        img_out = panel_img.copy()
        h, w = img_out.shape[:2]

        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.35, min(w, h) / 1200)
        thickness = max(1, int(font_scale * 2))

        texts = []
        if panel_type == 'normal':
            for key in ['niqe', 'brisque', 'noise_level']:
                v = metrics_dict.get(key, 0)
                if v and v > 0:
                    texts.append(f"{key.upper()}: {v:.2f}")
        else:
            for key in ['psnr', 'ssim', 'lpips', 'niqe', 'brisque', 'noise_level']:
                v = metrics_dict.get(key, 0)
                if v and v > 0:
                    fmt = '.4f' if key == 'ssim' else '.2f'
                    label = key.upper()
                    if key == 'psnr':
                        label += ' dB'
                    texts.append(f"{label}: {v:{fmt}}")

        if not texts:
            return panel_img

        margin, line_spacing = 4, 2
        max_tw, ths = 0, []
        for t in texts:
            (tw, th), _ = cv2.getTextSize(t, font, font_scale, thickness)
            max_tw = max(max_tw, tw)
            ths.append(th)

        bg_w = max_tw + 2 * margin
        bg_h = sum(ths) + (len(texts) + 1) * margin + (len(texts) - 1) * line_spacing
        overlay = img_out.copy()
        cv2.rectangle(overlay, (w - bg_w, 0), (w, bg_h), (0, 0, 0), -1)
        img_out = cv2.addWeighted(img_out, 0.4, overlay, 0.6, 0)

        y = margin
        for t, th in zip(texts, ths):
            y += th
            cv2.putText(img_out, t, (w - max_tw - margin, y),
                        font, font_scale, (255, 255, 255), thickness)
            y += margin + line_spacing
        return img_out

    # ------------------------------------------------------------------ #
    #  Panel title
    # ------------------------------------------------------------------ #
    def _add_panel_title(self, canvas, title, x_offset, panel_width, title_height):
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = self.layout_params['font_scale_base']
        thickness = 2
        (tw, th), _ = cv2.getTextSize(title, font, font_scale, thickness)
        tx = x_offset + (panel_width - tw) // 2
        ty = (title_height + th) // 2
        cv2.rectangle(canvas, (x_offset, 0),
                      (x_offset + panel_width, title_height), (240, 240, 240), -1)
        cv2.putText(canvas, title, (tx, ty), font, font_scale, (0, 0, 0), thickness)

    # ------------------------------------------------------------------ #
    #  Multi-panel builder  (2 rows × N columns)
    # ------------------------------------------------------------------ #
    def _create_multi_panel_visualization(self, data_sample):
        """Create 2-row multi-panel: row1=pure images, row2=seg overlay."""
        metainfo = data_sample.metainfo
        enhanced_metrics = metainfo.get('enhanced_metrics', None)
        dark_metrics = metainfo.get('dark_metrics', None)
        normal_metrics = metainfo.get('normal_metrics', None)
        linear_metrics = metainfo.get('linear_metrics', None)

        source_to_metrics = {
            'dark_img': (dark_metrics, 'dark'),
            'normal_img': (normal_metrics, 'normal'),
            'linear_enhanced_img': (linear_metrics, 'enhanced'),
            'enhanced_img': (enhanced_metrics, 'enhanced'),
        }

        # Collect panels --------------------------------------------------
        raw_panels = []        # row 1: pure image
        seg_panels = []        # row 2: with seg overlay
        panel_info = []

        for panel_name, config in self.visualization_config.items():
            img = self._load_image_by_source(config['source'], data_sample)
            if img is None:
                # fallback: try loading from file
                try:
                    img = self._load_image(data_sample.img_path)
                except Exception:
                    continue
            if not isinstance(img, np.ndarray):
                img = np.array(img)

            # Resize to match first panel
            if len(raw_panels) == 0:
                base_h, base_w = img.shape[:2]
            else:
                img = cv2.resize(img, (base_w, base_h))

            raw_panels.append(img.copy())

            # Seg overlay (GT or Pred depending on config)
            overlay_img = self._load_image_by_source(
                config.get('overlay_source', config['source']), data_sample)
            if overlay_img is None:
                overlay_img = img
                
            # from matplotlib import pyplot as plt
            # import matplotlib
            # matplotlib.use("TkAgg")
            # plt.figure()
            # plt.imshow(overlay_img ** (1/5.2))
            # plt.colorbar()
            # plt.show()
            if not isinstance(overlay_img, np.ndarray):
                overlay_img = np.array(overlay_img)
            if overlay_img.shape[:2] != (base_h, base_w):
                overlay_img = cv2.resize(overlay_img, (base_w, base_h))
            seg_type = config.get('seg_type', 'pred')
            seg_img = overlay_img.copy() if seg_type is None else self._get_seg_overlay(
                overlay_img, data_sample, seg_type)
            seg_panels.append(seg_img)

            # Metrics
            md, pt = source_to_metrics.get(config['source'], (None, 'enhanced'))
            panel_info.append({
                'name': panel_name,
                'title': config['title'],
                'position': config.get('position', len(panel_info)),
                'metrics_dict': md,
                'panel_type': pt,
            })

        if not raw_panels:
            return np.zeros((100, 100, 3), dtype=np.uint8)

        # Sort by position
        order = sorted(range(len(panel_info)), key=lambda i: panel_info[i]['position'])
        raw_panels = [raw_panels[i] for i in order]
        seg_panels = [seg_panels[i] for i in order]
        panel_info = [panel_info[i] for i in order]

        # Build canvas -----------------------------------------------------
        n = len(raw_panels)
        ph, pw = raw_panels[0].shape[:2]
        sp = self.layout_params['spacing']
        th = self.layout_params['title_height']

        total_w = n * pw + (n - 1) * sp
        row_height = ph
        # 2 rows + title + row separator
        total_h = th + row_height * 2 + sp

        canvas = np.ones((total_h, total_w, 3), dtype=np.uint8) * 255

        for col, (raw, seg, info) in enumerate(zip(raw_panels, seg_panels, panel_info)):
            x = col * (pw + sp)

            # Title bar
            self._add_panel_title(canvas, info['title'], x, pw, th)

            # Row 1: pure image (with metrics overlay)
            r1 = raw.copy()
            if info['metrics_dict'] is not None:
                r1 = self._add_metrics_to_panel(r1, info['metrics_dict'], info['panel_type'])
            canvas[th:th + row_height, x:x + pw] = r1

            # Row 2: seg overlay
            canvas[th + row_height + sp:th + 2 * row_height + sp, x:x + pw] = seg

            # Vertical separator
            if col < n - 1:
                sx = x + pw + sp // 2
                cv2.line(canvas, (sx, 0), (sx, total_h), (200, 200, 200), 1)

        # Horizontal separator between rows
        hy = th + row_height + sp // 2
        cv2.line(canvas, (0, hy), (total_w, hy), (200, 200, 200), 1)

        return canvas

    def _create_detail_visualization(self, data_sample, target_width=None):
        """Create a comprehensive ISP analysis figure for ``vis_detail=True``."""
        metainfo = data_sample.metainfo

        def _meta_get(*keys):
            for key in keys:
                if key in metainfo and metainfo.get(key) is not None:
                    return metainfo.get(key)
            return None

        local_ccm = _meta_get('local_tensor')
        glo_ccm = _meta_get('glo_tensor')
        r_list = _meta_get('r_list')
        nonlinear_residual = _meta_get('nonlinear_residual')
        linear_enhanced_ccm = _meta_get('linear_enhanced_ccm')
        default_enhanced_image = _meta_get('default_enhanced_image', 'normal_img')
        linear_enhanced_image = _meta_get('linear_enhanced_image', 'linear_enhanced_img')
        linear_residual = _meta_get('linear_residual')
        gray_img = _meta_get('gray_img')
        img_type_for_loss = _meta_get('img_type_for_loss')
        nonlinear_enhanced_image = _meta_get('nonlinear_enhanced_image', 'enhanced_img')
        dark_rgb = _meta_get('dark_rgb_model_size', 'dark_img')
        normal_img = _meta_get('normal_img')
        patch_exposure_map = _meta_get('patch_exposure_map')
        default_patch_exposure_map = _meta_get('default_patch_exposure_map')
        chrom_linear_map = _meta_get('chrom_linear_map')
        chrom_nonlinear_map = _meta_get('chrom_nonlinear_map')
        pred_linear_enhanced_ycbcr = _meta_get('pred_linear_enhanced_ycbcr')
        pred_nonlinear_enhanced_ycbcr = _meta_get('pred_nonlinear_enhanced_ycbcr')
        default_linear_enhanced_ycbcr = _meta_get('default_linear_enhanced_ycbcr')
        default_enhanced_ycbcr = _meta_get('default_enhanced_ycbcr')
        pred_nonlinear_residual_ycbcr = _meta_get('pred_nonlinear_residual_ycbcr')
        loss_tv_linear_enh_xdim = _meta_get('loss_tv_linear_enh_xdim')
        loss_tv_linear_enh_ydim = _meta_get('loss_tv_linear_enh_ydim')
        loss_tv_default_linear_enh_xdim = _meta_get('loss_tv_default_linear_enh_xdim')
        loss_tv_default_linear_enh_ydim = _meta_get('loss_tv_default_linear_enh_ydim')
        loss_tv_nonlinear_y_xdim = _meta_get('loss_tv_nonlinear_y_xdim')
        loss_tv_nonlinear_y_ydim = _meta_get('loss_tv_nonlinear_y_ydim')
        loss_tv_nonlinear_enh_xdim = _meta_get('loss_tv_nonlinear_enh_xdim')
        loss_tv_nonlinear_enh_ydim = _meta_get('loss_tv_nonlinear_enh_ydim')
        loss_tv_default_enh_xdim = _meta_get('loss_tv_default_enh_xdim')
        loss_tv_default_enh_ydim = _meta_get('loss_tv_default_enh_ydim')
        loss_L_spa_map = _meta_get('loss_L_spa_map')
        loss_contrast_preserve_nonlinear_map = _meta_get('loss_contrast_preserve_nonlinear_map')
        loss_L_spa_4D_cosine_linear_local_ccm_map = _meta_get(
            'loss_L_spa_4D_cosine_linear_local_ccm_map')
        loss_L_spa_4D_cosine_linear_global_ccm_map = _meta_get(
            'loss_L_spa_4D_cosine_linear_global_ccm_map')
        loss_L_spa_4D_cosine_nonlinear_map = _meta_get('loss_L_spa_4D_cosine_nonlinear_map')
        hessian_glo_ccm_loss_map = _meta_get('hessian_glo_ccm_loss_map')
        hessian_nonlinear_loss_map = _meta_get('hessian_nonlinear_loss_map')
        patch_loss_map = _meta_get('patch_loss_map')

        if patch_exposure_map is not None:
            patch_exposure_map = patch_exposure_map[:-1, :]
        if default_patch_exposure_map is not None:
            default_patch_exposure_map = default_patch_exposure_map[:-1, :]

        has_comprehensive_analysis = metainfo.get('has_comprehensive_analysis', False)
        has_any_detail = any(x is not None for x in [
            local_ccm, glo_ccm, r_list, nonlinear_residual, linear_enhanced_ccm,
            default_enhanced_image, linear_enhanced_image, linear_residual,
            gray_img, nonlinear_enhanced_image, dark_rgb, normal_img,
            patch_exposure_map, default_patch_exposure_map, chrom_linear_map,
            chrom_nonlinear_map, pred_nonlinear_residual_ycbcr,
            loss_tv_linear_enh_xdim, loss_tv_nonlinear_enh_xdim,
            loss_L_spa_map, hessian_glo_ccm_loss_map, patch_loss_map
        ])
        if not has_comprehensive_analysis and not has_any_detail:
            return None

        has_r_list = r_list is not None and len(r_list) > 0
        row_num = 1
        if has_r_list:
            row_num += 3
        if local_ccm is not None:
            row_num += 2
        if glo_ccm is not None and getattr(glo_ccm, 'shape', [0, 0])[-1] > 1:
            row_num += 1
        if linear_enhanced_ccm is not None:
            row_num += 1
        column_num = 16

        fig_width = self.fig_cell_width * column_num
        fig_height = self.fig_cell_height * row_num
        fig_dpi_display = 72
        fig = plt.figure(figsize=(fig_width, fig_height), dpi=fig_dpi_display)
        gs = fig.add_gridspec(row_num, column_num, hspace=0.3, wspace=0.25)

        img_id = metainfo.get('img_id', 'unknown')
        title_text = f'Comprehensive Analysis - {img_id}\n'
        info_dict = metainfo.get('info_dict', None)
        if info_dict is not None:
            info_text = ''
            for key, value in info_dict.items():
                info_text += f"{key}: "
                for sub_key, sub_value in value.items():
                    info_text += f"{sub_key}: {sub_value:.4f}    "
                info_text += "\n"
            title_text += info_text
        fig.suptitle(title_text, fontsize=14, y=0.98)

        colors = ['darkblue', 'blue', 'lightblue', 'white', 'yellow', 'orange', 'red']
        cmap_ch = LinearSegmentedColormap.from_list('custom', colors, N=256)
        colors_btr = ['blue', 'lightblue', 'white', 'lightcoral', 'red']
        cmap_btr = LinearSegmentedColormap.from_list('blue_transparent_red', colors_btr, N=256)

        def _show_rgb(ax, image, title):
            ax.imshow(np.clip(self._to_float_image(image), 0, 1), aspect='auto')
            ax.set_title(title, fontsize=10)
            ax.axis('off')

        if dark_rgb is not None:
            ax = fig.add_subplot(gs[0, 0])
            _show_rgb(ax, dark_rgb, 'Dark (Model Size)')

        if normal_img is not None:
            ax = fig.add_subplot(gs[0, 1])
            normal_vis = self._to_float_image(normal_img)
            if dark_rgb is not None:
                normal_vis = cv2.resize(normal_vis, (dark_rgb.shape[1], dark_rgb.shape[0]))
            ax.imshow(normal_vis, aspect='auto')
            ax.set_title('Normal (Reference)', fontsize=10)
            ax.axis('off')

        if default_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, 2])
            _show_rgb(ax, default_enhanced_image, 'Default ISP')

        if linear_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, 3])
            _show_rgb(ax, linear_enhanced_image, '+ Linear Enhanced')

        if linear_residual is not None:
            ax = fig.add_subplot(gs[0, 4])
            _show_rgb(ax, linear_residual, 'Linear Residual')

        if gray_img is not None:
            ax = fig.add_subplot(gs[0, 5])
            im = ax.imshow(gray_img, cmap='gray', aspect='auto')
            prefix = str(img_type_for_loss).upper() if img_type_for_loss is not None else 'GRAY'
            ax.set_title(f'{prefix} Enhanced Gray', fontsize=10)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.axis('off')

        if nonlinear_enhanced_image is not None:
            ax = fig.add_subplot(gs[0, 6])
            _show_rgb(ax, nonlinear_enhanced_image, '+ Nonlinear Enhanced')

        if nonlinear_residual is not None:
            ax = fig.add_subplot(gs[0, 7])
            _show_rgb(ax, nonlinear_residual, 'Nonlinear Residual')

        if pred_nonlinear_residual_ycbcr is not None:
            for idx, name in enumerate(['Y', 'Cb', 'Cr']):
                ax = fig.add_subplot(gs[0, 8 + idx])
                im = ax.imshow(pred_nonlinear_residual_ycbcr[..., idx], cmap='gray', aspect='auto')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.set_title(f'Pred Nonlinear Residual {name}', fontsize=10)
                ax.axis('off')

        row = 0
        if linear_enhanced_ccm is not None:
            for i in range(min(12, linear_enhanced_ccm.shape[0])):
                row = 1 + (i // column_num)
                col = i % column_num
                ax = fig.add_subplot(gs[row, col])
                ch_map = linear_enhanced_ccm[i]
                vmin, vmax = ch_map.min(), ch_map.max()
                im = ax.imshow(ch_map, cmap=cmap_ch, aspect='auto', vmin=vmin, vmax=vmax)
                ax.set_title(
                    f'Final CCM Ch{i+1}: [{vmin:.3f}, {vmax:.3f}]\nMean: {np.mean(ch_map):.3f}',
                    fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax = fig.add_subplot(gs[row, 13])
            im = ax.imshow(np.mean(linear_enhanced_ccm, axis=0), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Final CCM Mean Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax = fig.add_subplot(gs[row, 14])
            im = ax.imshow(np.max(linear_enhanced_ccm, axis=0), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Final CCM Max Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax = fig.add_subplot(gs[row, 15])
            im = ax.imshow(np.linalg.norm(linear_enhanced_ccm, axis=1), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Final CCM Norm Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        cur_row = row + 1
        glo_ccm_num = None
        if local_ccm is not None:
            for i in range(min(12, local_ccm.shape[0])):
                row = cur_row + (i // column_num)
                col = i % column_num
                ax = fig.add_subplot(gs[row, col])
                ch_map = local_ccm[i]
                vmin, vmax = ch_map.min(), ch_map.max()
                im = ax.imshow(ch_map, cmap=cmap_ch, aspect='auto', vmin=vmin, vmax=vmax)
                ax.set_title(
                    f'Local CCM Ch{i+1}: [{vmin:.3f}, {vmax:.3f}]\nMean: {np.mean(ch_map):.3f}',
                    fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            row = cur_row + ((min(12, local_ccm.shape[0]) - 1) // column_num)
            if glo_ccm is not None:
                glo_ccm_num = glo_ccm.shape[0]
                ax = fig.add_subplot(gs[row, 12])
                ax.axis('off')
                glo_values = np.squeeze(glo_ccm)
                text_content = ''
                if glo_values.ndim == 1:
                    for ch_idx in range(glo_ccm_num):
                        text_content += f"\nCh{ch_idx + 1}: {glo_values[ch_idx]:.4f}"
                elif glo_values.ndim == 3:
                    for ch_idx in range(glo_ccm_num):
                        text_content += f"\nCh{ch_idx + 1} Mean: {np.mean(glo_values[ch_idx]):.4f}"
                ax.text(
                    0.5, 0.5, text_content, ha='center', va='center',
                    fontsize=9, family='monospace',
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.3))
                ax.set_title('Global CCM Channel Values', fontsize=10)

            ax = fig.add_subplot(gs[row, 13])
            im = ax.imshow(np.mean(local_ccm, axis=0), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Local CCM Mean Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax = fig.add_subplot(gs[row, 14])
            im = ax.imshow(np.max(local_ccm, axis=0), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Local CCM Max Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            ax = fig.add_subplot(gs[row, 15])
            im = ax.imshow(np.linalg.norm(local_ccm, axis=1), cmap=cmap_btr, aspect='auto')
            ax.set_title('Overall Local CCM Norm Activation', fontsize=10)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if glo_ccm is not None:
            glo_values = np.squeeze(glo_ccm)
            if glo_ccm_num is None:
                glo_ccm_num = glo_ccm.shape[0]
            if glo_values.ndim == 3:
                cur_row_glo = cur_row + 1
                for glo_i in range(glo_ccm_num):
                    row_glo = cur_row_glo + (glo_i // column_num)
                    col_glo = glo_i % column_num
                    ax = fig.add_subplot(gs[row_glo, col_glo])
                    ch_map = glo_values[glo_i]
                    vmin, vmax = ch_map.min(), ch_map.max()
                    im = ax.imshow(ch_map, cmap=cmap_ch, aspect='auto', vmin=vmin, vmax=vmax)
                    ax.set_title(
                        f'Global CCM Ch{glo_i+1}: [{vmin:.3f}, {vmax:.3f}]\nMean: {np.mean(ch_map):.3f}',
                        fontsize=9)
                    ax.axis('off')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                row_glo = cur_row_glo + ((glo_ccm_num - 1) // column_num)
                ax = fig.add_subplot(gs[row_glo, 13])
                im = ax.imshow(np.mean(glo_values, axis=0), cmap=cmap_btr, aspect='auto')
                ax.set_title('Overall Global CCM Mean Activation', fontsize=10)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = fig.add_subplot(gs[row_glo, 14])
                im = ax.imshow(np.max(glo_values, axis=0), cmap=cmap_btr, aspect='auto')
                ax.set_title('Overall Global CCM Max Activation', fontsize=10)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = fig.add_subplot(gs[row_glo, 15])
                im = ax.imshow(np.linalg.norm(glo_values, axis=1), cmap=cmap_btr, aspect='auto')
                ax.set_title('Overall Global CCM Norm Activation', fontsize=10)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                cur_row = row_glo
            row = cur_row

        cur_row = row + 1
        i = -1

        if default_patch_exposure_map is not None:
            vmin_exp = default_patch_exposure_map.min()
            vmax_exp = default_patch_exposure_map.max()
            if patch_exposure_map is not None:
                vmin_exp = min(vmin_exp, patch_exposure_map.min())
                vmax_exp = max(vmax_exp, patch_exposure_map.max())
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(default_patch_exposure_map, cmap='viridis', aspect='auto',
                           vmin=vmin_exp, vmax=vmax_exp)
            ax.set_title(f'Default Exposure Map\nMean: {default_patch_exposure_map.mean():.3f}',
                         fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if patch_exposure_map is not None:
            vmin_exp = patch_exposure_map.min()
            vmax_exp = patch_exposure_map.max()
            if default_patch_exposure_map is not None:
                vmin_exp = min(vmin_exp, default_patch_exposure_map.min())
                vmax_exp = max(vmax_exp, default_patch_exposure_map.max())

            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(patch_exposure_map, cmap='viridis', aspect='auto',
                           vmin=vmin_exp, vmax=vmax_exp)
            ax.set_title(f'Enhanced Exposure Map\nMean: {patch_exposure_map.mean():.3f}',
                         fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            pos = ax.get_position()
            shrink = 0.75
            ax.set_position([
                pos.x0 + pos.width * (1 - shrink) / 2,
                pos.y0 + pos.height * (1 - shrink) / 2,
                pos.width * shrink,
                pos.height * shrink,
            ])
            colors_dist = plt.cm.tab10(np.linspace(0, 1, 12))
            bin_edges = np.linspace(patch_exposure_map.min(), patch_exposure_map.max(), 26)
            if default_patch_exposure_map is not None:
                bin_edges = np.linspace(
                    min(patch_exposure_map.min(), default_patch_exposure_map.min()),
                    max(patch_exposure_map.max(), default_patch_exposure_map.max()), 26)
                ax.hist(default_patch_exposure_map.flatten(), bins=bin_edges, alpha=0.5,
                        label='Default', color=colors_dist[4], density=False)
            ax.hist(patch_exposure_map.flatten(), bins=bin_edges, alpha=0.5,
                    label='Enhanced', color=colors_dist[0], density=False)
            ax.legend(fontsize=7, loc='upper right')
            ax.set_title('Exposure Distribution', fontsize=9)

        if patch_loss_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(patch_loss_map[:25, :38], cmap='viridis', aspect='auto')
            ax.set_title(f'Patch Exposure Loss Map, mean: {patch_loss_map[:25, :38].mean():.3f}',
                         fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if loss_L_spa_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_L_spa_map * 1e6, cmap='viridis', aspect='auto', vmin=0, vmax=1)
            ax.set_title('L_spa Loss Map * 1e6', fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if loss_contrast_preserve_nonlinear_map is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_contrast_preserve_nonlinear_map * 1e6, cmap='viridis',
                           aspect='auto', vmin=0, vmax=1)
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

            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            pos = ax.get_position()
            shrink = 0.75
            ax.set_position([
                pos.x0 + pos.width * (1 - shrink) / 2,
                pos.y0 + pos.height * (1 - shrink) / 2,
                pos.width * shrink,
                pos.height * shrink,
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

            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            pos = ax.get_position()
            shrink = 0.75
            ax.set_position([
                pos.x0 + pos.width * (1 - shrink) / 2,
                pos.y0 + pos.height * (1 - shrink) / 2,
                pos.width * shrink,
                pos.height * shrink,
            ])
            colors_dist = plt.cm.tab10(np.linspace(0, 1, 12))
            ax.hist(chrom_nonlinear_map.flatten(), bins=25, alpha=0.6,
                    label='Chromaticity Nonlinear', color=colors_dist[0], density=False)
            ax.set_title('Chromaticity Nonlinear Distribution', fontsize=9)

        if loss_tv_nonlinear_y_xdim is not None:
            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_tv_nonlinear_y_xdim, cmap='viridis', aspect='auto')
            ax.set_title(
                f'Loss TV Nonlinear (Res) Y Xdim\nMin: {loss_tv_nonlinear_y_xdim.min():.3f} Max: {loss_tv_nonlinear_y_xdim.max():.3f}',
                fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

            i += 1
            ax = fig.add_subplot(gs[cur_row, i])
            im = ax.imshow(loss_tv_nonlinear_y_ydim, cmap='viridis', aspect='auto')
            ax.set_title(
                f'Loss TV Nonlinear (Res) Y Ydim\nMin: {loss_tv_nonlinear_y_ydim.min():.3f} Max: {loss_tv_nonlinear_y_ydim.max():.3f}',
                fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if hessian_glo_ccm_loss_map is not None and glo_ccm_num is not None:
            i += 1
            for j in range(0, min(column_num - i, glo_ccm_num)):
                ax = fig.add_subplot(gs[cur_row, i + j])
                im = ax.imshow(hessian_glo_ccm_loss_map[j, :393, :593], vmin=0, vmax=1,
                               aspect='auto')
                ax.set_title(
                    f'Hessian Glo CCM Loss Map Ch{j+1}\nmean: {hessian_glo_ccm_loss_map[j, :393, :593].mean():.3f}',
                    fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        cur_row = cur_row + 1
        if has_r_list:
            rgb_names = ['R', 'G', 'B']
            for j in range(min(len(r_list), 3)):
                r = r_list[j]
                tmp_min, tmp_max = (0, 5.0) if r.shape[0] == 1 else (0, 1)
                for i in range(min(r.shape[0], column_num)):
                    ax = fig.add_subplot(gs[cur_row + j, i])
                    im = ax.imshow(r[i], vmin=tmp_min, vmax=tmp_max, aspect='auto')
                    ax.set_title(
                        f'Nonlinear {rgb_names[j]} W{i+1}\nMin: {r[i].min():.3f} Max: {r[i].max():.3f}',
                        fontsize=9)
                    ax.axis('off')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                if hessian_nonlinear_loss_map is not None and r.shape[0] == 1:
                    next_idx = min(r.shape[0], column_num - 1)
                    ax = fig.add_subplot(gs[cur_row + j, next_idx])
                    im = ax.imshow(hessian_nonlinear_loss_map[next_idx, :393, :593],
                                   aspect='auto', vmin=0, vmax=1)
                    ax.set_title(
                        f'Hessian Nonlinear Loss Map\nmean: {hessian_nonlinear_loss_map[next_idx].mean():.3f}',
                        fontsize=9)
                    ax.axis('off')
                    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if loss_L_spa_4D_cosine_linear_local_ccm_map is not None:
            ax = fig.add_subplot(gs[cur_row, 4])
            im = ax.imshow(loss_L_spa_4D_cosine_linear_local_ccm_map[:99, :149],
                           cmap='viridis', aspect='auto')
            ax.set_title(
                f'L_spa_4D_cosine Loss Map Linear Local CCM Y Channel\nmean: {loss_L_spa_4D_cosine_linear_local_ccm_map[:99, :149].mean():.3f}',
                fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if loss_L_spa_4D_cosine_linear_global_ccm_map is not None:
            ax = fig.add_subplot(gs[cur_row, 5])
            im = ax.imshow(loss_L_spa_4D_cosine_linear_global_ccm_map[:99, :149],
                           cmap='viridis', aspect='auto')
            ax.set_title(
                f'L_spa_4D_cosine Loss Map Linear Global CCM Y Channel\nmean: {loss_L_spa_4D_cosine_linear_global_ccm_map[:99, :149].mean():.3f}',
                fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if loss_L_spa_4D_cosine_nonlinear_map is not None:
            ax = fig.add_subplot(gs[cur_row, 6])
            im = ax.imshow(loss_L_spa_4D_cosine_nonlinear_map[:99, :149],
                           cmap='viridis', aspect='auto')
            ax.set_title(
                f'L_spa_4D_cosine Loss Map Nonlinear Y Channel\nmean: {loss_L_spa_4D_cosine_nonlinear_map[:99, :149].mean():.3f}',
                fontsize=9)
            ax.axis('off')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        if (loss_tv_nonlinear_enh_xdim is not None and
                loss_tv_linear_enh_xdim is not None and
                loss_tv_default_linear_enh_xdim is not None and
                loss_tv_nonlinear_enh_ydim is not None and
                loss_tv_default_enh_ydim is not None):
            for rgb_idx in range(0, 3):
                tmp_row = cur_row + rgb_idx

                ax = fig.add_subplot(gs[tmp_row, 10])
                im = ax.imshow(loss_tv_linear_enh_xdim[rgb_idx], cmap='gray_r', aspect='auto')
                ax.set_title(
                    f'Loss TV Linear RGB Xdim\nMin: {loss_tv_linear_enh_xdim.min():.3f} Max: {loss_tv_linear_enh_xdim.max():.3f}',
                    fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = fig.add_subplot(gs[tmp_row, 11])
                im = ax.imshow(loss_tv_default_linear_enh_xdim[rgb_idx], cmap='gray_r',
                               aspect='auto')
                ax.set_title(
                    f'Loss TV Default Linear RGB Xdim\nMin: {loss_tv_default_linear_enh_xdim.min():.3f} Max: {loss_tv_default_linear_enh_xdim.max():.3f}',
                    fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = fig.add_subplot(gs[tmp_row, 12])
                diff = loss_tv_linear_enh_xdim[rgb_idx] - loss_tv_default_linear_enh_xdim[rgb_idx]
                abs_max = np.max(np.abs(diff))
                norm = TwoSlopeNorm(vcenter=0, vmin=-abs_max, vmax=abs_max)
                im = ax.imshow(10 * diff, cmap=cmap_ch, aspect='auto', norm=norm)
                if loss_tv_default_enh_xdim is not None and loss_tv_nonlinear_enh_xdim is not None:
                    diff_stats = loss_tv_nonlinear_enh_xdim - loss_tv_default_enh_xdim
                    title = (
                        'Loss TV Residual RGB Xdim, pred - default\n'
                        f'Min: {diff_stats.min():.3f} Max: {diff_stats.max():.3f}')
                else:
                    title = (
                        'Loss TV Residual RGB Xdim, pred - default\n'
                        f'Min: {diff.min():.3f} Max: {diff.max():.3f}')
                ax.set_title(title, fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = fig.add_subplot(gs[tmp_row, 13])
                im = ax.imshow(loss_tv_nonlinear_enh_ydim[rgb_idx], cmap='gray_r',
                               aspect='auto')
                ax.set_title(
                    f'Loss TV Nonlinear RGB Ydim\nMin: {loss_tv_nonlinear_enh_ydim.min():.3f} Max: {loss_tv_nonlinear_enh_ydim.max():.3f}',
                    fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = fig.add_subplot(gs[tmp_row, 14])
                im = ax.imshow(loss_tv_default_enh_ydim[rgb_idx], cmap='gray_r',
                               aspect='auto')
                ax.set_title(
                    f'Loss TV Default Nonlinear RGB Ydim\nMin: {loss_tv_default_enh_ydim.min():.3f} Max: {loss_tv_default_enh_ydim.max():.3f}',
                    fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

                ax = fig.add_subplot(gs[tmp_row, 15])
                diff = loss_tv_nonlinear_enh_ydim[rgb_idx] - loss_tv_default_enh_ydim[rgb_idx]
                abs_max = np.max(np.abs(diff))
                norm = TwoSlopeNorm(vcenter=0, vmin=-abs_max, vmax=abs_max)
                im = ax.imshow(10 * diff, cmap=cmap_ch, aspect='auto', norm=norm)
                ax.set_title(
                    f'Loss TV Residual Nonlinear RGB Ydim, pred - default\nMin: {diff.min():.3f} Max: {diff.max():.3f}',
                    fontsize=9)
                ax.axis('off')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.tight_layout()
        fig.canvas.draw()

        buf = io.BytesIO()
        fig.savefig(buf, format='png', dpi=self.fig_dpi, bbox_inches='tight')
        buf.seek(0)
        img_arr = np.frombuffer(buf.getvalue(), dtype=np.uint8)
        buf.close()
        plt.close(fig)

        analysis_img = cv2.imdecode(img_arr, cv2.IMREAD_COLOR)
        analysis_img = cv2.cvtColor(analysis_img, cv2.COLOR_BGR2RGB)

        if target_width is not None and analysis_img.shape[1] != target_width:
            scale = target_width / analysis_img.shape[1]
            analysis_img = cv2.resize(
                analysis_img,
                (target_width, int(analysis_img.shape[0] * scale)))

        return analysis_img

    # ------------------------------------------------------------------ #
    #  Hook callbacks
    # ------------------------------------------------------------------ #
    def after_val_iter(self, runner: Runner, batch_idx: int,
                       data_batch: dict, outputs: Sequence[SegDataSample]) -> None:
        if not self.draw or not self.every_n_inner_iters(batch_idx, self.interval):
            return
        for output in outputs:
            img = self._load_image_by_source('enhanced_img', output)
            if img is None:
                img = self._load_image(output.img_path)
            if hasattr(output, 'pred_sem_seg'):
                vis_img = self._get_seg_overlay(img, output, 'pred')
            else:
                vis_img = img
            if self.show:
                cv2.imshow(f'val_{osp.basename(output.img_path)}', vis_img[:, :, ::-1])
                cv2.waitKey(int(self.wait_time * 1000))

    def after_test_iter(self, runner: Runner, batch_idx: int,
                        data_batch: dict, outputs: Sequence[SegDataSample]) -> None:
        if not self.draw:
            return

        if self.test_out_dir is not None and not self._test_out_dir_resolved:
            self.test_out_dir = osp.join(runner.work_dir, runner.timestamp,
                                         self.test_out_dir)
            mkdir_or_exist(self.test_out_dir)
            self._test_out_dir_resolved = True

        for output in outputs:
            self._test_index += 1
            self._calculate_image_quality(output, runner)

            if self.save_only_matched:
                ignore_index = getattr(runner.test_dataloader.dataset,
                                       'ignore_index', self.ignore_index)
                miou = calculate_seg_sample_miou(
                    output,
                    num_classes=_get_num_classes(runner, output),
                    ignore_index=ignore_index)
                if miou is None or miou < self.match_miou_thr:
                    continue
                self._matched_img_ids.append(_extract_img_id(output))

            img_path = output.img_path
            out_file = None
            if self.test_out_dir is not None:
                out_name = get_output_filename(img_path)
                out_file = osp.join(self.test_out_dir, out_name)

            if self.single_image_source is not None:
                vis_img = self._create_single_image_visualization(output)
                if vis_img is not None:
                    if self.test_out_dir is not None and out_file is not None:
                        mkdir_or_exist(osp.dirname(out_file))
                        img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
                        mmcv.imwrite(img_bgr, out_file)
                    if self.show:
                        plt.imshow(vis_img)
                        plt.show(block=False)
                        plt.pause(self.wait_time)
                    continue
                if not getattr(self, '_missing_single_image_source_warned',
                               False):
                    warnings.warn(
                        '没有增强图片: could not find single_image_source '
                        f'{self.single_image_source!r} in data sample '
                        'metainfo. This sample will be skipped instead of '
                        'saving a fake enhanced image.')
                    self._missing_single_image_source_warned = True
                continue

            # Check if backbone stored images in metainfo
            has_metainfo_imgs = output.metainfo.get('enhanced_img', None) is not None

            if has_metainfo_imgs:
                vis_img = self._create_multi_panel_visualization(output)
                if self.vis_detail:
                    detail_img = self._create_detail_visualization(output)
                    if detail_img is not None:
                        target_width = max(vis_img.shape[1], detail_img.shape[1])
                        if vis_img.shape[1] != target_width:
                            scale = target_width / vis_img.shape[1]
                            vis_img = cv2.resize(
                                vis_img,
                                (target_width, int(vis_img.shape[0] * scale)))
                        if detail_img.shape[1] != target_width:
                            scale = target_width / detail_img.shape[1]
                            detail_img = cv2.resize(
                                detail_img,
                                (target_width, int(detail_img.shape[0] * scale)))
                        vis_img = np.concatenate([vis_img, detail_img], axis=0)
            else:
                # Fallback: single image
                img = self._load_image(img_path)
                seg_type = self.single_image_bbox_type
                if isinstance(seg_type, str):
                    seg_type = seg_type.lower()
                if seg_type not in (None, '', 'none', 'false', 'no') and hasattr(output, 'pred_sem_seg'):
                    vis_img = self._get_seg_overlay(img, output, 'pred')
                else:
                    vis_img = img

            if self.test_out_dir is not None and out_file is not None:
                mkdir_or_exist(osp.dirname(out_file))
                img_bgr = cv2.cvtColor(vis_img, cv2.COLOR_RGB2BGR)
                mmcv.imwrite(img_bgr, out_file)

            if self.show:
                plt.imshow(vis_img)
                plt.show(block=False)
                plt.pause(self.wait_time)
