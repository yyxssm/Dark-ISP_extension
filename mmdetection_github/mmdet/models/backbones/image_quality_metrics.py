import os
import atexit
import sys
import warnings
from typing import Callable, Dict, Optional, Tuple

import cv2
import numpy as np
import torch

try:
    import lpips
    LPIPS_AVAILABLE = True
except Exception:
    lpips = None
    LPIPS_AVAILABLE = False

try:
    from pyiqa import create_metric
    PYIQA_AVAILABLE = True
except Exception:
    create_metric = None
    PYIQA_AVAILABLE = False

try:
    from piq import brisque
    BRISQUE_AVAILABLE = True
except Exception:
    brisque = None
    BRISQUE_AVAILABLE = False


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


def noise_estimate(im, pch_size=8):
    """Estimate image noise level in [0, 1] using patch covariance."""
    if im.ndim == 3 and im.shape[2] == 3:
        im = im.transpose((2, 0, 1))
    elif im.ndim == 2:
        im = np.expand_dims(im, axis=0)

    if im.shape[0] != 3:
        raise ValueError(f'Input must have 3 channels, got {im.shape[0]}')
    if im.shape[1] < pch_size or im.shape[2] < pch_size:
        raise ValueError(
            f'Input image is smaller than patch size {pch_size}: {im.shape}')

    pch = _im2patch(im, pch_size, 3)
    num_pch = pch.shape[3]
    pch = pch.reshape((-1, num_pch))
    d = pch.shape[0]

    mu = pch.mean(axis=1, keepdims=True)
    x = pch - mu
    sigma_x = np.matmul(x, x.transpose()) / num_pch
    sig_value, _ = np.linalg.eigh(sigma_x)
    sig_value = np.sort(sig_value)

    for ii in range(-1, -d - 1, -1):
        tau = np.mean(sig_value[:ii])
        if np.sum(sig_value[:ii] > tau) == np.sum(sig_value[:ii] < tau):
            return float(np.sqrt(max(tau, 0.0)))

    return float(np.sqrt(max(np.mean(sig_value), 0.0)))


def create_quality_metric_models(device='cpu',
                                 use_lpips=True,
                                 use_niqe=True):
    """Create optional LPIPS and NIQE models for shared backbone use."""
    lpips_net = None
    niqe_metric = None

    if use_lpips and LPIPS_AVAILABLE:
        try:
            lpips_net = lpips.LPIPS(net='alex', verbose=False).to(device)
            print('======= [Metrics] LPIPS model initialized =======')
        except Exception as exc:
            print(f'[Metrics] LPIPS model initialization failed: {exc}')
    elif use_lpips:
        print('Warning: lpips not available, will skip LPIPS computation')

    if use_niqe and PYIQA_AVAILABLE:
        try:
            niqe_metric = create_metric('niqe', device=device)
            print('======= [Metrics] NIQE metric initialized =======')
        except Exception as exc:
            print(f'[Metrics] NIQE metric initialization failed: {exc}')
    elif use_niqe:
        print('Warning: pyiqa not available, will skip NIQE computation')

    return lpips_net, niqe_metric


def default_quality_metrics_accumulator():
    return {
        'enhanced_psnr': [], 'enhanced_ssim': [], 'enhanced_lpips': [],
        'enhanced_niqe': [], 'enhanced_brisque': [],
        'enhanced_noise_level': [],
        'linear_psnr': [], 'linear_ssim': [], 'linear_lpips': [],
        'linear_niqe': [], 'linear_brisque': [], 'linear_noise_level': [],
        'linear_local_ccm_psnr': [], 'linear_local_ccm_ssim': [],
        'linear_local_ccm_lpips': [], 'linear_local_ccm_niqe': [],
        'linear_local_ccm_brisque': [], 'linear_local_ccm_noise_level': [],
        'dark_psnr': [], 'dark_ssim': [], 'dark_lpips': [],
        'dark_niqe': [], 'dark_brisque': [], 'dark_noise_level': [],
        'normal_niqe': [], 'normal_brisque': [], 'normal_noise_level': [],
    }


_IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.JPG', '.JPEG', '.bmp', '.BMP')


def _read_rgb(path: Optional[str]):
    if path is None or not os.path.exists(path):
        return None
    img = cv2.imread(path)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _unique_keep_order(values):
    seen = set()
    ordered = []
    for value in values:
        if value is None or value in seen:
            continue
        ordered.append(value)
        seen.add(value)
    return ordered


def _candidate_image_ids(img_id, img_path=''):
    candidates = [str(img_id)]
    try:
        int_id = int(str(img_id))
        candidates.append(str(int_id))
        if 'lod' in str(img_path).lower():
            candidates.append(str(int_id - 1))
    except (TypeError, ValueError):
        pass
    return _unique_keep_order(candidates)


def _find_image_by_id(root, img_id):
    if root is None:
        return None
    for candidate_id in _candidate_image_ids(img_id):
        for ext in _IMAGE_EXTS:
            path = os.path.join(root, f'{candidate_id}{ext}')
            if os.path.exists(path):
                return path
    return None


def _find_reference_image(root, img_id, img_path):
    if root is None:
        return None
    for candidate_id in _candidate_image_ids(img_id, img_path):
        found = _find_image_by_id(root, candidate_id)
        if found is not None:
            return found
    return None


def _resolve_lod_pair_paths(img_path, normal_image_root, dark_image_root):
    img_id = os.path.splitext(os.path.basename(img_path))[0]
    normal_path = _find_reference_image(normal_image_root, img_id, img_path)
    dark_path = _find_reference_image(dark_image_root, img_id, img_path)
    return img_id, normal_path, dark_path


def _quality_rgb_tensor(img_tensor: torch.Tensor):
    """Convert CHW image-like tensors to 3-channel RGB for IQA metrics."""
    if img_tensor is None or img_tensor.dim() != 3:
        return img_tensor

    channels = img_tensor.size(0)
    if channels == 3:
        return img_tensor
    if channels == 4:
        return torch.stack([
            img_tensor[0],
            img_tensor[[1, 3]].mean(dim=0),
            img_tensor[2],
        ], dim=0)
    if channels == 1:
        return img_tensor.repeat(3, 1, 1)
    if channels > 3:
        return img_tensor[:3]
    raise ValueError(
        f'Quality metrics require at least 3 channels, got {channels}')


def _numpy_to_rgb_uint8(img_numpy):
    img_numpy = np.asarray(img_numpy)
    if img_numpy.ndim == 2:
        img_numpy = np.stack([img_numpy] * 3, axis=-1)
    if img_numpy.shape[-1] == 4:
        img_float = img_numpy.astype(np.float32)
        img_numpy = np.stack([
            img_float[..., 0],
            0.5 * (img_float[..., 1] + img_float[..., 3]),
            img_float[..., 2],
        ], axis=-1)
    elif img_numpy.shape[-1] > 3:
        img_numpy = img_numpy[..., :3]

    if img_numpy.dtype != np.uint8:
        max_val = float(np.nanmax(img_numpy)) if img_numpy.size else 1.0
        if max_val <= 1.0:
            img_numpy = img_numpy * 255.0
        img_numpy = img_numpy.clip(0, 255).astype(np.uint8)
    return img_numpy


def _tensor_to_uint8_hwc(img_tensor: torch.Tensor):
    img_tensor = _quality_rgb_tensor(img_tensor)
    img_np = img_tensor.permute(1, 2, 0).detach().cpu().numpy()
    return _numpy_to_rgb_uint8(img_np)


def _compute_no_ref_metrics(img_tensor, img_numpy, niqe_metric):
    metrics = {}
    img_tensor = _quality_rgb_tensor(img_tensor).clip(0, 1)
    img_numpy = _numpy_to_rgb_uint8(img_numpy)

    if niqe_metric is not None:
        try:
            metrics['niqe'] = float(niqe_metric(img_tensor.unsqueeze(0)).item())
        except Exception as exc:
            print(f'Warning: Failed to calculate NIQE: {exc}')
            metrics['niqe'] = np.nan
    else:
        metrics['niqe'] = np.nan

    if BRISQUE_AVAILABLE:
        try:
            metrics['brisque'] = float(
                brisque(img_tensor.unsqueeze(0),
                        data_range=1.0,
                        reduction='mean').item())
        except Exception as exc:
            print(f'Warning: Failed to calculate BRISQUE: {exc}')
            metrics['brisque'] = np.nan
    else:
        metrics['brisque'] = np.nan

    try:
        img_float = img_numpy.astype(np.float32) / 255.0
        metrics['noise_level'] = float(noise_estimate(
            img_float, pch_size=8)) * 255.0
    except Exception as exc:
        print(f'Warning: Failed to calculate Noise Level: {exc}')
        metrics['noise_level'] = np.nan

    return metrics


def calculate_numpy_image_quality_metrics(img,
                                          niqe_metric=None,
                                          device=None):
    """Calculate BRISQUE, NIQE and noise level for an RGB numpy image."""
    if img is None:
        return {}
    img_numpy = _numpy_to_rgb_uint8(img)
    img_tensor = torch.from_numpy(img_numpy).float().permute(2, 0, 1) / 255.0
    if device is not None:
        img_tensor = img_tensor.to(device)
    return _compute_no_ref_metrics(img_tensor, img_numpy, niqe_metric)


def calculate_enhancement_quality_metrics(
        enhanced_img: torch.Tensor,
        img_path: str,
        ori_shape=None,
        img_shape=None,
        normal_image_root=None,
        dark_image_root=None,
        linear_enhanced_img: Optional[torch.Tensor] = None,
        linear_local_ccm_img: Optional[torch.Tensor] = None,
        lpips_net=None,
        niqe_metric=None,
        metrics_accumulator: Optional[Dict[str, list]] = None,
        visualize_quality_metrics: bool = False,
        quality_metrics_vis_dir: Optional[str] = None,
        visualize_quality_metrics_fn: Optional[Callable] = None):
    """Calculate PSNR/SSIM/LPIPS/NIQE/BRISQUE/noise on the visualized image."""
    del ori_shape
    img_id, normal_path, dark_path = _resolve_lod_pair_paths(
        img_path, normal_image_root, dark_image_root)

    normal_img = _read_rgb(normal_path)
    dark_img = _read_rgb(dark_path)
    error = None
    if normal_image_root is not None and normal_img is None:
        error = 'GT image not found'
    if dark_image_root is not None and dark_img is None:
        error = 'Dark image not found'

    if img_shape is not None:
        h_valid, w_valid = img_shape[:2]
        enhanced_img = enhanced_img[:, :h_valid, :w_valid]
        if linear_enhanced_img is not None:
            linear_enhanced_img = linear_enhanced_img[:, :h_valid, :w_valid]
        if linear_local_ccm_img is not None:
            linear_local_ccm_img = linear_local_ccm_img[:, :h_valid, :w_valid]

    _, h_enhanced, w_enhanced = enhanced_img.shape
    enhanced_clean = _tensor_to_uint8_hwc(enhanced_img)
    enhanced_metric_size = enhanced_clean.copy()

    linear_clean = None
    linear_metric_size = None
    if linear_enhanced_img is not None:
        linear_clean = _tensor_to_uint8_hwc(linear_enhanced_img)
        linear_metric_size = linear_clean.copy()

    linear_local_ccm_clean = None
    linear_local_ccm_metric_size = None
    if linear_local_ccm_img is not None:
        linear_local_ccm_clean = _tensor_to_uint8_hwc(linear_local_ccm_img)
        linear_local_ccm_metric_size = linear_local_ccm_clean.copy()

    normal_img_resized = None
    dark_img_resized = None
    if normal_img is not None:
        normal_img_resized = cv2.resize(
            normal_img, (w_enhanced, h_enhanced),
            interpolation=cv2.INTER_AREA)
    if dark_img is not None:
        dark_img_resized = cv2.resize(
            dark_img, (w_enhanced, h_enhanced),
            interpolation=cv2.INTER_AREA)

    images_data = {
        'enhanced': {
            'tensor': enhanced_img,
            'numpy': enhanced_clean,
            'is_gt': False
        },
    }
    if dark_img_resized is not None:
        dark_tensor = torch.from_numpy(dark_img_resized).float().permute(
            2, 0, 1).to(enhanced_img.device) / 255.0
        images_data['dark'] = {
            'tensor': dark_tensor,
            'numpy': dark_img_resized,
            'is_gt': False
        }
    if normal_img_resized is not None:
        normal_tensor = torch.from_numpy(normal_img_resized).float().permute(
            2, 0, 1).to(enhanced_img.device) / 255.0
        images_data['normal'] = {
            'tensor': normal_tensor,
            'numpy': normal_img_resized,
            'is_gt': True
        }
    else:
        normal_tensor = None

    if linear_enhanced_img is not None and linear_clean is not None:
        images_data['linear'] = {
            'tensor': linear_enhanced_img,
            'numpy': linear_clean,
            'is_gt': False
        }
    if linear_local_ccm_img is not None and linear_local_ccm_clean is not None:
        images_data['linear_local_ccm'] = {
            'tensor': linear_local_ccm_img,
            'numpy': linear_local_ccm_clean,
            'is_gt': False
        }

    all_metrics = {name: {} for name in images_data}
    gt_lpips = normal_tensor.unsqueeze(0) * 2 - 1 if normal_tensor is not None else None
    gt_gray = (cv2.cvtColor(normal_img_resized, cv2.COLOR_RGB2GRAY)
               if normal_img_resized is not None else None)

    for name, data in images_data.items():
        img_tensor = _quality_rgb_tensor(data['tensor']).clip(0, 1)
        img_numpy = _numpy_to_rgb_uint8(data['numpy'])
        metrics = all_metrics[name]

        if not data['is_gt']:
            if normal_img_resized is not None:
                metrics['psnr'] = float(cv2.PSNR(normal_img_resized, img_numpy))
                try:
                    from skimage.metrics import structural_similarity
                    img_gray = cv2.cvtColor(img_numpy, cv2.COLOR_RGB2GRAY)
                    metrics['ssim'] = float(
                        structural_similarity(gt_gray, img_gray,
                                              data_range=255))
                except Exception as exc:
                    print(f'Warning: Failed to calculate SSIM: {exc}')
                    metrics['ssim'] = np.nan
                if lpips_net is not None and gt_lpips is not None:
                    img_lpips = img_tensor.unsqueeze(0) * 2 - 1
                    metrics['lpips'] = float(
                        lpips_net(img_lpips, gt_lpips).item())
                else:
                    metrics['lpips'] = 0.0
            else:
                metrics['psnr'] = 0.0
                metrics['ssim'] = 0.0
                metrics['lpips'] = 0.0

        metrics.update(_compute_no_ref_metrics(img_tensor, img_numpy,
                                               niqe_metric))

        if metrics_accumulator is not None:
            for metric_name, value in metrics.items():
                acc_key = f'{name}_{metric_name}'
                if acc_key in metrics_accumulator:
                    metrics_accumulator[acc_key].append(value)

        if (visualize_quality_metrics and name == 'enhanced'
                and visualize_quality_metrics_fn is not None):
            try:
                analysis_data, save_path = visualize_quality_metrics_fn(
                    img_tensor,
                    img_numpy,
                    niqe_metric,
                    img_id=f'{img_id}_{name}',
                    save_dir=quality_metrics_vis_dir)
                metrics['quality_analysis'] = {
                    'brisque_mscn_std': float(np.std(
                        analysis_data['brisque']['intermediate_scales'][0]
                        ['mscn'])),
                    'niqe_mscn_std': float(
                        np.std(analysis_data['niqe']['mscn'])),
                    'noise_map_mean': float(
                        analysis_data['noise']['noise_map'].mean())
                    if 'noise_map' in analysis_data['noise'] else 0.0,
                    'analysis_path': save_path
                }
            except Exception as exc:
                print(
                    'Warning: Failed to generate quality metrics '
                    f'visualization: {exc}')

    enhanced_metrics = all_metrics.get('enhanced', {})
    dark_metrics = all_metrics.get('dark', {})
    normal_metrics = all_metrics.get('normal', {})
    linear_metrics = all_metrics.get('linear', {})
    linear_local_ccm_metrics = all_metrics.get('linear_local_ccm', {})

    if dark_img is not None:
        target_size = (dark_img.shape[1], dark_img.shape[0])
        enhanced_clean = cv2.resize(enhanced_clean, target_size,
                                    interpolation=cv2.INTER_CUBIC)
        if linear_clean is not None:
            linear_clean = cv2.resize(linear_clean, target_size,
                                      interpolation=cv2.INTER_CUBIC)
        if linear_local_ccm_clean is not None:
            linear_local_ccm_clean = cv2.resize(
                linear_local_ccm_clean, target_size,
                interpolation=cv2.INTER_CUBIC)
        if dark_img_resized is not None:
            dark_img = cv2.resize(dark_img_resized, target_size,
                                  interpolation=cv2.INTER_CUBIC)
        if normal_img_resized is not None:
            normal_img = cv2.resize(normal_img_resized, target_size,
                                    interpolation=cv2.INTER_CUBIC)

    result = {
        'psnr': enhanced_metrics.get('psnr', 0.0),
        'ssim': enhanced_metrics.get('ssim', 0.0),
        'lpips': enhanced_metrics.get('lpips', 0.0),
        'niqe': enhanced_metrics.get('niqe', np.nan),
        'brisque': enhanced_metrics.get('brisque', np.nan),
        'pred_enh_noise_level': enhanced_metrics.get('noise_level', np.nan),
        'enhanced_metrics': enhanced_metrics,
        'linear_metrics': linear_metrics,
        'linear_local_ccm_metrics': linear_local_ccm_metrics,
        'dark_metrics': dark_metrics,
        'normal_metrics': normal_metrics,
        'defaultISP_noise_level': normal_metrics.get('noise_level', np.nan),
        'dark_noise_level': dark_metrics.get('noise_level', np.nan),
        'quality_img_id': img_id,
        'enhanced_img_metric_size': enhanced_metric_size,
        'linear_enhanced_img_metric_size': linear_metric_size,
        'linear_local_ccm_img_metric_size': linear_local_ccm_metric_size,
        'enhanced_img': enhanced_clean,
        'linear_enhanced_img': linear_clean,
        'linear_local_ccm_img': linear_local_ccm_clean,
        'normal_img': normal_img,
        'dark_img': dark_img,
    }
    if error is not None:
        result['error'] = error
    return result


def print_quality_metrics_stats(metrics_accumulator,
                                image_types=None,
                                metric_types=None,
                                stats=('mean', 'std')):
    if image_types is None:
        image_types = [
            ('Dark', 'dark'),
            ('DefaultISP', 'normal'),
            ('Linear Local CCM', 'linear_local_ccm'),
            ('Linear Enhanced', 'linear'),
            ('Nonlinear Enhanced', 'enhanced'),
        ]
    if metric_types is None:
        metric_types = ['niqe', 'brisque', 'noise_level']

    num_images = max((len(v) for v in metrics_accumulator.values()),
                     default=0)
    if num_images == 0:
        return

    name_w = 20
    col_w = 10

    def _get_val(prefix, metric):
        vals = metrics_accumulator.get(f'{prefix}_{metric}', [])
        return vals if len(vals) > 0 else None

    def _fmt(v, w=col_w):
        return f'{v:{w}.4f}' if v is not None else '-'.center(w)

    header = f"{'Image Type':<{name_w}}"
    sep = '-' * name_w
    for metric_name in metric_types:
        header += f" | {metric_name.upper():^{col_w}}"
        sep += '-+-' + '-' * col_w

    msg = f"\n{'=' * len(sep)}\n[Current Image #{num_images}]\n{header}\n{sep}"
    for disp_name, prefix in image_types:
        row = f'{disp_name:<{name_w}}'
        for metric_name in metric_types:
            vals = _get_val(prefix, metric_name)
            row += f' | {_fmt(vals[-1] if vals is not None else None)}'
        msg += f'\n{row}'

    stat_funcs = {
        'mean': np.nanmean,
        'std': np.nanstd,
        'min': np.nanmin,
        'max': np.nanmax
    }
    sub_w = col_w
    total_sub_w = sub_w * len(stats) + len(stats) - 1
    header2 = f"\n{'-' * len(sep)}\n[Accumulated Stats - {num_images} images]\n"
    header2 += f"{'Image Type':<{name_w}}"
    sub_header = ' ' * name_w
    for metric_name in metric_types:
        header2 += f" | {metric_name.upper():^{total_sub_w}}"
        sub_header += ' | ' + ' '.join(f'{s:^{sub_w}}' for s in stats)

    msg += f'{header2}\n{sub_header}\n{sep}'
    for disp_name, prefix in image_types:
        row = f'{disp_name:<{name_w}}'
        for metric_name in metric_types:
            vals = _get_val(prefix, metric_name)
            if vals is not None:
                with np.errstate(all='ignore'):
                    parts = ' '.join(
                        f'{stat_funcs[s](vals):{sub_w}.4f}' for s in stats)
            else:
                parts = ' '.join('-'.center(sub_w) for _ in stats)
            row += f' | {parts}'
        msg += f'\n{row}'

    msg += f"\n{'=' * len(sep)}"
    print(msg)


def init_quality_metrics_for_backbone(module,
                                      calculate_perceptual_metrics=False,
                                      normal_image_root=None,
                                      dark_image_root=None,
                                      metrics_print_interval=5,
                                      device=None,
                                      use_lpips=False):
    calculate_perceptual_metrics = (
        calculate_perceptual_metrics
        or '--show-dir' in sys.argv
        or any('enhanced_img_metric_size' in arg for arg in sys.argv))
    module.calculate_perceptual_metrics = calculate_perceptual_metrics
    module.normal_image_root = normal_image_root
    module.dark_image_root = dark_image_root
    module.metrics_print_interval = metrics_print_interval
    module.metrics_accumulator = default_quality_metrics_accumulator()
    module.lpips_net = None
    module.niqe_metric = None
    module.quality_metrics_device = device
    module.quality_metrics_use_lpips = use_lpips
    module._quality_metrics_models_ready = False

    if not getattr(module, '_quality_metrics_atexit_registered', False):
        atexit.register(flush_quality_metrics_for_backbone, module)
        module._quality_metrics_atexit_registered = True


def ensure_quality_metric_models_for_backbone(module, device=None):
    if not getattr(module, 'calculate_perceptual_metrics', False):
        return
    if getattr(module, '_quality_metrics_models_ready', False):
        return
    if device is None:
        device = getattr(module, 'quality_metrics_device', None)
    if device is None:
        device = _module_device(module)
    lpips_net, niqe_metric = create_quality_metric_models(
        device=device,
        use_lpips=getattr(module, 'quality_metrics_use_lpips', False),
        use_niqe=True)
    object.__setattr__(module, 'lpips_net', lpips_net)
    object.__setattr__(module, 'niqe_metric', niqe_metric)
    module._quality_metrics_models_ready = True


def flush_quality_metrics_for_backbone(module):
    accumulator = getattr(module, 'metrics_accumulator', None)
    if not accumulator:
        return
    if any(len(values) > 0 for values in accumulator.values()):
        print_quality_metrics_stats(accumulator)


def _maybe_print_backbone_metrics(module):
    accumulator = getattr(module, 'metrics_accumulator', None)
    if not accumulator:
        return
    num_images = max((len(v) for v in accumulator.values()), default=0)
    if num_images == 0:
        return
    interval = getattr(module, 'metrics_print_interval', 0)
    if interval > 0 and (num_images == 1 or num_images % interval == 0):
        print_quality_metrics_stats(accumulator)


def _sample_img_path(data_sample):
    img_path = getattr(data_sample, 'img_path', None)
    if img_path is None and hasattr(data_sample, 'metainfo'):
        img_path = data_sample.metainfo.get('img_path', '')
    return img_path or ''


def _crop_tensor_to_sample_img_shape(img_tensor, data_sample):
    img_shape = data_sample.metainfo.get('img_shape', None)
    if img_shape is not None:
        h, w = img_shape[:2]
        img_tensor = img_tensor[:, :h, :w]
    return img_tensor


def _tensor_to_vis_uint8(img_tensor, data_sample=None):
    if img_tensor is None or img_tensor.dim() != 3 or img_tensor.size(0) < 3:
        return None
    if data_sample is not None:
        img_tensor = _crop_tensor_to_sample_img_shape(img_tensor, data_sample)
    return _tensor_to_uint8_hwc(img_tensor.detach().float().clip(0, 1))


def warn_missing_enhanced_output(module, reason=''):
    """Warn once when an enhanced/nonlinear output was requested but absent."""
    if getattr(module, '_missing_enhanced_output_warned', False):
        return
    module_name = module.__class__.__name__
    msg = (
        f'{module_name} did not produce a real enhanced/nonlinear image; '
        'skip enhanced image saving and enhanced quality metrics.')
    if reason:
        msg += f' {reason}'
    warnings.warn(msg)
    module._missing_enhanced_output_warned = True


def store_enhancement_quality_metrics_for_samples(
        module,
        batch_data_samples,
        enhanced_tensor,
        dark_tensor=None,
        linear_enhanced_tensor=None,
        linear_local_ccm_tensor=None,
        store_images=True):
    if (not getattr(module, 'calculate_perceptual_metrics', False)
            or batch_data_samples is None):
        return
    if enhanced_tensor is None:
        warn_missing_enhanced_output(
            module, 'The enhanced tensor passed to the metric helper is None.')
        return
    ensure_quality_metric_models_for_backbone(
        module, device=enhanced_tensor.device)

    for i, data_sample in enumerate(batch_data_samples):
        metrics = calculate_enhancement_quality_metrics(
            enhanced_tensor[i],
            _sample_img_path(data_sample),
            ori_shape=data_sample.metainfo.get('ori_shape', None),
            img_shape=data_sample.metainfo.get('img_shape', None),
            normal_image_root=getattr(module, 'normal_image_root', None),
            dark_image_root=getattr(module, 'dark_image_root', None),
            linear_enhanced_img=(linear_enhanced_tensor[i]
                                 if linear_enhanced_tensor is not None
                                 else None),
            linear_local_ccm_img=(linear_local_ccm_tensor[i]
                                  if linear_local_ccm_tensor is not None
                                  else None),
            lpips_net=getattr(module, 'lpips_net', None),
            niqe_metric=getattr(module, 'niqe_metric', None),
            metrics_accumulator=getattr(module, 'metrics_accumulator', None))

        if store_images and dark_tensor is not None and metrics.get(
                'dark_img') is None:
            metrics['dark_img'] = _tensor_to_vis_uint8(
                dark_tensor[i], data_sample)
        data_sample.set_metainfo(metrics)
        if 'error' in metrics:
            print(f"Warning: {metrics['error']} for image "
                  f"{_sample_img_path(data_sample)}")

    _maybe_print_backbone_metrics(module)


def store_tensor_quality_metrics_for_samples(module,
                                             batch_data_samples,
                                             image_tensor,
                                             prefix='enhanced',
                                             image_meta_key='enhanced_img'):
    is_enhanced_output = (
        prefix in ('enhanced', 'nonlinear')
        or image_meta_key in ('enhanced_img', 'enhanced_img_metric_size'))
    if (not getattr(module, 'calculate_perceptual_metrics', False)
            or batch_data_samples is None):
        return
    if image_tensor is None:
        if is_enhanced_output:
            warn_missing_enhanced_output(
                module, 'The image tensor passed to the metric helper is None.')
        return
    ensure_quality_metric_models_for_backbone(module, device=image_tensor.device)

    accumulator = getattr(module, 'metrics_accumulator', None)
    for i, data_sample in enumerate(batch_data_samples):
        img_np = _tensor_to_vis_uint8(image_tensor[i], data_sample)
        if img_np is None:
            continue
        metrics = calculate_numpy_image_quality_metrics(
            img_np,
            niqe_metric=getattr(module, 'niqe_metric', None),
            device=image_tensor.device)
        if accumulator is not None:
            for metric_name, value in metrics.items():
                key = f'{prefix}_{metric_name}'
                if key in accumulator:
                    accumulator[key].append(value)
        vis_meta = {
            f'{prefix}_metrics': metrics,
            image_meta_key: img_np,
            'quality_img_id': data_sample.metainfo.get('quality_img_id',
                                                       'unknown'),
        }
        if is_enhanced_output:
            vis_meta['enhanced_img_metric_size'] = img_np
        data_sample.set_metainfo(vis_meta)

    _maybe_print_backbone_metrics(module)


def _module_device(module, fallback=None):
    if fallback is not None:
        return fallback
    try:
        return next(module.parameters()).device
    except StopIteration:
        return 'cuda' if torch.cuda.is_available() else 'cpu'


def _load_sample_input_rgb_tensor(data_sample, device=None):
    img = _read_rgb(_sample_img_path(data_sample))
    if img is None:
        return None
    target_hw = _target_hw_from_sample(data_sample)
    if target_hw is not None and img.shape[:2] != target_hw:
        img = cv2.resize(
            img, (target_hw[1], target_hw[0]), interpolation=cv2.INTER_AREA)
    tensor = torch.from_numpy(img).float().permute(2, 0, 1) / 255.0
    return tensor.to(device) if device is not None else tensor


def store_input_image_quality_metrics_for_samples(module,
                                                  batch_data_samples,
                                                  image_tensor=None):
    """Treat the current RGB input image as the evaluated model output.

    This is for RGB baselines where the detector consumes the already-rendered
    image. The image is loaded from ``img_path`` so metrics are independent of
    detector-side normalization such as ImageNet mean/std.
    """
    if (not getattr(module, 'calculate_perceptual_metrics', False)
            or batch_data_samples is None):
        return

    fallback_device = image_tensor.device if image_tensor is not None else None
    device = _module_device(module, fallback=fallback_device)
    ensure_quality_metric_models_for_backbone(module, device=device)
    has_metrics = False

    for i, data_sample in enumerate(batch_data_samples):
        input_img = _load_sample_input_rgb_tensor(data_sample, device=device)
        if input_img is None:
            if image_tensor is None:
                print('Warning: input image not found for quality metrics: '
                      f'{_sample_img_path(data_sample)}')
                continue
            input_img = image_tensor[i]

        metrics = calculate_enhancement_quality_metrics(
            input_img,
            _sample_img_path(data_sample),
            ori_shape=data_sample.metainfo.get('ori_shape', None),
            img_shape=data_sample.metainfo.get('img_shape', None),
            normal_image_root=getattr(module, 'normal_image_root', None),
            dark_image_root=getattr(module, 'dark_image_root', None),
            lpips_net=getattr(module, 'lpips_net', None),
            niqe_metric=getattr(module, 'niqe_metric', None),
            metrics_accumulator=getattr(module, 'metrics_accumulator', None))
        data_sample.set_metainfo(metrics)
        if 'error' in metrics:
            print(f"Warning: {metrics['error']} for image "
                  f"{_sample_img_path(data_sample)}")
        has_metrics = True

    if has_metrics:
        _maybe_print_backbone_metrics(module)


def _target_hw_from_sample(data_sample):
    for key in ('ori_shape', 'img_shape'):
        shape = data_sample.metainfo.get(key, None)
        if shape is not None and len(shape) >= 2:
            return int(shape[0]), int(shape[1])
    return None


def store_reference_quality_metrics_for_samples(module,
                                                batch_data_samples,
                                                image_root=None,
                                                prefix='normal',
                                                image_meta_key='normal_img'):
    if (not getattr(module, 'calculate_perceptual_metrics', False)
            or batch_data_samples is None):
        return
    if prefix in ('enhanced', 'nonlinear') or image_meta_key.startswith(
            'enhanced'):
        warn_missing_enhanced_output(
            module, 'Reference images cannot be reported as enhanced output.')
        return
    device = _module_device(module)
    ensure_quality_metric_models_for_backbone(module, device=device)

    image_root = image_root or getattr(module, 'normal_image_root', None)
    accumulator = getattr(module, 'metrics_accumulator', None)
    for data_sample in batch_data_samples:
        img_id = data_sample.metainfo.get('img_id', None)
        if img_id is None:
            img_id = os.path.splitext(os.path.basename(
                _sample_img_path(data_sample)))[0]
        img = _read_rgb(_find_image_by_id(image_root, str(img_id)))
        if img is None:
            print(f'Warning: reference image not found for {img_id}')
            continue
        target_hw = _target_hw_from_sample(data_sample)
        if target_hw is not None and img.shape[:2] != target_hw:
            img = cv2.resize(img, (target_hw[1], target_hw[0]),
                             interpolation=cv2.INTER_CUBIC)
        metrics = calculate_numpy_image_quality_metrics(
            img,
            niqe_metric=getattr(module, 'niqe_metric', None),
            device=device)
        if accumulator is not None:
            for metric_name, value in metrics.items():
                key = f'{prefix}_{metric_name}'
                if key in accumulator:
                    accumulator[key].append(value)
        data_sample.set_metainfo({
            f'{prefix}_metrics': metrics,
            image_meta_key: img,
            'quality_img_id': str(img_id),
        })

    _maybe_print_backbone_metrics(module)
