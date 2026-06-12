#!/usr/bin/env python
"""Compare tensor distributions before and after the RAW ISP front-end.

The script samples the same NightCity split from two configs:

1. a baseline config whose preprocessed input is fed directly to Swin
2. an ISP config whose RAW input is enhanced before Swin

It writes channel-wise statistics and visualizations that make distribution
shifts easy to inspect.
"""

import argparse
import copy
import csv
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import cv2
from mmengine.config import Config
from mmengine.registry import init_default_scope
from mmengine.runner import load_checkpoint


def setup_repo_paths(repo_root: Path) -> None:
    os.environ.setdefault('MMDET_LIGHT_IMPORT', '1')
    for rel in ('mmsegmentation_github', 'mmdetection_github'):
        path = str(repo_root / rel)
        if path not in sys.path:
            sys.path.insert(0, path)


def register_modules() -> None:
    import mmseg.datasets  # noqa: F401
    import mmseg.models  # noqa: F401

    try:
        import kornia  # noqa: F401
    except ImportError:
        # The ISP loss utilities import kornia at module import time, but this
        # distribution script never evaluates the ISP losses. A small stub keeps
        # forward-only statistics usable in lightweight environments.
        import types

        sys.modules['kornia'] = types.ModuleType('kornia')

    import mmseg.models.backbones.darkisp_raw_mit  # noqa: F401
    import mmseg.models.backbones.darkisp_raw_dtp_swin  # noqa: F401
    import mmseg.models.segmentors.raw_encoder_decoder  # noqa: F401

    init_default_scope('mmseg')


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='Compare distributions of tensors fed to Swin.')
    parser.add_argument(
        '--baseline-config',
        default='mmsegmentation_github/configs/NightCity/'
        'swin_base_upernet_NightCity_dark_npz.py',
        help='Config for the no-ISP baseline.')
    parser.add_argument(
        '--isp-config',
        default='mmsegmentation_github/configs/NightCity/'
        'yyx_NightCity_SwinTransformer_denoise_n2s_aug_UperHead.py',
        help='Config for RAWEncoderDecoder + ISP + Swin.')
    parser.add_argument(
        '--baseline-checkpoint',
        default=None,
        help='Optional baseline checkpoint. Not required for input stats.')
    parser.add_argument(
        '--isp-checkpoint',
        default=None,
        help='Optional ISP model checkpoint. If omitted, config init weights are used.')
    parser.add_argument(
        '--split',
        default='val',
        choices=('train', 'val', 'test'),
        help='Dataset split from each config.')
    parser.add_argument(
        '--num-samples',
        type=int,
        default=64,
        help='Number of dataset items to sample.')
    parser.add_argument(
        '--start-index',
        type=int,
        default=0,
        help='First dataset index to sample.')
    parser.add_argument(
        '--sample-stride',
        type=int,
        default=1,
        help='Stride between sampled dataset indices.')
    parser.add_argument(
        '--pixels-per-channel',
        type=int,
        default=20000,
        help='Max pixels kept per channel per image for quantiles and plots.')
    parser.add_argument(
        '--device',
        default='cuda:0' if torch.cuda.is_available() else 'cpu',
        help='Device for ISP forward.')
    parser.add_argument(
        '--out-dir',
        default='work_dirs/swin_input_distribution',
        help='Directory for CSV/JSON/PNG outputs.')
    parser.add_argument(
        '--seed',
        type=int,
        default=0,
        help='Random seed for pixel subsampling.')
    parser.add_argument(
        '--keep-swin-init',
        action='store_true',
        help='Keep Swin init_cfg. By default it is disabled because Swin weights '
        'do not affect the tensor entering Swin.')
    parser.add_argument(
        '--default-isp-root',
        default=None,
        help='Directory containing default ISP RGB pngs. Defaults to '
        'model.backbone.normal_image_root from the ISP config.')
    parser.add_argument(
        '--dark-rgb-root',
        default=None,
        help='Directory containing dark RGB pngs. Defaults to '
        'model.backbone.dark_image_root from the ISP config.')
    parser.add_argument(
        '--no-reference-rgb',
        action='store_true',
        help='Disable loading defaultISP/dark RGB reference images.')
    parser.add_argument(
        '--preview-count',
        type=int,
        default=8,
        help='Number of dark/default/enhanced image preview triplets to save.')
    return parser.parse_args()


class ChannelStats:
    def __init__(self, channels: int, pixels_per_channel: int, seed: int):
        self.channels = channels
        self.pixels_per_channel = pixels_per_channel
        self.generator = torch.Generator(device='cpu')
        self.generator.manual_seed(seed)
        self.count = np.zeros(channels, dtype=np.int64)
        self.sum = np.zeros(channels, dtype=np.float64)
        self.sumsq = np.zeros(channels, dtype=np.float64)
        self.min = np.full(channels, np.inf, dtype=np.float64)
        self.max = np.full(channels, -np.inf, dtype=np.float64)
        self.lt0 = np.zeros(channels, dtype=np.int64)
        self.gt1 = np.zeros(channels, dtype=np.int64)
        self.abs_gt3 = np.zeros(channels, dtype=np.int64)
        self.samples = [[] for _ in range(channels)]
        self.image_means = []

    def update(self, tensor: torch.Tensor) -> None:
        tensor = tensor.detach().float().cpu()
        if tensor.ndim == 3:
            tensor = tensor.unsqueeze(0)
        if tensor.ndim != 4:
            raise ValueError(f'Expected NCHW/CHW tensor, got {tuple(tensor.shape)}')
        if tensor.size(1) != self.channels:
            raise ValueError(
                f'Channel mismatch: stats has {self.channels}, '
                f'tensor has {tensor.size(1)}')

        self.image_means.extend(
            tensor.flatten(2).mean(dim=2).numpy().astype(np.float64).tolist())

        for c in range(self.channels):
            values = tensor[:, c].reshape(-1)
            n = values.numel()
            if n == 0:
                continue
            values64 = values.to(torch.float64)
            self.count[c] += n
            self.sum[c] += values64.sum().item()
            self.sumsq[c] += (values64 * values64).sum().item()
            self.min[c] = min(self.min[c], values64.min().item())
            self.max[c] = max(self.max[c], values64.max().item())
            self.lt0[c] += (values < 0).sum().item()
            self.gt1[c] += (values > 1).sum().item()
            self.abs_gt3[c] += (values.abs() > 3).sum().item()

            keep = min(self.pixels_per_channel, n)
            if keep < n:
                idx = torch.randint(
                    n, (keep,), generator=self.generator, device='cpu')
                values = values[idx]
            self.samples[c].append(values.numpy().astype(np.float32))

    def sample_array(self, channel: int) -> np.ndarray:
        if not self.samples[channel]:
            return np.empty((0,), dtype=np.float32)
        return np.concatenate(self.samples[channel], axis=0)

    def rows(self, tensor_name: str):
        rows = []
        quantile_points = OrderedDict([
            ('q001', 0.001),
            ('q01', 0.01),
            ('q05', 0.05),
            ('q25', 0.25),
            ('q50', 0.50),
            ('q75', 0.75),
            ('q95', 0.95),
            ('q99', 0.99),
            ('q999', 0.999),
        ])
        for c in range(self.channels):
            count = max(int(self.count[c]), 1)
            mean = self.sum[c] / count
            var = max(self.sumsq[c] / count - mean * mean, 0.0)
            samples = self.sample_array(c)
            quantiles = {
                name: float(np.quantile(samples, q)) if samples.size else np.nan
                for name, q in quantile_points.items()
            }
            row = dict(
                tensor=tensor_name,
                channel=c,
                count=int(self.count[c]),
                mean=float(mean),
                std=float(np.sqrt(var)),
                min=float(self.min[c]),
                max=float(self.max[c]),
                frac_lt0=float(self.lt0[c] / count),
                frac_gt1=float(self.gt1[c] / count),
                frac_abs_gt3=float(self.abs_gt3[c] / count),
            )
            row.update(quantiles)
            rows.append(row)
        return rows


class StatsBank:
    def __init__(self, pixels_per_channel: int, seed: int):
        self.pixels_per_channel = pixels_per_channel
        self.seed = seed
        self.stats = OrderedDict()

    def update(self, name: str, tensor: torch.Tensor) -> None:
        if tensor.ndim == 3:
            channels = tensor.size(0)
        elif tensor.ndim == 4:
            channels = tensor.size(1)
        else:
            raise ValueError(f'{name}: expected NCHW/CHW, got {tuple(tensor.shape)}')
        if name not in self.stats:
            self.stats[name] = ChannelStats(
                channels, self.pixels_per_channel, self.seed + len(self.stats))
        self.stats[name].update(tensor)

    def all_rows(self):
        rows = []
        for name, stat in self.stats.items():
            rows.extend(stat.rows(name))
        return rows


def dataloader_dataset_cfg(cfg: Config, split: str):
    key = {
        'train': 'train_dataloader',
        'val': 'val_dataloader',
        'test': 'test_dataloader',
    }[split]
    return copy.deepcopy(cfg[key]['dataset'])


def build_dataset(cfg: Config, split: str):
    from mmseg.registry import DATASETS

    return DATASETS.build(dataloader_dataset_cfg(cfg, split))


def build_preprocessor(cfg: Config, device: torch.device):
    from mmseg.registry import MODELS

    preprocessor = MODELS.build(copy.deepcopy(cfg.model.data_preprocessor))
    return preprocessor.to(device)


def disable_swin_init(model_cfg) -> None:
    backbone = model_cfg.get('backbone', {})
    if 'swin_backbone' in backbone:
        backbone['swin_backbone']['init_cfg'] = None


def build_isp_model(cfg: Config, device: torch.device, keep_swin_init: bool):
    from mmseg.registry import MODELS

    model_cfg = copy.deepcopy(cfg.model)
    if not keep_swin_init:
        disable_swin_init(model_cfg)
    model = MODELS.build(model_cfg)
    model.init_weights()
    model.to(device)
    model.eval()
    return model


def maybe_load_checkpoint(model, checkpoint: str, device: torch.device) -> None:
    if checkpoint:
        try:
            load_checkpoint(model, checkpoint, map_location=device)
            return
        except Exception as exc:
            if 'Weights only load failed' not in str(exc):
                raise
            ckpt = torch.load(
                checkpoint, map_location=device, weights_only=False)
            state_dict = ckpt.get('state_dict', ckpt)
            missing, unexpected = model.load_state_dict(state_dict, strict=False)
            print(
                f'Loaded legacy checkpoint with weights_only=False: {checkpoint}')
            print(
                f'  missing keys: {len(missing)}, unexpected keys: {len(unexpected)}')


def make_batch(item: dict, device: torch.device) -> dict:
    return dict(
        inputs=[item['inputs'].to(device)],
        data_samples=[item['data_samples']])


def collect_baseline_tensor(item: dict, preprocessor, device: torch.device):
    batch = preprocessor(make_batch(item, device), training=False)
    return batch['inputs']


def collect_isp_tensors(item: dict, model, device: torch.device):
    batch = model.data_preprocessor(make_batch(item, device), training=False)
    raw_batch = batch['inputs']
    data_samples = batch['data_samples']
    raw_to_isp, metainfo = model._preprocess_raw(raw_batch, data_samples)
    model.backbone.skip_isp_loss = True
    enhanced = model.backbone._forward_enhance_only(
        raw_to_isp, batch_data_samples=data_samples, metainfo=metainfo)

    if getattr(model.backbone, 'normalize_enhanced', True):
        swin_input = model.backbone._norm_std2imnet(enhanced)
        mean = model.backbone._imnet_mean
        std = model.backbone._imnet_std
        swin_input_no_clamp = (enhanced * 255.0 - mean) / std
    else:
        swin_input = enhanced
        swin_input_no_clamp = enhanced

    return OrderedDict([
        ('isp_raw_after_black_white_and_ratio', raw_to_isp),
        ('isp_enhanced_rgb_before_swin_norm', enhanced),
        ('isp_enhanced_rgb_clamped_0_1', enhanced.clamp(0.0, 1.0)),
        ('isp_swin_input', swin_input),
        ('isp_swin_input_no_clamp_guard', swin_input_no_clamp),
    ])


def image_roots_from_cfg(cfg: Config, args: argparse.Namespace):
    backbone = cfg.model.get('backbone', {})
    default_root = args.default_isp_root or backbone.get('normal_image_root')
    dark_root = args.dark_rgb_root or backbone.get('dark_image_root')
    return default_root, dark_root


def resolve_image_path(root: str, raw_img_path: str) -> Path:
    stem = Path(raw_img_path).stem
    root_path = Path(root)
    for suffix in ('.png', '.jpg', '.jpeg', '.tif', '.tiff'):
        path = root_path / f'{stem}{suffix}'
        if path.exists():
            return path
    raise FileNotFoundError(f'Cannot find reference RGB image for {raw_img_path} in {root}')


def load_rgb_tensor(path: Path, device: torch.device) -> torch.Tensor:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f'Failed to read image: {path}')
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    tensor = torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0)
    return tensor.to(device)


def imagenet_norm(rgb: torch.Tensor, model) -> torch.Tensor:
    mean = model.backbone._imnet_mean.to(rgb.device)
    std = model.backbone._imnet_std.to(rgb.device)
    return (rgb.clamp(0.0, 1.0) * 255.0 - mean) / std


def collect_reference_rgb_tensors(item: dict, model, default_root: str,
                                  dark_root: str, device: torch.device):
    img_path = item['data_samples'].metainfo['img_path']
    tensors = OrderedDict()
    if dark_root:
        dark = load_rgb_tensor(resolve_image_path(dark_root, img_path), device)
        tensors['dark_rgb_0_1'] = dark
        tensors['dark_rgb_swin_norm'] = imagenet_norm(dark, model)
    if default_root:
        default = load_rgb_tensor(resolve_image_path(default_root, img_path), device)
        tensors['default_isp_rgb_0_1'] = default
        tensors['default_isp_swin_norm'] = imagenet_norm(default, model)
    return tensors


def sample_indices(length: int, start: int, stride: int, num_samples: int):
    indices = []
    idx = start
    while idx < length and len(indices) < num_samples:
        indices.append(idx)
        idx += stride
    return indices


def write_csv(rows, path: Path) -> None:
    fieldnames = [
        'tensor', 'channel', 'count', 'mean', 'std', 'min', 'q001', 'q01',
        'q05', 'q25', 'q50', 'q75', 'q95', 'q99', 'q999', 'max',
        'frac_lt0', 'frac_gt1', 'frac_abs_gt3'
    ]
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(rows, path: Path, meta: dict) -> None:
    payload = dict(meta=meta, stats=rows)
    path.write_text(json.dumps(payload, indent=2), encoding='utf-8')


def plot_histograms(bank: StatsBank, out_dir: Path) -> None:
    for name, stat in bank.stats.items():
        fig, axes = plt.subplots(
            stat.channels, 1, figsize=(8, 2.4 * stat.channels), squeeze=False)
        for c in range(stat.channels):
            ax = axes[c, 0]
            values = stat.sample_array(c)
            if values.size:
                ax.hist(values, bins=100, density=True, alpha=0.8)
            ax.set_title(f'{name} / channel {c}')
            ax.set_xlabel('value')
            ax.set_ylabel('density')
            ax.grid(alpha=0.2)
        fig.tight_layout()
        fig.savefig(out_dir / f'hist_{name}.png', dpi=150)
        plt.close(fig)


def plot_swin_overlay(bank: StatsBank, out_dir: Path) -> None:
    names = [n for n in ('baseline_swin_input', 'isp_swin_input',
                         'isp_swin_input_no_clamp_guard') if n in bank.stats]
    if len(names) < 2:
        return
    channels = max(bank.stats[n].channels for n in names)
    fig, axes = plt.subplots(channels, 1, figsize=(9, 2.5 * channels), squeeze=False)
    for c in range(channels):
        ax = axes[c, 0]
        for name in names:
            stat = bank.stats[name]
            if c >= stat.channels:
                continue
            values = stat.sample_array(c)
            if values.size:
                ax.hist(values, bins=120, density=True, histtype='step',
                        linewidth=1.5, label=name)
        ax.set_title(f'Swin input overlay / channel {c}')
        ax.set_xlabel('value')
        ax.set_ylabel('density')
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / 'hist_compare_swin_inputs.png', dpi=150)
    plt.close(fig)


def plot_rgb_overlay(bank: StatsBank, out_dir: Path) -> None:
    names = [
        name for name in ('dark_rgb_0_1', 'default_isp_rgb_0_1',
                          'isp_enhanced_rgb_before_swin_norm',
                          'isp_enhanced_rgb_clamped_0_1')
        if name in bank.stats
    ]
    if len(names) < 2:
        return
    channels = max(bank.stats[n].channels for n in names)
    fig, axes = plt.subplots(channels, 1, figsize=(9, 2.5 * channels), squeeze=False)
    for c in range(channels):
        ax = axes[c, 0]
        for name in names:
            stat = bank.stats[name]
            if c >= stat.channels:
                continue
            values = stat.sample_array(c)
            if values.size:
                ax.hist(values, bins=120, range=(0.0, 1.0), density=True,
                        histtype='step', linewidth=1.5, label=name)
        ax.set_title(f'RGB [0,1] overlay / channel {c}')
        ax.set_xlabel('value')
        ax.set_ylabel('density')
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / 'hist_compare_reference_rgb_0_1.png', dpi=150)
    plt.close(fig)


def to_rgb_image(tensor: torch.Tensor) -> np.ndarray:
    tensor = tensor.detach().float().cpu()
    if tensor.ndim == 4:
        tensor = tensor[0]
    return tensor[:3].permute(1, 2, 0).numpy().clip(0.0, 1.0)


def save_rgb_preview(name: str, dark: torch.Tensor, default: torch.Tensor,
                     enhanced: torch.Tensor, out_dir: Path) -> None:
    preview_dir = out_dir / 'image_previews'
    preview_dir.mkdir(parents=True, exist_ok=True)
    items = [
        ('dark_rgb', dark),
        ('default_isp', default),
        ('enhanced', enhanced),
    ]
    fig, axes = plt.subplots(1, len(items), figsize=(12, 4), squeeze=False)
    for ax, (title, tensor) in zip(axes[0], items):
        ax.imshow(to_rgb_image(tensor))
        ax.set_title(title)
        ax.axis('off')
    fig.suptitle(name)
    fig.tight_layout()
    safe_name = name.replace('/', '_').replace('\\', '_')
    fig.savefig(preview_dir / f'{safe_name}.png', dpi=120)
    plt.close(fig)


def plot_mean_std(rows, out_dir: Path) -> None:
    labels = [f"{r['tensor']}\nch{r['channel']}" for r in rows]
    means = [r['mean'] for r in rows]
    stds = [r['std'] for r in rows]
    x = np.arange(len(rows))
    fig, ax1 = plt.subplots(figsize=(max(12, len(rows) * 0.55), 5))
    ax1.bar(x - 0.2, means, width=0.4, label='mean')
    ax1.bar(x + 0.2, stds, width=0.4, label='std')
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=75, ha='right')
    ax1.grid(axis='y', alpha=0.2)
    ax1.legend()
    fig.tight_layout()
    fig.savefig(out_dir / 'channel_mean_std.png', dpi=150)
    plt.close(fig)


def plot_boxplot(bank: StatsBank, out_dir: Path) -> None:
    data = []
    labels = []
    for name, stat in bank.stats.items():
        for c in range(stat.channels):
            values = stat.sample_array(c)
            if values.size:
                data.append(values)
                labels.append(f'{name}\nch{c}')
    if not data:
        return
    fig, ax = plt.subplots(figsize=(max(12, len(data) * 0.55), 5))
    try:
        ax.boxplot(data, tick_labels=labels, showfliers=False)
    except TypeError:
        ax.boxplot(data, labels=labels, showfliers=False)
    ax.set_ylabel('value')
    ax.tick_params(axis='x', labelrotation=75)
    ax.grid(axis='y', alpha=0.2)
    fig.tight_layout()
    fig.savefig(out_dir / 'boxplot_all_tensors.png', dpi=150)
    plt.close(fig)


def plot_rgb_mean_scatter(bank: StatsBank, out_dir: Path) -> None:
    names = [
        name for name, stat in bank.stats.items()
        if stat.channels == 3 and len(stat.image_means) > 0
    ]
    if not names:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), squeeze=False)
    for name in names:
        arr = np.asarray(bank.stats[name].image_means, dtype=np.float64)
        axes[0, 0].scatter(arr[:, 0], arr[:, 1], s=14, alpha=0.5, label=name)
        axes[0, 1].scatter(arr[:, 0], arr[:, 2], s=14, alpha=0.5, label=name)
    axes[0, 0].set_xlabel('channel 0 mean')
    axes[0, 0].set_ylabel('channel 1 mean')
    axes[0, 1].set_xlabel('channel 0 mean')
    axes[0, 1].set_ylabel('channel 2 mean')
    for ax in axes.ravel():
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / 'rgb_channel_mean_scatter.png', dpi=150)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    repo_root = Path.cwd()
    setup_repo_paths(repo_root)
    register_modules()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    baseline_cfg = Config.fromfile(args.baseline_config)
    isp_cfg = Config.fromfile(args.isp_config)

    baseline_dataset = build_dataset(baseline_cfg, args.split)
    isp_dataset = build_dataset(isp_cfg, args.split)
    length = min(len(baseline_dataset), len(isp_dataset))
    indices = sample_indices(
        length, args.start_index, args.sample_stride, args.num_samples)

    baseline_preprocessor = build_preprocessor(baseline_cfg, device)
    baseline_model = None
    if args.baseline_checkpoint:
        from mmseg.registry import MODELS

        baseline_model = MODELS.build(copy.deepcopy(baseline_cfg.model))
        baseline_model.init_weights()
        baseline_model.to(device).eval()
        maybe_load_checkpoint(baseline_model, args.baseline_checkpoint, device)
        baseline_preprocessor = baseline_model.data_preprocessor

    isp_model = build_isp_model(isp_cfg, device, args.keep_swin_init)
    maybe_load_checkpoint(isp_model, args.isp_checkpoint, device)
    default_rgb_root, dark_rgb_root = image_roots_from_cfg(isp_cfg, args)
    include_reference_rgb = not args.no_reference_rgb

    bank = StatsBank(args.pixels_per_channel, args.seed)
    torch.manual_seed(args.seed)

    with torch.inference_mode():
        for n, idx in enumerate(indices, start=1):
            baseline_item = baseline_dataset[idx]
            isp_item = isp_dataset[idx]

            baseline_input = collect_baseline_tensor(
                baseline_item, baseline_preprocessor, device)
            bank.update('baseline_swin_input', baseline_input)

            isp_tensors = collect_isp_tensors(isp_item, isp_model, device)
            for name, tensor in isp_tensors.items():
                bank.update(name, tensor)

            reference_tensors = OrderedDict()
            if include_reference_rgb:
                reference_tensors = collect_reference_rgb_tensors(
                    isp_item, isp_model, default_rgb_root, dark_rgb_root, device)
                for name, tensor in reference_tensors.items():
                    bank.update(name, tensor)

            if include_reference_rgb and n <= args.preview_count:
                dark = reference_tensors.get('dark_rgb_0_1')
                default = reference_tensors.get('default_isp_rgb_0_1')
                enhanced = isp_tensors.get('isp_enhanced_rgb_clamped_0_1')
                if dark is not None and default is not None and enhanced is not None:
                    stem = Path(isp_item['data_samples'].metainfo['img_path']).stem
                    save_rgb_preview(stem, dark, default, enhanced, out_dir)

            if n % 10 == 0 or n == len(indices):
                print(f'Collected {n}/{len(indices)} samples')

    rows = bank.all_rows()
    meta = dict(
        baseline_config=args.baseline_config,
        isp_config=args.isp_config,
        baseline_checkpoint=args.baseline_checkpoint,
        isp_checkpoint=args.isp_checkpoint,
        split=args.split,
        indices=indices,
        device=str(device),
        default_isp_root=default_rgb_root,
        dark_rgb_root=dark_rgb_root,
    )
    write_csv(rows, out_dir / 'summary.csv')
    write_json(rows, out_dir / 'summary.json', meta)
    plot_histograms(bank, out_dir)
    plot_rgb_overlay(bank, out_dir)
    plot_swin_overlay(bank, out_dir)
    plot_mean_std(rows, out_dir)
    plot_boxplot(bank, out_dir)
    plot_rgb_mean_scatter(bank, out_dir)
    print(f'Wrote distribution report to: {out_dir}')


if __name__ == '__main__':
    main()
