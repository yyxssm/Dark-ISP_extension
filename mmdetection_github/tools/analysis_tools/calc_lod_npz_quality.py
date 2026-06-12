import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from piq import brisque
from pyiqa import create_metric
from tqdm import tqdm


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
    if im.ndim == 3 and im.shape[2] == 3:
        im = im.transpose((2, 0, 1))
    elif im.ndim == 2:
        im = np.expand_dims(im, axis=0)
    if im.shape[0] != 3:
        raise ValueError(f'Input must have 3 channels, got {im.shape[0]}')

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


def normalize_raw(meta):
    raw = np.asarray(meta['im'], dtype=np.float32)
    black = np.asarray(meta['black_level'], dtype=np.float32).reshape(1, 1, 4)
    white = np.asarray(meta['white_level'], dtype=np.float32).reshape(1, 1, 4)
    ratio = float(np.asarray(meta.get('ratio', 1.0)))
    raw = (raw - black) / np.maximum(white - black, 1e-6)
    return np.clip(raw * ratio, 0.0, 1.0)


def half_size_demosaic(raw_rgbg):
    r = raw_rgbg[..., 0]
    g = 0.5 * (raw_rgbg[..., 1] + raw_rgbg[..., 3])
    b = raw_rgbg[..., 2]
    return np.stack([r, g, b], axis=-1)


def apply_wb_ccm(raw_rgbg, wb, ccm):
    wb = np.asarray(wb, dtype=np.float32).reshape(1, 1, 4)
    ccm = np.asarray(ccm, dtype=np.float32).reshape(3, 3)
    balanced = np.clip(raw_rgbg * wb, 0.0, 1.0)
    rgb = half_size_demosaic(balanced)
    rgb = np.einsum('hwc,oc->hwo', rgb, ccm)
    return np.clip(rgb, 0.0, 1.0)


def gamma_compress(linear_rgb, gamma=2.2):
    out = np.maximum(linear_rgb, 1e-8) ** (1.0 / gamma)
    return np.clip(np.clip(out * 255.0, 0.0, 255.0) / 255.0, 0.0, 1.0)


def npz_default_isp(meta):
    raw = normalize_raw(meta)
    linear_rgb = apply_wb_ccm(raw, meta['wb'], meta['ccm'])
    return gamma_compress(linear_rgb)


def npz_demosaic(meta):
    return half_size_demosaic(normalize_raw(meta))


def resize_rgb(img, size):
    if size is None:
        return img
    width, height = size
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_CUBIC)


def image_to_tensor(img, device):
    tensor = torch.from_numpy(np.ascontiguousarray(img)).float()
    if tensor.max() > 1.0:
        tensor = tensor / 255.0
    tensor = tensor.permute(2, 0, 1).unsqueeze(0).to(device)
    return tensor.clamp(0, 1)


def compute_metrics(img, niqe_metric, device):
    img = np.asarray(img)
    if img.dtype == np.uint8:
        img_uint8 = img
        img_float = img.astype(np.float32) / 255.0
    else:
        img_float = img.astype(np.float32)
        max_val = float(np.nanmax(img_float)) if img_float.size else 1.0
        if max_val > 2.0:
            img_float = img_float / 255.0
        img_float = np.clip(img_float, 0.0, 1.0)
        img_uint8 = (img_float * 255.0).clip(0, 255).astype(np.uint8)

    tensor = image_to_tensor(img_uint8, device)
    with torch.no_grad():
        niqe_value = float(niqe_metric(tensor).item())
        brisque_value = float(
            brisque(tensor, data_range=1.0, reduction='mean').item())
    noise_value = float(
        noise_estimate(img_uint8.astype(np.float32) / 255.0,
                       pch_size=8)) * 255.0
    return dict(
        niqe=niqe_value,
        brisque=brisque_value,
        noise_level=noise_value,
    )


def load_ids(data_root, split, limit):
    split_file = data_root / 'trainval' / f'{split}.txt'
    ids = [line.strip() for line in split_file.read_text().splitlines()
           if line.strip()]
    if limit is not None:
        ids = ids[:limit]
    return ids


def summarize(rows):
    summary = {}
    modes = sorted({row['mode'] for row in rows})
    for mode in modes:
        mode_rows = [row for row in rows if row['mode'] == mode]
        summary[mode] = {'count': len(mode_rows)}
        for key in ('niqe', 'brisque', 'noise_level'):
            values = np.array([row[key] for row in mode_rows], dtype=np.float64)
            values = values[np.isfinite(values)]
            summary[mode][f'{key}_mean'] = float(np.mean(values))
            summary[mode][f'{key}_std'] = float(np.std(values))
    return summary


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(
            f, fieldnames=['id', 'mode', 'niqe', 'brisque', 'noise_level'])
        writer.writeheader()
        writer.writerows(rows)


def parse_size(value):
    if value.lower() == 'none':
        return None
    try:
        width, height = value.lower().split('x')
        return int(width), int(height)
    except Exception as exc:
        raise argparse.ArgumentTypeError(
            'size must be like 600x400 or none') from exc


def parse_args():
    parser = argparse.ArgumentParser(
        description='Calculate NIQE/BRISQUE/Noise Level for LOD npz ISP views.')
    parser.add_argument('--data-root', default='data/LOD')
    parser.add_argument('--split', default='val', choices=['train', 'val'])
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument(
        '--modes',
        nargs='+',
        default=['demosaic', 'defaultisp'],
        choices=['demosaic', 'defaultisp'])
    parser.add_argument('--resize', type=parse_size, default=(600, 400))
    parser.add_argument('--device', default='cpu')
    parser.add_argument(
        '--out',
        default='work_dirs/lod_npz_quality/val_npz_quality.csv')
    return parser.parse_args()


def main():
    args = parse_args()
    data_root = Path(args.data_root)
    npz_root = data_root / 'RAW_dark_npz'
    ids = load_ids(data_root, args.split, args.limit)

    device = torch.device(args.device)
    niqe_metric = create_metric('niqe', device=device)
    rows = []
    for img_id in tqdm(ids, desc=f'LOD {args.split} npz quality'):
        npz_path = npz_root / f'{img_id}.npz'
        if not npz_path.exists():
            print(f'Warning: missing {npz_path}')
            continue
        with np.load(npz_path) as meta:
            images = {}
            if 'demosaic' in args.modes:
                images['demosaic'] = npz_demosaic(meta)
            if 'defaultisp' in args.modes:
                images['defaultisp'] = npz_default_isp(meta)

        for mode, img in images.items():
            img = resize_rgb(img, args.resize)
            metrics = compute_metrics(img, niqe_metric, device)
            rows.append({'id': img_id, 'mode': mode, **metrics})

    out_path = Path(args.out)
    write_csv(out_path, rows)
    summary = summarize(rows)
    summary_path = out_path.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print(f'Saved per-image CSV to {out_path}')
    print(f'Saved summary JSON to {summary_path}')
    for mode, values in summary.items():
        print(
            f"{mode}: n={values['count']}, "
            f"NIQE={values['niqe_mean']:.4f}, "
            f"BRISQUE={values['brisque_mean']:.4f}, "
            f"Noise={values['noise_level_mean']:.4f}")


if __name__ == '__main__':
    main()
