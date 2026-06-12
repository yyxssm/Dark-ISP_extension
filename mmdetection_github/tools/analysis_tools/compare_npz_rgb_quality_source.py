"""Compare NPZ-rendered IQA source images with pre-rendered RGB PNGs.

This is a lightweight sanity check for RAW/RGB baseline pairs. It renders the
same fixed image source used by LED_ResNet defaultISP or demosaic NPZ branches,
then compares it with the RGB file consumed by the matching RGB config.
"""

import argparse
import os
from glob import glob
from os import path as osp

import cv2
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser(
        description='Compare NPZ-rendered images with RGB baseline PNGs.')
    parser.add_argument('--npz-dir', required=True)
    parser.add_argument('--rgb-dir', required=True)
    parser.add_argument(
        '--mode',
        required=True,
        choices=('defaultisp', 'demosaic'),
        help='NPZ rendering branch to emulate.')
    parser.add_argument(
        '--limit',
        type=int,
        default=20,
        help='Number of files to compare. Use <=0 for all files.')
    parser.add_argument(
        '--stem',
        nargs='*',
        default=None,
        help='Optional specific file stems to compare.')
    parser.add_argument(
        '--demosaic-gamma',
        action='store_true',
        help='Gamma-encode demosaic output before comparing. Use this only '
        'for legacy RGB files generated with gamma-encoded dark images.')
    parser.add_argument(
        '--defaultisp-brightness-scale',
        type=float,
        default=1.0,
        help='Brightness multiplier before defaultISP gamma encoding.')
    parser.add_argument(
        '--resize-to-rgb',
        action='store_true',
        help='Resize rendered NPZ image to RGB PNG size before comparison.')
    return parser.parse_args()


def normalize_raw(im, black_level, white_level):
    black_level = np.asarray(black_level, dtype=np.float32).reshape(1, 1, -1)
    white_level = np.asarray(white_level, dtype=np.float32).reshape(1, 1, -1)
    scale = np.maximum(white_level - black_level, 1e-6)
    return (im.astype(np.float32) - black_level) / scale


def packed_to_rgb(image):
    return np.stack([
        image[..., 0],
        (image[..., 1] + image[..., 3]) * 0.5,
        image[..., 2],
    ], axis=-1)


def apply_wb_ccm(image, wb, ccm):
    image = image * np.asarray(wb, dtype=np.float32).reshape(1, 1, 4)
    image = np.clip(image, 0.0, 1.0)
    rgb = packed_to_rgb(image)
    rgb = rgb @ np.asarray(ccm, dtype=np.float32).T
    return np.clip(rgb, 0.0, 1.0)


def gamma_encode(image, gamma=2.2):
    return np.clip(image, 1e-8, 1.0) ** (1.0 / gamma)


def to_uint8(image):
    return np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)


def render_npz(npz_path, mode, demosaic_gamma=False, defaultisp_scale=1.0):
    with np.load(npz_path, allow_pickle=True) as data:
        image = normalize_raw(data['im'], data['black_level'],
                              data['white_level'])
        image = image * float(data['ratio'])
        wb = data['wb'].astype(np.float32)
        ccm = data['ccm'].astype(np.float32)

    if mode == 'demosaic':
        rgb = np.clip(packed_to_rgb(image), 0.0, 1.0)
        if demosaic_gamma:
            rgb = gamma_encode(rgb)
        return to_uint8(rgb)

    rgb = apply_wb_ccm(image, wb, ccm)
    rgb = np.clip(rgb * float(defaultisp_scale), 0.0, 1.0)
    return to_uint8(gamma_encode(rgb))


def read_rgb(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def collect_npz_files(npz_dir, stems, limit):
    if stems:
        files = [osp.join(npz_dir, f'{stem}.npz') for stem in stems]
    else:
        files = sorted(glob(osp.join(npz_dir, '*.npz')))
        if limit > 0:
            files = files[:limit]
    return files


def compare_one(npz_path, rgb_dir, args):
    stem = osp.splitext(osp.basename(npz_path))[0]
    rgb_path = osp.join(rgb_dir, f'{stem}.png')
    rendered = render_npz(
        npz_path,
        args.mode,
        demosaic_gamma=args.demosaic_gamma,
        defaultisp_scale=args.defaultisp_brightness_scale)
    rgb = read_rgb(rgb_path)

    if rendered.shape != rgb.shape:
        if not args.resize_to_rgb:
            raise ValueError(
                f'shape mismatch for {stem}: rendered={rendered.shape}, '
                f'rgb={rgb.shape}. Pass --resize-to-rgb to compare resized.')
        rendered = cv2.resize(
            rendered, (rgb.shape[1], rgb.shape[0]),
            interpolation=cv2.INTER_AREA)

    diff = rendered.astype(np.int16) - rgb.astype(np.int16)
    mae = float(np.mean(np.abs(diff)))
    max_abs = int(np.max(np.abs(diff)))
    psnr = float(cv2.PSNR(rgb, rendered))
    exact = bool(max_abs == 0)
    return stem, mae, max_abs, psnr, exact


def main():
    args = parse_args()
    npz_files = collect_npz_files(args.npz_dir, args.stem, args.limit)
    if not npz_files:
        raise FileNotFoundError(f'No npz files found in {args.npz_dir}')

    rows = []
    for npz_path in npz_files:
        if not osp.exists(npz_path):
            print(f'[missing npz] {npz_path}')
            continue
        stem = osp.splitext(osp.basename(npz_path))[0]
        if not osp.exists(osp.join(args.rgb_dir, f'{stem}.png')):
            print(f'[missing rgb] {stem}.png')
            continue
        rows.append(compare_one(npz_path, args.rgb_dir, args))

    if not rows:
        raise RuntimeError('No comparable NPZ/RGB pairs were found.')

    print('stem,mae,max_abs,psnr,exact')
    for stem, mae, max_abs, psnr, exact in rows:
        print(f'{stem},{mae:.6f},{max_abs},{psnr:.4f},{exact}')

    maes = np.array([row[1] for row in rows], dtype=np.float32)
    max_abs = np.array([row[2] for row in rows], dtype=np.int32)
    print(
        f'[summary] n={len(rows)} mae_mean={float(maes.mean()):.6f} '
        f'mae_max={float(maes.max()):.6f} max_abs_max={int(max_abs.max())}')


if __name__ == '__main__':
    main()
