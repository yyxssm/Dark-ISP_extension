# Copyright (c) OpenMMLab. All rights reserved.
import warnings
import os
import sys
import cv2
import copy
import time
import datetime
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
import torch
import torch.nn as nn
from typing import List, Tuple, Union
import torch.utils.checkpoint as cp
from .LOD_Adapter.input_adapter import Input_level_Adapeter
from mmcv.cnn import build_conv_layer, build_norm_layer, build_plugin_layer
from mmengine.model import BaseModule
from torch.nn.modules.batchnorm import _BatchNorm
from .FeaEnhancer.feat_enhancer import FeatEnHancer
from .RAOD_Adapter.RAOD import Adaptive_Module
from .IA_ISP.IA_ISP import ImageProcessor
from .IA_ISP.config_lowlight import cfg
from mmdet.registry import MODELS
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from collections import OrderedDict
from mmengine.logging import MessageHub

from ..layers import ResLayer
from .LIS.CustomConv import *
from .RAW_Adapter.input_adapter import Input_level_Adapeter
# Model-level Adapter
from .RAW_Adapter.model_adapter import Model_level_Adapeter, Merge_block
# ISP utilities (v3_n2s_ccm_global_map_v2 only)
from .LED_Adapter.utils import color_transform, default_ISP, cosine_similarity, create_filter
from .LED_Adapter.noise_predictor import YYXColor_Level_Process_gamma, \
    YYX_Matrix_Predictor_v2_global_map
from piq import brisque
from piq.functional import gaussian_filter
from mmdet.utils import get_current_device_type
from .image_quality_metrics import (
    calculate_enhancement_quality_metrics,
    default_quality_metrics_accumulator,
    print_quality_metrics_stats,
)
from .loss_utils import TONE_ANCHORS, compute_tone_anchor
from .loss_utils import chromaticity_loss, exposure_loss, L_color, tv_loss_weighted_channelwise, saturation_loss_ycbcr, \
    dark_weight_smoothstep, tv_loss_weighted_vector, L_spa, compute_patch_exposure_map, sat_preserve_loss, \
    sat_preserve_hinge, contrast_preserve_hinge, range_loss, FidelityRankingLoss, L_spa_4D_cosine, HessianSmoothnessLoss, \
    RobustEdgeWeightCalculator, tv_loss_isotropic_edge_aware, tv_loss_relative_isotropic_edge_aware, \
    relaxed_L_color, sat_preserve_hinge_nodiv
from .n2s_utils import Masker, compute_self_supervised_loss, compute_self_supervised_loss_v2
from .isp_loss_calculator import ISPEnhancementLossCalculator


def soft_clamp_min0(x, beta=50.0, eps=1e-6):
    return (F.softplus(beta * x)) / beta + eps


def _rgb_to_y_255(x_01: torch.Tensor) -> torch.Tensor:
    """
    RGBY（BT.601）， [0, 255]
    rgb2yiq
    
    Args:
        x_01: [B, 3, H, W] ， [0, 1]
    
    Returns:
        y_255: [B, 1, H, W] Y， [0, 255]
    """
    r, g, b = x_01[:, 0:1], x_01[:, 1:2], x_01[:, 2:3]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return y * 255.0


def rgb_to_xyz_torch(image):
    # 1. Gamma (Linearize sRGB)
    mask = image > 0.04045
    image = torch.where(mask, torch.pow((image + 0.055) / 1.055, 2.4), image / 12.92)

    # 2. RGB -> XYZ 
    # (sRGB D65)
    M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]], device=image.device)
    
    # : (B, C, H, W) -> (B, H, W, C)
    image = image.permute(0, 2, 3, 1) 
    xyz = torch.matmul(image, M.T)
    # (B, C, H, W)
    xyz = xyz.permute(0, 3, 1, 2)
    return xyz

def xyz_to_lab_torch(xyz):
    # D65 
    xn, yn, zn = 0.95047, 1.00000, 1.08883
    
    # 
    xyz = xyz / torch.tensor([xn, yn, zn], device=xyz.device).view(1, 3, 1, 1)
    
    # f(t)
    mask = xyz > 0.008856
    f_xyz = torch.where(mask, torch.pow(xyz, 1/3), 7.787 * xyz + 16/116)
    
    # L, a, b
    L = 116 * f_xyz[:, 1:2, :, :] - 16
    a = 500 * (f_xyz[:, 0:1, :, :] - f_xyz[:, 1:2, :, :])
    b = 200 * (f_xyz[:, 1:2, :, :] - f_xyz[:, 2:3, :, :])
    
    return torch.cat([L, a, b], dim=1)

def rgb_to_lab_differentiable(rgb_tensor):
    xyz = rgb_to_xyz_torch(rgb_tensor)
    lab = xyz_to_lab_torch(xyz)
    return lab

def rgb_to_hsv(image: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
     RGB HSV (PyTorch, Differentiable).
    
    :
        image: Tensor, (B, 3, H, W) (3, H, W)
                [0.0, 1.0].
        eps: (Numerical Stability).
    
    :
        hsv: , .
               H, S, V [0.0, 1.0].
    """
    
    if image.shape[-3] != 3:
        raise ValueError(f"Expected input to have 3 channels, got {image.shape[-3]}")

    # 1. (R, G, B)
    # unbind ，
    r, g, b = image.unbind(dim=-3)

    # 2. Max (Value), Min Delta
    max_val, _ = image.max(dim=-3) # V (Brightness)
    min_val, _ = image.min(dim=-3)
    delta = max_val - min_val

    # 3. Hue ()
    # hue 0
    hue = torch.zeros_like(max_val)
    
    # ， delta 0 
    mask_delta = delta > eps
    
    # ：
    # if max == r: h = (g - b) / delta % 6
    # if max == g: h = (b - r) / delta + 2
    # if max == b: h = (r - g) / delta + 4
    
    # mask 
    mask_r = (max_val == r) & mask_delta
    mask_g = (max_val == g) & (~mask_r) & mask_delta
    mask_b = (max_val == b) & (~mask_r) & (~mask_g) & mask_delta

    # (：PyTorch tensor ， view )
    # ， mask 
    
    # Case R
    hue[mask_r] = (g[mask_r] - b[mask_r]) / (delta[mask_r] + eps)
    # Case G
    hue[mask_g] = (b[mask_g] - r[mask_g]) / (delta[mask_g] + eps) + 2.0
    # Case B
    hue[mask_b] = (r[mask_b] - g[mask_b]) / (delta[mask_b] + eps) + 4.0
    
    # Hue [0, 1]
    # (h / 6) % 1.0 ()
    hue = (hue / 6.0) % 1.0

    # 4. Saturation ()
    # S = delta / max_val
    saturation = torch.zeros_like(max_val)
    mask_v = max_val > eps
    saturation[mask_v] = delta[mask_v] / (max_val[mask_v] + eps)

    # 5. Value Max
    value = max_val

    # 6. (B, 3, H, W)
    return hue, saturation, value


def hsv_to_rgb(hsv: torch.Tensor) -> torch.Tensor:
    """
     HSV RGB (PyTorch, Differentiable).
    
    :
        hsv: Tensor, (B, 3, H, W) (3, H, W)
             H, S, V [0.0, 1.0].
    
    :
        rgb: , .
             R, G, B [0.0, 1.0].
    """
    if hsv.shape[-3] != 3:
        raise ValueError(f"Expected input to have 3 channels, got {hsv.shape[-3]}")

    # 1. 
    h, s, v = hsv.unbind(dim=-3)

    # 2. (Sector) (Fraction)
    # H [0, 1]， [0, 6) 
    h6 = h * 6.0
    
    # i (0, 1, 2, 3, 4, 5)
    # floor 
    i = torch.floor(h6) 
    
    # f (0.0 ~ 1.0)，
    f = h6 - i
    
    # i [0, 5] ( h=1.0 )
    i = i.long() % 6

    # 3. (p, q, t)
    # R/G/B 
    # p: ( S=1 p=0)
    p = v * (1.0 - s)
    
    # q: (Falling slope)
    q = v * (1.0 - f * s)
    
    # t: (Rising slope)
    t = v * (1.0 - (1.0 - f) * s)

    # 4. i R, G, B
    # 
    r = torch.zeros_like(v)
    g = torch.zeros_like(v)
    b = torch.zeros_like(v)

    # (Masks)
    # ： Max H， H RGB
    mask_0 = (i == 0)
    mask_1 = (i == 1)
    mask_2 = (i == 2)
    mask_3 = (i == 3)
    mask_4 = (i == 4)
    mask_5 = (i == 5)

    # Sector 0: (0° - 60°) -> R=V, G=t, B=p
    r[mask_0] = v[mask_0]
    g[mask_0] = t[mask_0]
    b[mask_0] = p[mask_0]

    # Sector 1: (60° - 120°) -> R=q, G=V, B=p
    r[mask_1] = q[mask_1]
    g[mask_1] = v[mask_1]
    b[mask_1] = p[mask_1]

    # Sector 2: (120° - 180°)-> R=p, G=V, B=t
    r[mask_2] = p[mask_2]
    g[mask_2] = v[mask_2]
    b[mask_2] = t[mask_2]

    # Sector 3: (180° - 240°)-> R=p, G=q, B=V
    r[mask_3] = p[mask_3]
    g[mask_3] = q[mask_3]
    b[mask_3] = v[mask_3]

    # Sector 4: (240° - 300°)-> R=t, G=p, B=V
    r[mask_4] = t[mask_4]
    g[mask_4] = p[mask_4]
    b[mask_4] = v[mask_4]

    # Sector 5: (300° - 360°)-> R=V, G=p, B=q
    r[mask_5] = v[mask_5]
    g[mask_5] = p[mask_5]
    b[mask_5] = q[mask_5]

    # 5. 
    return torch.stack((r, g, b), dim=-3)


def _fit_ggd_parameters(x: np.ndarray) -> tuple:
    """
    (GGD)
    GGD: p(x) exp(-(|x|/σ)^α)
    
    Args:
        x: MSCN， [H, W]
    
    Returns:
        (alpha, sigma): GGD
    """
    x_flat = x.flatten()
    x_flat = x_flat[np.isfinite(x_flat)]
    if len(x_flat) < 10:
        return 1.0, 1.0
    
    # 
    sigma_sq = np.mean(x_flat ** 2)
    if sigma_sq < 1e-10:
        return 1.0, 0.0
    sigma = np.sqrt(sigma_sq)
    E_abs = np.mean(np.abs(x_flat))
    if E_abs < 1e-10:
        return 1.0, sigma
    
    # rho = sigma^2 / E[|x|]^2
    rho = sigma_sq / (E_abs ** 2)
    
    # alpha ()
    # r(alpha) = Gamma(1/alpha) * Gamma(3/alpha) / Gamma(2/alpha)^2
    gamma_range = np.arange(0.2, 10.001, 0.001)
    from scipy.special import gammaln
    r_table = np.exp(gammaln(1.0/gamma_range) + gammaln(3.0/gamma_range) - 2*gammaln(2.0/gamma_range))
    
    # alpha
    idx = np.argmin(np.abs(rho - r_table))
    alpha = gamma_range[idx]
    
    return float(alpha), float(sigma)


def _fit_aggd_parameters(x: np.ndarray) -> tuple:
    """
    (AGGD)
    
    
    Args:
        x: ， [H, W]
    
    Returns:
        (alpha, eta, sigma_l, sigma_r): AGGD
            - alpha: 
            - eta: ()
            - sigma_l: 
            - sigma_r: 
    """
    x_flat = x.flatten()
    x_flat = x_flat[np.isfinite(x_flat)]
    if len(x_flat) < 10:
        return 1.0, 0.0, 1.0, 1.0
    
    # 
    left_mask = x_flat < 0
    right_mask = x_flat > 0
    
    count_left = np.sum(left_mask)
    count_right = np.sum(right_mask)
    
    if count_left < 1 or count_right < 1:
        return 1.0, 0.0, 1.0, 1.0
    
    # 
    sigma_l = np.sqrt(np.mean(x_flat[left_mask] ** 2))
    sigma_r = np.sqrt(np.mean(x_flat[right_mask] ** 2))
    
    if sigma_l < 1e-10 or sigma_r < 1e-10:
        return 1.0, 0.0, max(sigma_l, 1e-10), max(sigma_r, 1e-10)
    
    # gamma_hat = sigma_l / sigma_r ()
    gamma_hat = sigma_l / sigma_r
    
    # rhoalpha
    rho = (np.mean(np.abs(x_flat)) ** 2) / np.mean(x_flat ** 2)
    rho_hat_norm = rho * (gamma_hat ** 3 + 1) * (gamma_hat + 1) / ((gamma_hat ** 2 + 1) ** 2)
    
    # alpha
    gamma_range = np.arange(0.2, 10.001, 0.001)
    from scipy.special import gammaln
    r_table = np.exp(2*gammaln(2.0/gamma_range) - gammaln(1.0/gamma_range) - gammaln(3.0/gamma_range))
    
    idx = np.argmin(np.abs(rho_hat_norm - r_table))
    alpha = gamma_range[idx]
    
    # eta ()
    eta = (sigma_r - sigma_l) * np.exp(gammaln(2.0/alpha) - 0.5*(gammaln(1.0/alpha) + gammaln(3.0/alpha)))
    
    return float(alpha), float(eta), float(sigma_l), float(sigma_r)


def compute_brisque_intermediate(img_tensor: torch.Tensor, data_range: float = 1.0, 
                                  kernel_size: int = 7, kernel_sigma: float = 7/6):
    """
    BRISQUE，
    
    ：
    1. MSCN
    2. (horizontal, vertical, diagonal)
    3. GGD (alpha, sigma) - MSCN
    4. AGGD (alpha, eta, sigma_l, sigma_r) - 
    
    Args:
        img_tensor: [C, H, W] [1, C, H, W] ， [0, 1]
        data_range: 
        kernel_size: 
        kernel_sigma: 
    
    Returns:
        dict: 
    """
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    
    # Y，piq
    x_01 = img_tensor / float(data_range)
    
    # RGB (Y) - round，
    if x_01.size(1) == 3:
        gray = _rgb_to_y_255(x_01) # [B, 1, H, W], [0, 255]
    else:
        gray = x_01 * 255
    
    result = {
        'gray': gray[0, 0].detach().cpu().numpy(),
        'intermediate_scales': []
    }
    
    # 
    kernel = gaussian_filter(kernel_size=kernel_size, sigma=kernel_sigma, 
                            dtype=gray.dtype, device=gray.device).view(1, 1, kernel_size, kernel_size)
    
    # 
    current_gray = gray
    for scale_idx in range(2):
        C = 1 # MSCNC，piq
        # 
        mu = F.conv2d(current_gray, kernel, padding=kernel_size // 2)
        mu_sq = mu ** 2
        # ，clamp（abs）
        var = F.conv2d(current_gray ** 2, kernel, padding=kernel_size // 2) - mu_sq
        std = torch.sqrt(torch.clamp(var, min=0.0))
        # MSCN
        mscn = (current_gray - mu) / (std + C)
        mscn_np = mscn[0, 0].detach().cpu().numpy()
        
        # ===== GGD (MSCN) =====
        ggd_alpha, ggd_sigma = _fit_ggd_parameters(mscn_np)
        
        # ===== AGGD（roll，）=====
        neighbor_products = {}
        aggd_params = {}
        
        # valid region，BRISQUE/NIQE
        # horizontal (0, 1): mscn[:, :-1] * mscn[:, 1:]
        prod_h = mscn[..., :, :-1] * mscn[..., :, 1:]
        # vertical (1, 0): mscn[:-1, :] * mscn[1:, :]
        prod_v = mscn[..., :-1, :] * mscn[..., 1:, :]
        # diag_main (1, 1): mscn[:-1, :-1] * mscn[1:, 1:]
        prod_d1 = mscn[..., :-1, :-1] * mscn[..., 1:, 1:]
        # diag_anti (-1, 1): mscn[1:, :-1] * mscn[:-1, 1:]
        prod_d2 = mscn[..., 1:, :-1] * mscn[..., :-1, 1:]
        
        products = [prod_h, prod_v, prod_d1, prod_d2]
        shift_names = ['horizontal', 'vertical', 'diag_main', 'diag_anti']
        
        for product, name in zip(products, shift_names):
            product_np = product[0, 0].detach().cpu().numpy()
            neighbor_products[name] = product_np
            
            # AGGD
            alpha, eta, sigma_l, sigma_r = _fit_aggd_parameters(product_np)
            aggd_params[name] = {
                'alpha': alpha, # ()
                'eta': eta, # / (0)
                'sigma_l': sigma_l, # 
                'sigma_r': sigma_r, # 
            }
        
        scale_data = {
            'scale': scale_idx + 1,
            'mu': mu[0, 0].detach().cpu().numpy(),
            'std': std[0, 0].detach().cpu().numpy(),
            'mscn': mscn_np,
            'size': (current_gray.shape[2], current_gray.shape[3]),
            # ：
            'ggd_params': {'alpha': ggd_alpha, 'sigma': ggd_sigma},
            'neighbor_products': neighbor_products,
            'aggd_params': aggd_params,
        }
        result['intermediate_scales'].append(scale_data)
        
        # 
        if scale_idx == 0:
            from piq.functional import imresize
            current_gray = imresize(current_gray, sizes=(current_gray.size(2) // 2, current_gray.size(3) // 2))
    
    # （）
    result['score'] = float(brisque(img_tensor, data_range=data_range, reduction='mean').item())
    
    return result


def compute_niqe_intermediate(img_tensor: torch.Tensor, niqe_metric, block_size: int = 96,
                               compute_block_niqe: bool = True):
    """
    NIQE，
    
    ：
    1. MSCN
    2. Block MSCN (proxy)
    3. Block-wise NIQE (niqe_metric)
    
    Args:
        img_tensor: [C, H, W] [1, C, H, W] ， [0, 1]
        niqe_metric: pyiqaNIQE
        block_size: (96)
        compute_block_niqe: NIQE ()
    
    Returns:
        dict: 
    """
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    
    result = {}
    
    # Y
    if img_tensor.shape[1] == 3:
        y_channel = _rgb_to_y_255(img_tensor) # [B, 1, H, W], [0, 255]
    else:
        y_channel = img_tensor * 255
    
    y_np = y_channel[0, 0].detach().cpu().numpy()
    result['y_channel'] = y_np
    
    # MSCN
    kernel_size = 7
    sigma = 7 / 6
    kernel = gaussian_filter(kernel_size=kernel_size, sigma=sigma,
                            dtype=y_channel.dtype, device=y_channel.device).view(1, 1, kernel_size, kernel_size)
    mu = F.conv2d(y_channel, kernel, padding=kernel_size // 2)
    # clampabs
    var = F.conv2d(y_channel ** 2, kernel, padding=kernel_size // 2) - mu ** 2
    std = torch.sqrt(torch.clamp(var, min=0.0))
    mscn = (y_channel - mu) / (std + 1)
    result['mscn'] = mscn[0, 0].detach().cpu().numpy()
    result['mu'] = mu[0, 0].detach().cpu().numpy()
    result['std'] = std[0, 0].detach().cpu().numpy()
    
    # ===== =====
    h, w = y_np.shape
    num_blocks_h = h // block_size
    num_blocks_w = w // block_size
    
    if num_blocks_h > 0 and num_blocks_w > 0:
        block_mscn_vars = np.zeros((num_blocks_h, num_blocks_w))
        block_niqe_scores = np.zeros((num_blocks_h, num_blocks_w))
        
        mscn_np = result['mscn']
        
        for i in range(num_blocks_h):
            for j in range(num_blocks_w):
                h_start, h_end = i * block_size, (i + 1) * block_size
                w_start, w_end = j * block_size, (j + 1) * block_size
                
                # MSCN (proxy)
                block_mscn = mscn_np[h_start:h_end, w_start:w_end]
                block_mscn_vars[i, j] = np.var(block_mscn)
                
                # ===== Block-wise NIQE =====
                if compute_block_niqe and niqe_metric is not None:
                    # 
                    block_img = img_tensor[:, :, h_start:h_end, w_start:w_end]
                    try:
                        # niqe_metric
                        block_score = float(niqe_metric(block_img).item())
                        block_niqe_scores[i, j] = block_score
                    except Exception as e:
                        # 
                        block_niqe_scores[i, j] = np.nan
        
        result['block_mscn_var'] = block_mscn_vars
        result['num_blocks'] = (num_blocks_h, num_blocks_w)
        
        if compute_block_niqe and niqe_metric is not None:
            result['block_niqe_scores'] = block_niqe_scores
    
    # 
    if niqe_metric is not None:
        result['score'] = float(niqe_metric(img_tensor).item())
    else:
        result['score'] = 0.0
    
    return result


def _tile_noise_estimate(im_chw: np.ndarray, tile_h: int, tile_w: int, 
                          pch_size: int = 8, stride: int = 3) -> float:
    """
    tileChen
    
    Args:
        im_chw: [C, tile_h, tile_w] 
        tile_h, tile_w: tile
        pch_size: patch
        stride: 
    
    Returns:
        noise_sigma: tile
    """
    C = im_chw.shape[0]
    d = C * pch_size * pch_size # = 192 for 38x8
    
    # tilepatches
    patches = []
    for h_start in range(0, tile_h - pch_size + 1, stride):
        for w_start in range(0, tile_w - pch_size + 1, stride):
            patch = im_chw[:, h_start:h_start+pch_size, w_start:w_start+pch_size]
            patches.append(patch.flatten())
    
    if len(patches) < d:
        # ，0
        return 0.0
    
    patches = np.array(patches).T # d x N
    N = patches.shape[1]
    
    # Chen：
    mu = patches.mean(axis=1, keepdims=True)
    X = patches - mu
    sigma_X = np.matmul(X, X.T) / N
    
    try:
        sig_values, _ = np.linalg.eigh(sigma_X)
        sig_values.sort()
        
        # tau：tautau
        for ii in range(-1, -d - 1, -1):
            tau = np.mean(sig_values[:ii])
            if np.sum(sig_values[:ii] > tau) == np.sum(sig_values[:ii] < tau):
                return np.sqrt(max(tau, 0))
        
        return np.sqrt(max(sig_values[0], 0))
    except:
        return 0.0


def compute_noise_level_intermediate(img_numpy: np.ndarray, pch_size: int = 8, stride: int = 3,
                                      tile_size: int = 96, min_tile_size: int = 48):
    """
    ，
    
    ：
    1. noise_maptilepatchesChen
    2. ceil，tile（）
    3. tile，
    
    Args:
        img_numpy: [H, W, C] numpy， [0, 1] [0, 255]
        pch_size: Chenpatch (8)
        stride: patch (3)
        tile_size: tile (96)
        min_tile_size: tile (48，)
    
    Returns:
        dict: 
    """
    # [0, 1] 
    if img_numpy.max() > 1.0:
        img_float = img_numpy.astype(np.float32) / 255.0
    else:
        img_float = img_numpy.astype(np.float32)
    
    result = {}
    
    H, W, C = img_float.shape
    im = img_float.transpose((2, 0, 1)) # C x H x W
    
    # ===== tile-wise（ceil，tile）=====
    # ceil
    num_tiles_h = int(np.ceil(H / tile_size))
    num_tiles_w = int(np.ceil(W / tile_size))
    
    if num_tiles_h > 0 and num_tiles_w > 0:
        noise_map = np.zeros((num_tiles_h, num_tiles_w))
        tile_valid = np.ones((num_tiles_h, num_tiles_w), dtype=bool) # tile
        tile_ranges = [] # tile [(h_start, h_end, w_start, w_end), ...]
        
        for i in range(num_tiles_h):
            row_ranges = []
            for j in range(num_tiles_w):
                h_start = i * tile_size
                w_start = j * tile_size
                h_end = min(h_start + tile_size, H)
                w_end = min(w_start + tile_size, W)
                
                actual_h = h_end - h_start
                actual_w = w_end - w_start
                
                row_ranges.append((h_start, h_end, w_start, w_end))
                
                # tile，（Chen）
                if actual_h < min_tile_size or actual_w < min_tile_size:
                    noise_map[i, j] = np.nan
                    tile_valid[i, j] = False
                    continue
                
                tile = im[:, h_start:h_end, w_start:w_end]
                # tileChen
                noise_map[i, j] = _tile_noise_estimate(tile, actual_h, actual_w, pch_size, stride)
            
            tile_ranges.append(row_ranges)
        
        result['noise_map'] = noise_map * 255.0 # [0, 255] 
        result['map_shape'] = (num_tiles_h, num_tiles_w)
        result['tile_size'] = tile_size
        result['tile_valid'] = tile_valid
        result['tile_ranges'] = tile_ranges # 
        result['img_shape'] = (H, W)
    
    # ===== =====
    result['noise_level'] = float(noise_estimate(img_float, pch_size=pch_size)) * 255.0
    
    # ===== （）=====
    pch = _im2patch(im, pch_size, stride)
    num_pch = pch.shape[3]
    pch_flat = pch.reshape((-1, num_pch))
    mu = pch_flat.mean(axis=1, keepdims=True)
    X = pch_flat - mu
    sigma_X = np.matmul(X, X.transpose()) / num_pch
    eigenvalues, _ = np.linalg.eigh(sigma_X)
    eigenvalues.sort()
    result['eigenvalues'] = eigenvalues
    
    return result


def visualize_quality_metrics_intermediate(img_tensor, img_numpy, niqe_metric, img_id, save_dir=None):
    """
    BRISQUENIQENoise Level
    
    ：
    1. MSCN ()
    2. (horizontal, vertical, diagonal)
    3. GGD/AGGD (α, η, σ)
    4. Block-wise NIQE 
    5. Tile-wise 
    
    Args:
        img_tensor: [C, H, W] ， [0, 1]
        img_numpy: [H, W, C] numpy， [0, 255]
        niqe_metric: pyiqaNIQE
        img_id: ID（）
        save_dir: ，None
    
    Returns:
        dict: 
        figure: matplotlib figure
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    import matplotlib.gridspec as gridspec
    
    # 
    brisque_data = compute_brisque_intermediate(img_tensor, data_range=1.0)
    niqe_data = compute_niqe_intermediate(img_tensor, niqe_metric, compute_block_niqe=True)
    noise_data = compute_noise_level_intermediate(img_numpy / 255.0 if img_numpy.max() > 1 else img_numpy)
    
    # 
    fig = plt.figure(figsize=(28, 24))
    gs = gridspec.GridSpec(6, 6, figure=fig, hspace=0.35, wspace=0.30)
    
    # ============ ： + BRISQUE ============
    ax0 = fig.add_subplot(gs[0, 0])
    if img_numpy.max() > 1:
        ax0.imshow(img_numpy.astype(np.uint8))
    else:
        ax0.imshow(img_numpy)
    ax0.set_title(f'Original Image\nID: {img_id}', fontsize=10)
    ax0.axis('off')
    
    ax1 = fig.add_subplot(gs[0, 1])
    ax1.imshow(brisque_data['gray'], cmap='gray')
    ax1.set_title(f'BRISQUE: Gray (Y)', fontsize=10)
    ax1.axis('off')
    
    scale1 = brisque_data['intermediate_scales'][0]
    
    ax2 = fig.add_subplot(gs[0, 2])
    im2 = ax2.imshow(scale1['mu'], cmap='viridis')
    ax2.set_title(f"Local Mean (μ)\nScale1 {scale1['size']}", fontsize=10)
    ax2.axis('off')
    plt.colorbar(im2, ax=ax2, fraction=0.046)
    
    ax3 = fig.add_subplot(gs[0, 3])
    im3 = ax3.imshow(scale1['std'], cmap='hot')
    ax3.set_title(f"Local Std (σ)\nScale1", fontsize=10)
    ax3.axis('off')
    plt.colorbar(im3, ax=ax3, fraction=0.046)
    
    ax4 = fig.add_subplot(gs[0, 4])
    mscn_clipped = np.clip(scale1['mscn'], -3, 3)
    im4 = ax4.imshow(mscn_clipped, cmap='RdBu_r', vmin=-3, vmax=3)
    ax4.set_title(f"MSCN Coeff\nScore={brisque_data['score']:.2f}", fontsize=10)
    ax4.axis('off')
    plt.colorbar(im4, ax=ax4, fraction=0.046)
    
    # GGD
    ax_ggd = fig.add_subplot(gs[0, 5])
    ax_ggd.axis('off')
    ggd = scale1['ggd_params']
    ggd_text = f"""GGD Parameters (MSCN)
--------------------
Shape (α): {ggd['alpha']:.3f}
  • α<2: Heavy-tailed
  • α=2: Gaussian
  • α>2: Light-tailed

Scale (σ): {ggd['sigma']:.3f}

Interpretation:
Natural images: α0.3-0.6
Current: {'OK' if 0.2 < ggd['alpha'] < 1.0 else 'ABNORMAL'}"""
    ax_ggd.text(0.1, 0.9, ggd_text, fontsize=9, family='monospace',
                verticalalignment='top', transform=ax_ggd.transAxes,
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    # ============ ： (4) ============
    neighbor_products = scale1['neighbor_products']
    aggd_params = scale1['aggd_params']
    
    directions = ['horizontal', 'vertical', 'diag_main', 'diag_anti']
    dir_labels = ['Horizontal (0,1)', 'Vertical (1,0)', 'Diag Main (1,1)', 'Diag Anti (-1,1)']
    
    for idx, (direction, label) in enumerate(zip(directions, dir_labels)):
        ax = fig.add_subplot(gs[1, idx])
        product = neighbor_products[direction]
        product_clipped = np.clip(product, -1.5, 1.5)
        im = ax.imshow(product_clipped, cmap='PuOr', vmin=-1.5, vmax=1.5)
        
        aggd = aggd_params[direction]
        ax.set_title(f"Neighbor Product\n{label}\nα={aggd['alpha']:.2f} η={aggd['eta']:.3f}", fontsize=9)
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)
    
    # AGGD
    ax_aggd = fig.add_subplot(gs[1, 4:6])
    ax_aggd.axis('off')
    aggd_text = "AGGD Parameters (Neighbor Products)\n" + "="*45 + "\n"
    aggd_text += f"{'Direction':<12} {'α':>6} {'η':>8} {'σL':>8} {'σR':>8}\n"
    aggd_text += "-"*45 + "\n"
    for direction in directions:
        aggd = aggd_params[direction]
        aggd_text += f"{direction:<12} {aggd['alpha']:>6.2f} {aggd['eta']:>8.4f} {aggd['sigma_l']:>8.4f} {aggd['sigma_r']:>8.4f}\n"
    aggd_text += "-"*45 + "\n"
    aggd_text += """Interpretation:
• α (shape): Smaller = heavier tails (more correlations)
• η (mean): |η|>0 = asymmetric distribution (skewed)
• σL/σR: σL≠σR = left-right asymmetry
Natural images: α0.3-0.6, small |η|"""
    ax_aggd.text(0.05, 0.95, aggd_text, fontsize=9, family='monospace',
                 verticalalignment='top', transform=ax_aggd.transAxes,
                 bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    
    # ============ ：Scale2 + MSCN ============
    scale2 = brisque_data['intermediate_scales'][1]
    
    ax5 = fig.add_subplot(gs[2, 0])
    ax5.imshow(scale2['mu'], cmap='viridis')
    ax5.set_title(f"Scale2 Local Mean\n{scale2['size']}", fontsize=10)
    ax5.axis('off')
    
    ax6 = fig.add_subplot(gs[2, 1])
    im6 = ax6.imshow(scale2['std'], cmap='hot')
    ax6.set_title(f"Scale2 Local Std", fontsize=10)
    ax6.axis('off')
    plt.colorbar(im6, ax=ax6, fraction=0.046)
    
    ax7 = fig.add_subplot(gs[2, 2])
    mscn2_clipped = np.clip(scale2['mscn'], -3, 3)
    im7 = ax7.imshow(mscn2_clipped, cmap='RdBu_r', vmin=-3, vmax=3)
    ax7.set_title(f"Scale2 MSCN", fontsize=10)
    ax7.axis('off')
    plt.colorbar(im7, ax=ax7, fraction=0.046)
    
    # MSCN + GGD
    ax_hist = fig.add_subplot(gs[2, 3])
    mscn_flat = scale1['mscn'].flatten()
    mscn_flat = mscn_flat[np.isfinite(mscn_flat)]
    if len(mscn_flat) > 0:
        ax_hist.hist(mscn_flat, bins=100, density=True, alpha=0.7, color='blue', label='MSCN')
        x = np.linspace(-4, 4, 200)
        # GGD
        alpha, sigma = ggd['alpha'], ggd['sigma']
        if sigma > 0:
            from scipy.special import gamma as gamma_func
            beta = sigma * np.sqrt(gamma_func(1/alpha) / gamma_func(3/alpha))
            ggd_pdf = (alpha / (2 * beta * gamma_func(1/alpha))) * np.exp(-(np.abs(x) / beta) ** alpha)
            ax_hist.plot(x, ggd_pdf, 'r-', linewidth=2, label=f'GGD fit (α={alpha:.2f})')
        # 
        gaussian = np.exp(-x**2 / (2*sigma**2 + 1e-8)) / (np.sqrt(2*np.pi) * (sigma + 1e-8))
        ax_hist.plot(x, gaussian, 'g--', linewidth=1.5, alpha=0.7, label='Gaussian')
        ax_hist.set_xlim(-4, 4)
        ax_hist.set_xlabel('MSCN Value', fontsize=9)
        ax_hist.set_ylabel('Density', fontsize=9)
        ax_hist.set_title('MSCN Distribution + GGD Fit', fontsize=10)
        ax_hist.legend(fontsize=8)
        ax_hist.grid(True, alpha=0.3)
    
    # 
    ax_prod_hist = fig.add_subplot(gs[2, 4])
    horiz_prod = neighbor_products['horizontal'].flatten()
    horiz_prod = horiz_prod[np.isfinite(horiz_prod)]
    if len(horiz_prod) > 0:
        ax_prod_hist.hist(horiz_prod, bins=100, density=True, alpha=0.7, color='purple', label='Horizontal')
        ax_prod_hist.axvline(x=0, color='k', linestyle='--', alpha=0.5)
        ax_prod_hist.set_xlim(-2, 2)
        ax_prod_hist.set_xlabel('Product Value', fontsize=9)
        ax_prod_hist.set_ylabel('Density', fontsize=9)
        h_aggd = aggd_params['horizontal']
        ax_prod_hist.set_title(f'Neighbor Product Dist\nη={h_aggd["eta"]:.3f} (skew)', fontsize=10)
        ax_prod_hist.grid(True, alpha=0.3)
    
    # 
    ax_std = fig.add_subplot(gs[2, 5])
    std_flat = scale1['std'].flatten()
    std_flat = std_flat[np.isfinite(std_flat) & (std_flat > 0)]
    if len(std_flat) > 0:
        ax_std.hist(std_flat, bins=100, density=True, alpha=0.7, color='orange')
        ax_std.set_xlabel('Local Std Value', fontsize=9)
        ax_std.set_ylabel('Density', fontsize=9)
        ax_std.set_title('Local Std Distribution\n(High=Texture/Noise)', fontsize=10)
        ax_std.grid(True, alpha=0.3)
    
    # ============ ：NIQE ============
    ax8 = fig.add_subplot(gs[3, 0])
    ax8.imshow(niqe_data['y_channel'], cmap='gray')
    ax8.set_title(f"NIQE: Y Channel", fontsize=10)
    ax8.axis('off')
    
    ax9 = fig.add_subplot(gs[3, 1])
    niqe_mscn_clipped = np.clip(niqe_data['mscn'], -3, 3)
    im9 = ax9.imshow(niqe_mscn_clipped, cmap='RdBu_r', vmin=-3, vmax=3)
    ax9.set_title(f"NIQE: MSCN\nScore={niqe_data['score']:.2f}", fontsize=10)
    ax9.axis('off')
    plt.colorbar(im9, ax=ax9, fraction=0.046)
    
    ax10 = fig.add_subplot(gs[3, 2])
    im10 = ax10.imshow(niqe_data['mu'], cmap='viridis')
    ax10.set_title(f"NIQE: Local Mean", fontsize=10)
    ax10.axis('off')
    plt.colorbar(im10, ax=ax10, fraction=0.046)
    
    ax11 = fig.add_subplot(gs[3, 3])
    im11 = ax11.imshow(niqe_data['std'], cmap='hot')
    ax11.set_title(f"NIQE: Local Std", fontsize=10)
    ax11.axis('off')
    plt.colorbar(im11, ax=ax11, fraction=0.046)
    
    # Block MSCN Var (proxy)
    ax12 = fig.add_subplot(gs[3, 4])
    if 'block_mscn_var' in niqe_data:
        im12 = ax12.imshow(niqe_data['block_mscn_var'], cmap='RdYlGn_r')
        ax12.set_title(f"Block MSCN Var (proxy)\n{niqe_data['num_blocks']} blocks", fontsize=10)
        plt.colorbar(im12, ax=ax12, fraction=0.046)
    else:
        ax12.text(0.5, 0.5, 'Image too small', ha='center', va='center')
        ax12.set_title("Block MSCN Var", fontsize=10)
    ax12.axis('off')
    
    # ===== Block-wise NIQE =====
    ax_block_niqe = fig.add_subplot(gs[3, 5])
    if 'block_niqe_scores' in niqe_data:
        block_scores = niqe_data['block_niqe_scores']
        # nan
        valid_mask = ~np.isnan(block_scores)
        if np.any(valid_mask):
            vmin = np.nanmin(block_scores)
            vmax = np.nanmax(block_scores)
            im_block = ax_block_niqe.imshow(block_scores, cmap='RdYlGn_r', vmin=vmin, vmax=vmax)
            ax_block_niqe.set_title(f"Block NIQE (TRUE)\nrange=[{vmin:.1f},{vmax:.1f}]", fontsize=10)
            plt.colorbar(im_block, ax=ax_block_niqe, fraction=0.046)
        else:
            ax_block_niqe.text(0.5, 0.5, 'All blocks failed', ha='center', va='center')
            ax_block_niqe.set_title("Block NIQE (TRUE)", fontsize=10)
    else:
        ax_block_niqe.text(0.5, 0.5, 'Not computed', ha='center', va='center')
        ax_block_niqe.set_title("Block NIQE (TRUE)", fontsize=10)
    ax_block_niqe.axis('off')
    
    # ============ ：Noise ============
    ax13 = fig.add_subplot(gs[4, 0])
    if 'noise_map' in noise_data:
        im13 = ax13.imshow(noise_data['noise_map'], cmap='RdYlGn_r')
        tile_size = noise_data.get('tile_size', 96)
        ax13.set_title(f"Noise: Tile Map (Chen)\nTile={tile_size}", fontsize=10)
        plt.colorbar(im13, ax=ax13, fraction=0.046)
    else:
        ax13.text(0.5, 0.5, 'Image too small', ha='center', va='center')
        ax13.set_title("Noise Map", fontsize=10)
    ax13.axis('off')
    
    # 
    ax14 = fig.add_subplot(gs[4, 1])
    eigenvalues = noise_data.get('eigenvalues', np.array([]))
    if len(eigenvalues) > 0:
        ax14.semilogy(eigenvalues, 'b-', linewidth=1)
        ax14.axhline(y=noise_data['noise_level']**2 / (255**2), color='r', linestyle='--', 
                     label=f'τ={noise_data["noise_level"]:.1f}²/255²')
        ax14.set_xlabel('Index', fontsize=9)
        ax14.set_ylabel('Eigenvalue (log)', fontsize=9)
        ax14.set_title(f"Eigenvalue Distribution\nσ={noise_data['noise_level']:.2f}", fontsize=10)
        ax14.legend(fontsize=8)
        ax14.grid(True, alpha=0.3)
    
    # （tile，zoom）
    ax17 = fig.add_subplot(gs[4, 2])
    if 'noise_map' in noise_data and 'tile_ranges' in noise_data:
        H, W = img_numpy.shape[:2]
        noise_map = noise_data['noise_map']
        tile_ranges = noise_data['tile_ranges']
        
        # repeat/fill，zoom
        noise_map_full = np.full((H, W), np.nan)
        for i, row_ranges in enumerate(tile_ranges):
            for j, (h_start, h_end, w_start, w_end) in enumerate(row_ranges):
                if not np.isnan(noise_map[i, j]):
                    noise_map_full[h_start:h_end, w_start:w_end] = noise_map[i, j]
        
        if img_numpy.max() > 1:
            img_show = img_numpy.astype(np.uint8)
        else:
            img_show = (img_numpy * 255).astype(np.uint8)
        ax17.imshow(img_show)
        # masked arraynan
        noise_map_masked = np.ma.masked_invalid(noise_map_full)
        im17 = ax17.imshow(noise_map_masked, cmap='RdYlGn_r', alpha=0.5)
        ax17.set_title('Noise Overlay (exact)', fontsize=10)
        plt.colorbar(im17, ax=ax17, fraction=0.046)
    elif 'noise_map' in noise_data:
        # ：zoom
        from scipy.ndimage import zoom
        H, W = img_numpy.shape[:2]
        noise_map = noise_data['noise_map']
        zoom_h = H / noise_map.shape[0]
        zoom_w = W / noise_map.shape[1]
        noise_map_upsampled = zoom(noise_map, (zoom_h, zoom_w), order=1)
        
        if img_numpy.max() > 1:
            img_show = img_numpy.astype(np.uint8)
        else:
            img_show = (img_numpy * 255).astype(np.uint8)
        ax17.imshow(img_show)
        im17 = ax17.imshow(noise_map_upsampled, cmap='RdYlGn_r', alpha=0.5)
        ax17.set_title('Noise Overlay', fontsize=10)
        plt.colorbar(im17, ax=ax17, fraction=0.046)
    ax17.axis('off')
    
    # Block NIQE （block，zoom）
    ax_niqe_overlay = fig.add_subplot(gs[4, 3])
    if 'block_niqe_scores' in niqe_data:
        H, W = img_numpy.shape[:2]
        block_scores = niqe_data['block_niqe_scores']
        block_size = 96 # NIQEblock size
        
        # repeat/fill
        niqe_map_full = np.full((H, W), np.nan)
        num_blocks_h, num_blocks_w = block_scores.shape
        for i in range(num_blocks_h):
            for j in range(num_blocks_w):
                h_start = i * block_size
                w_start = j * block_size
                h_end = min(h_start + block_size, H)
                w_end = min(w_start + block_size, W)
                if not np.isnan(block_scores[i, j]):
                    niqe_map_full[h_start:h_end, w_start:w_end] = block_scores[i, j]
        
        if img_numpy.max() > 1:
            img_show = img_numpy.astype(np.uint8)
        else:
            img_show = (img_numpy * 255).astype(np.uint8)
        ax_niqe_overlay.imshow(img_show)
        niqe_map_masked = np.ma.masked_invalid(niqe_map_full)
        im_overlay = ax_niqe_overlay.imshow(niqe_map_masked, cmap='RdYlGn_r', alpha=0.5)
        ax_niqe_overlay.set_title('NIQE Overlay (exact)', fontsize=10)
        plt.colorbar(im_overlay, ax=ax_niqe_overlay, fraction=0.046)
    ax_niqe_overlay.axis('off')
    
    # 
    ax_placeholder1 = fig.add_subplot(gs[4, 4])
    ax_placeholder1.axis('off')
    ax_placeholder2 = fig.add_subplot(gs[4, 5])
    ax_placeholder2.axis('off')
    
    # ============ ： ============
    ax_summary = fig.add_subplot(gs[5, :])
    ax_summary.axis('off')
    
    # 
    ggd_status = "OK" if 0.2 < ggd['alpha'] < 1.0 else "ABNORMAL (peaked/light-tailed)"
    eta_max = max(abs(aggd_params[d]['eta']) for d in directions)
    skew_status = "OK" if eta_max < 0.1 else f"SKEWED (max |η|={eta_max:.3f})"
    
    summary_text = f"""
    +================================================================================================+
    | Image Quality Metrics - Detailed Analysis |
    +================================================================================================+
    | Metric | Score | Status | Key Observations |
    +------------------------------------------------------------------------------------------------+
    | BRISQUE | {brisque_data['score']:8.2f} | {'GOOD' if brisque_data['score']<30 else 'MODERATE' if brisque_data['score']<60 else 'POOR':<12} | GGD α={ggd['alpha']:.2f} ({ggd_status}) |
    | NIQE | {niqe_data['score']:8.2f} | {'GOOD' if niqe_data['score']<5 else 'MODERATE' if niqe_data['score']<8 else 'POOR':<12} | Block-wise scores show spatial variation |
    | Noise Level | {noise_data['noise_level']:8.2f} | {'LOW' if noise_data['noise_level']<10 else 'MODERATE' if noise_data['noise_level']<25 else 'HIGH':<12} | Tile-wise map identifies noisy regions |
    +================================================================================================+
    | BRISQUE Feature Analysis: |
    | • MSCN Shape (α): {ggd['alpha']:.3f} → {'Heavy-tailed (natural)' if ggd['alpha']<1 else 'Light-tailed/peaked (unnatural)'} |
    | • Neighbor Skew: {skew_status:<40} |
    | • Correlation asymmetry: σL/σR ratio varies from {min(aggd_params[d]['sigma_l']/(aggd_params[d]['sigma_r']+1e-8) for d in directions):.2f} to {max(aggd_params[d]['sigma_l']/(aggd_params[d]['sigma_r']+1e-8) for d in directions):.2f} |
    +================================================================================================+
    """
    ax_summary.text(0.02, 0.95, summary_text, fontsize=10, family='monospace',
                    verticalalignment='top', transform=ax_summary.transAxes,
                    bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.9))
    
    plt.suptitle(f'Quality Metrics Comprehensive Analysis - {img_id}', fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    
    # 
    if save_dir is not None:
        os.makedirs(save_dir, exist_ok=True)
        save_path = os.path.join(save_dir, f'{img_id}_quality_analysis.png')
        fig.savefig(save_path, dpi=500, bbox_inches='tight')
        plt.close(fig)
        print(f"Quality analysis saved to {save_path}")
        return {'brisque': brisque_data, 'niqe': niqe_data, 'noise': noise_data}, save_path
    
    return {'brisque': brisque_data, 'niqe': niqe_data, 'noise': noise_data}, fig

# FIDLPIPSNIQE
try:
    import lpips
    LPIPS_AVAILABLE = True
except Exception:
    LPIPS_AVAILABLE = False
    print("Warning: lpips not available, will skip LPIPS computation")

try:
    from torchmetrics.image.fid import FrechetInceptionDistance
    FID_AVAILABLE = True
except Exception:
    FID_AVAILABLE = False
    print("Warning: torchmetrics FID not available, will skip FID computation")

try:
    from pyiqa import create_metric
    PYIQA_AVAILABLE = True
except Exception:
    PYIQA_AVAILABLE = False
    print("Warning: pyiqa not available, will skip NIQE computation")


def rgb_to_yuv_no_offset(img):
    """
    img: [B, 3, H, W] 0~1 
    : Y, U, V
    Y : [0, 1]
    U, V : [-0.5, 0.5] ()
    """
    r, g, b = img[:, 0], img[:, 1], img[:, 2]
    
    # BT.601 
    y = 0.299 * r + 0.587 * g + 0.114 * b
    u = 0.492 * (b - y) # -0.147R - 0.289G + 0.436B
    v = 0.877 * (r - y) # 0.615R - 0.515G - 0.100B
    
    return y, u, v


def yuv_to_rgb_no_offset(y, u, v):
    """
    y, u, v: [B, H, W] [B, 1, H, W]
    : rgb [B, 3, H, W]
    """
    # ，
    if y.dim() == 3:
        y = y.unsqueeze(1)
    if u.dim() == 3:
        u = u.unsqueeze(1)
    if v.dim() == 3:
        v = v.unsqueeze(1)

    r = y + 1 / 0.877 * v
    g = y - 0.114 / 0.492 / 0.587 * u - 0.299 / 0.877 / 0.587 * v
    b = y + 1 / 0.492 * u

    # [B, 3, H, W]
    rgb = torch.cat([r, g, b], dim=1)
    
    return rgb

def rgb_to_ycbcr(rgb_tensor):
    """
    RGBYCbCr ()
    ITU-R BT.601
    
    : [Y] [ 0.299 0.587 0.114] [R] [ 0 ]
             [Cb] = [-0.169 -0.331 0.500] [G] + [0.5 ]
             [Cr] [ 0.500 -0.419 -0.081] [B] [0.5 ]
    
    Args:
        rgb_tensor: RGB， (B, 3, H, W) (3, H, W), [0, 1]
        
    Returns:
        ycbcr_tensor: YCbCr， (B, 3, H, W) (3, H, W)
    """
    # RGBYCbCr (3x3)
    transform_matrix = torch.tensor([
        [ 0.299, 0.587, 0.114],
        [-0.169, -0.331, 0.500],
        [ 0.500, -0.419, -0.081]
    ], dtype=rgb_tensor.dtype, device=rgb_tensor.device)
    
    # [0, 0.5, 0.5]
    bias = torch.tensor([0.0, 0.5, 0.5], dtype=rgb_tensor.dtype, device=rgb_tensor.device)
    
    if rgb_tensor.dim() == 4: # (B, 3, H, W)
        # (B, 3, H*W)
        b, c, h, w = rgb_tensor.shape
        rgb_flat = rgb_tensor.reshape(b, 3, -1)
        # : (3, 3) @ (B, 3, H*W) -> (B, 3, H*W)
        ycbcr_flat = torch.einsum('ij,bjk->bik', transform_matrix, rgb_flat)
        # 
        ycbcr_flat = ycbcr_flat + bias.reshape(1, 3, 1)
        # 
        return ycbcr_flat.reshape(b, 3, h, w)
    elif rgb_tensor.dim() == 3: # (3, H, W)
        # (3, H*W)
        c, h, w = rgb_tensor.shape
        rgb_flat = rgb_tensor.reshape(3, -1)
        # : (3, 3) @ (3, H*W) -> (3, H*W)
        ycbcr_flat = transform_matrix @ rgb_flat
        # 
        ycbcr_flat = ycbcr_flat + bias.reshape(3, 1)
        # 
        return ycbcr_flat.reshape(3, h, w)
    else:
        raise ValueError(f"Unsupported tensor dimension: {rgb_tensor.dim()}")


def rgb_to_grayscale(rgb_tensor):
    """
    RGB（YCbCrY）
    ITU-R BT.601: Y = 0.299R + 0.587G + 0.114B
    
    Args:
        rgb_tensor: RGB， (B, 3, H, W) (3, H, W)
        
    Returns:
        grayscale_tensor: ， (B, 1, H, W) (1, H, W)
    """
    return rgb_to_ycbcr(rgb_tensor)[:, 0:1, :, :] if rgb_tensor.dim() == 4 else rgb_to_ycbcr(rgb_tensor)[0:1, :, :]


def _im2patch(im, pch_size, stride=1):
    """
    Transform image to patches for noise estimation.
    Input:
        im: 3 x H x W or 1 x H x W image, numpy format
        pch_size: patch size (int)
        stride: stride (int)
    """
    pch_H = pch_W = pch_size
    stride_H = stride_W = stride
    C, H, W = im.shape
    num_H = len(range(0, H - pch_H + 1, stride_H))
    num_W = len(range(0, W - pch_W + 1, stride_W))
    num_pch = num_H * num_W
    pch = np.zeros((C, pch_H * pch_W, num_pch), dtype=im.dtype)
    kk = 0
    for ii in range(pch_H):
        for jj in range(pch_W):
            temp = im[:, ii:H - pch_H + ii + 1:stride_H, jj:W - pch_W + jj + 1:stride_W]
            pch[:, kk, :] = temp.reshape((C, num_pch))
            kk += 1
    return pch.reshape((C, pch_H, pch_W, num_pch))


def noise_estimate(im, pch_size=8):
    """
     (Chen et al., ICCV 2015)
    : An Efficient Statistical Method for Image Noise Level Estimation
    
    Input:
        im: , H x W x 3 H x W numpy, [0, 1]
        pch_size: patch
    Output:
        noise_level: (), [0, 1]
    """
    if im.ndim == 3 and im.shape[2] == 3:
        im = im.transpose((2, 0, 1)) # H x W x C -> C x H x W
    elif im.ndim == 2:
        im = np.expand_dims(im, axis=0)

    assert im.shape[0] == 3, "Input must be C, H, W"

    pch = _im2patch(im, pch_size, 3) # C x pch_size x pch_size x num_pch
    num_pch = pch.shape[3]
    pch = pch.reshape((-1, num_pch)) # d x num_pch
    d = pch.shape[0]

    mu = pch.mean(axis=1, keepdims=True)
    X = pch - mu
    sigma_X = np.matmul(X, X.transpose()) / num_pch
    sig_value, _ = np.linalg.eigh(sigma_X)
    sig_value.sort()

    for ii in range(-1, -d - 1, -1):
        tau = np.mean(sig_value[:ii])
        if np.sum(sig_value[:ii] > tau) == np.sum(sig_value[:ii] < tau):
            return np.sqrt(tau)
    
    # tau，
    return np.sqrt(max(sig_value[0], 0))


def ycbcr_to_rgb(ycbcr_tensor):
    """
    YCbCrRGB ()
    ITU-R BT.601
    
    : [R] [1.000 0.000 1.403] [Y ]
             [G] = [1.000 -0.344 -0.714] [Cb-0.5]
             [B] [1.000 1.773 0.000] [Cr-0.5]
    
    Args:
        ycbcr_tensor: YCbCr， (B, 3, H, W) (3, H, W)
        
    Returns:
        rgb_tensor: RGB， (B, 3, H, W) (3, H, W), [0, 1]
    """
    # YCbCrRGB (3x3)
    inverse_matrix = torch.tensor([
        [1.000, 0.000, 1.402],
        [1.000, -0.344, -0.714],
        [1.000, 1.772, 0.001]
    ], dtype=ycbcr_tensor.dtype, device=ycbcr_tensor.device)
    
    # [0, -0.5, -0.5] (CbCr)
    bias = torch.tensor([0.0, -0.5, -0.5], dtype=ycbcr_tensor.dtype, device=ycbcr_tensor.device)
    
    if ycbcr_tensor.dim() == 4: # (B, 3, H, W)
        # (B, 3, H*W)
        b, c, h, w = ycbcr_tensor.shape
        ycbcr_flat = ycbcr_tensor.reshape(b, 3, -1)
        # 
        ycbcr_shifted = ycbcr_flat + bias.reshape(1, 3, 1)
        # : (3, 3) @ (B, 3, H*W) -> (B, 3, H*W)
        rgb_flat = torch.einsum('ij,bjk->bik', inverse_matrix, ycbcr_shifted)
        # [0, 1]
        return torch.clamp(rgb_flat.reshape(b, 3, h, w), 0, 1)
    elif ycbcr_tensor.dim() == 3: # (3, H, W)
        # (3, H*W)
        c, h, w = ycbcr_tensor.shape
        ycbcr_flat = ycbcr_tensor.reshape(3, -1)
        # 
        ycbcr_shifted = ycbcr_flat + bias.reshape(3, 1)
        # : (3, 3) @ (3, H*W) -> (3, H*W)
        rgb_flat = inverse_matrix @ ycbcr_shifted
        # [0, 1]
        return torch.clamp(rgb_flat.reshape(3, h, w), 0, 1)
    else:
        raise ValueError(f"Unsupported tensor dimension: {ycbcr_tensor.dim()}")


def compute_curvature(grey_image: torch.Tensor) -> torch.Tensor:
    """
    
    """
    # 
    
    sobel_x_kernel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    sobel_y_kernel = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    
    sobel_x_kernel = sobel_x_kernel.to(grey_image.device)
    sobel_y_kernel = sobel_y_kernel.to(grey_image.device)
    
    f_x = torch.nn.functional.conv2d(grey_image, sobel_x_kernel, padding=1)
    f_y = torch.nn.functional.conv2d(grey_image, sobel_y_kernel, padding=1)
    f_xx = torch.nn.functional.conv2d(f_x, sobel_x_kernel, padding=1)
    f_yy = torch.nn.functional.conv2d(f_y, sobel_y_kernel, padding=1)
    f_xy = torch.nn.functional.conv2d(f_x, sobel_y_kernel, padding=1)
    f_yx = torch.nn.functional.conv2d(f_y, sobel_x_kernel, padding=1)
    
    # Add a small epsilon for numerical stability
    epsilon = 1e-6
    # Calculate First Fundamental Form coefficients (E, F, G)
    E = 1 + f_x**2
    F = f_x * f_y
    G = 1 + f_y**2
    # Calculate Second Fundamental Form coefficients (L, M, N)
    inv_sqrt_detG = 1.0 / torch.sqrt(1 + f_x**2 + f_y**2 + epsilon)
    L = f_xx * inv_sqrt_detG
    M = f_xy * inv_sqrt_detG
    N = f_yy * inv_sqrt_detG
    # Calculate Gaussian Curvature (K)
    K = (L*N - M**2) / (E*G - F**2 + epsilon)
    
    return K

def guided_filter(I, r=3, eps=1e-3):
    """
    guided filter (self-guided): 
    I: [B,1,H,W]
    """
    kernel_size = 2*r+1
    mean_I = F.avg_pool2d(I, kernel_size, 1, r)
    mean_II = F.avg_pool2d(I*I, kernel_size, 1, r)
    var_I = mean_II - mean_I**2
    var_I = torch.clamp(var_I, min=1e-6)

    a = var_I / (var_I + eps)
    b = mean_I - a * mean_I

    mean_a = F.avg_pool2d(a, kernel_size, 1, r)
    mean_b = F.avg_pool2d(b, kernel_size, 1, r)
    q = mean_a * I + mean_b
    return q

# --- ---
def compute_curvature_stable(grey_image: torch.Tensor, sigma_smooth=1.0, eps=1e-6):
    """
    （）
    1. guided filter 
    2. sobel
    3. 
    Input: [B, C, H, W] where C=1
    """
    B, C, H, W = grey_image.shape
    assert C == 1, "Input must be grayscale"

    # Step 1: 
    I_smooth = guided_filter(grey_image, r=3, eps=1e-3)

    # Step 2: （Sobel）
    sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=grey_image.device).view(1,1,3,3)
    sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=grey_image.device).view(1,1,3,3)
    fx = F.conv2d(I_smooth, sobel_x, padding=1)
    fy = F.conv2d(I_smooth, sobel_y, padding=1)

    # Step 3: J = [ fx^2, fx*fy; fx*fy, fy^2 ]
    # （），
    def blur(x):
        return F.avg_pool2d(x, 3, stride=1, padding=1)
    J11 = blur(fx*fx)
    J22 = blur(fy*fy)
    J12 = blur(fx*fy)

    # Step 4: 
    trace = J11 + J22
    det = J11*J22 - J12*J12
    sqrt_term = torch.sqrt(torch.clamp(trace*trace - 4*det, min=1e-8))
    lam1 = 0.5 * (trace + sqrt_term)
    lam2 = 0.5 * (trace - sqrt_term)

    # Step 5: / 
    # lam1 , lam2 
    curvature_strength = torch.sqrt(torch.clamp(lam1 - lam2, min=1e-8))
    anisotropy = (lam1 - lam2) / (lam1 + lam2 + eps)

    return curvature_strength, anisotropy, lam1, lam2


def compute_curvature_gradient(image: torch.Tensor, eps=1e-6):
    """
    （）
    ，，
    Input: [B, C, H, W] where C=3 (RGB) or C=1 (Grayscale)
    Output: （）
    """
    # Step 1: （）
    if image.size(1) == 3:
        gray = rgb_to_grayscale(image)
    else:
        gray = image
    
    curvature, _, _, _ = compute_curvature_stable(gray, sigma_smooth=1.0, eps=eps)
    
    # Step 2: （Sobel）
    sobel_x = torch.tensor([[-1,0,1],[-2,0,2],[-1,0,1]], dtype=torch.float32, device=image.device).view(1,1,3,3)
    sobel_y = torch.tensor([[-1,-2,-1],[0,0,0],[1,2,1]], dtype=torch.float32, device=image.device).view(1,1,3,3)
    curv_fx = F.conv2d(curvature, sobel_x, padding=1)
    curv_fy = F.conv2d(curvature, sobel_y, padding=1)
    
    # Step 3: 
    curv_grad_magnitude = torch.sqrt(curv_fx*curv_fx + curv_fy*curv_fy + eps)
    
    # 
    return gray, curvature, curv_grad_magnitude


class BasicBlock(BaseModule):
    expansion = 1

    def __init__(self,
                 inplanes,
                 planes,
                 stride=1,
                 dilation=1,
                 downsample=None,
                 style='pytorch',
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 dcn=None,
                 plugins=None,
                 init_cfg=None):
        super(BasicBlock, self).__init__(init_cfg)
        assert dcn is None, 'Not implemented yet.'
        assert plugins is None, 'Not implemented yet.'

        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)

        self.conv1 = build_conv_layer(
            conv_cfg,
            inplanes,
            planes,
            3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            bias=False)
        self.add_module(self.norm1_name, norm1)
        self.conv2 = build_conv_layer(
            conv_cfg, planes, planes, 3, padding=1, bias=False)
        self.add_module(self.norm2_name, norm2)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride
        self.dilation = dilation
        self.with_cp = with_cp

    @property
    def norm1(self):
        """nn.Module: normalization layer after the first convolution layer"""
        return getattr(self, self.norm1_name)

    @property
    def norm2(self):
        """nn.Module: normalization layer after the second convolution layer"""
        return getattr(self, self.norm2_name)

    def forward(self, x):
        """Forward function."""

        def _inner_forward(x):
            identity = x

            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            out = self.conv2(out)
            out = self.norm2(out)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        out = self.relu(out)

        return out


class Bottleneck(BaseModule):
    expansion = 4

    def __init__(self,
                 inplanes,
                 planes,
                 stride=1,
                 dilation=1,
                 downsample=None,
                 style='pytorch',
                 with_cp=False,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN'),
                 dcn=None,
                 plugins=None,
                 init_cfg=None):
        """Bottleneck block for ResNet.

        If style is "pytorch", the stride-two layer is the 3x3 conv layer, if
        it is "caffe", the stride-two layer is the first 1x1 conv layer.
        """
        super(Bottleneck, self).__init__(init_cfg)
        assert style in ['pytorch', 'caffe']
        assert dcn is None or isinstance(dcn, dict)
        assert plugins is None or isinstance(plugins, list)
        if plugins is not None:
            allowed_position = ['after_conv1', 'after_conv2', 'after_conv3']
            assert all(p['position'] in allowed_position for p in plugins)

        self.inplanes = inplanes
        self.planes = planes
        self.stride = stride
        self.dilation = dilation
        self.style = style
        self.with_cp = with_cp
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.dcn = dcn
        self.with_dcn = dcn is not None
        self.plugins = plugins
        self.with_plugins = plugins is not None

        if self.with_plugins:
            # collect plugins for conv1/conv2/conv3
            self.after_conv1_plugins = [
                plugin['cfg'] for plugin in plugins
                if plugin['position'] == 'after_conv1'
            ]
            self.after_conv2_plugins = [
                plugin['cfg'] for plugin in plugins
                if plugin['position'] == 'after_conv2'
            ]
            self.after_conv3_plugins = [
                plugin['cfg'] for plugin in plugins
                if plugin['position'] == 'after_conv3'
            ]

        if self.style == 'pytorch':
            self.conv1_stride = 1
            self.conv2_stride = stride
        else:
            self.conv1_stride = stride
            self.conv2_stride = 1

        self.norm1_name, norm1 = build_norm_layer(norm_cfg, planes, postfix=1)
        self.norm2_name, norm2 = build_norm_layer(norm_cfg, planes, postfix=2)
        self.norm3_name, norm3 = build_norm_layer(
            norm_cfg, planes * self.expansion, postfix=3)

        self.conv1 = build_conv_layer(
            conv_cfg,
            inplanes,
            planes,
            kernel_size=1,
            stride=self.conv1_stride,
            bias=False)
        self.add_module(self.norm1_name, norm1)
        fallback_on_stride = False
        if self.with_dcn:
            fallback_on_stride = dcn.pop('fallback_on_stride', False)
        if not self.with_dcn or fallback_on_stride:
            self.conv2 = build_conv_layer(
                conv_cfg,
                planes,
                planes,
                kernel_size=3,
                stride=self.conv2_stride,
                padding=dilation,
                dilation=dilation,
                bias=False)
        else:
            assert self.conv_cfg is None, 'conv_cfg must be None for DCN'
            self.conv2 = build_conv_layer(
                dcn,
                planes,
                planes,
                kernel_size=3,
                stride=self.conv2_stride,
                padding=dilation,
                dilation=dilation,
                bias=False)

        self.add_module(self.norm2_name, norm2)
        self.conv3 = build_conv_layer(
            conv_cfg,
            planes,
            planes * self.expansion,
            kernel_size=1,
            bias=False)
        self.add_module(self.norm3_name, norm3)

        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

        if self.with_plugins:
            self.after_conv1_plugin_names = self.make_block_plugins(
                planes, self.after_conv1_plugins)
            self.after_conv2_plugin_names = self.make_block_plugins(
                planes, self.after_conv2_plugins)
            self.after_conv3_plugin_names = self.make_block_plugins(
                planes * self.expansion, self.after_conv3_plugins)

    def make_block_plugins(self, in_channels, plugins):
        """make plugins for block.

        Args:
            in_channels (int): Input channels of plugin.
            plugins (list[dict]): List of plugins cfg to build.

        Returns:
            list[str]: List of the names of plugin.
        """
        assert isinstance(plugins, list)
        plugin_names = []
        for plugin in plugins:
            plugin = plugin.copy()
            name, layer = build_plugin_layer(
                plugin,
                in_channels=in_channels,
                postfix=plugin.pop('postfix', ''))
            assert not hasattr(self, name), f'duplicate plugin {name}'
            self.add_module(name, layer)
            plugin_names.append(name)
        return plugin_names

    def forward_plugin(self, x, plugin_names):
        out = x
        for name in plugin_names:
            out = getattr(self, name)(out)
        return out

    @property
    def norm1(self):
        """nn.Module: normalization layer after the first convolution layer"""
        return getattr(self, self.norm1_name)

    @property
    def norm2(self):
        """nn.Module: normalization layer after the second convolution layer"""
        return getattr(self, self.norm2_name)

    @property
    def norm3(self):
        """nn.Module: normalization layer after the third convolution layer"""
        return getattr(self, self.norm3_name)

    def forward(self, x):
        """Forward function."""

        def _inner_forward(x):
            identity = x
            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv1_plugin_names)

            out = self.conv2(out)
            out = self.norm2(out)
            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv2_plugin_names)

            out = self.conv3(out)
            out = self.norm3(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv3_plugin_names)

            if self.downsample is not None:
                identity = self.downsample(x)

            out += identity

            return out

        if self.with_cp and x.requires_grad:
            out = cp.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        out = self.relu(out)

        return out


@MODELS.register_module()
class LED_ResNet(BaseModule):

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (Bottleneck, (3, 4, 6, 3)),
        101: (Bottleneck, (3, 4, 23, 3)),
        152: (Bottleneck, (3, 8, 36, 3))
    }

    def __init__(self,
                 depth,
                 in_channels=3,
                 stem_channels=None,
                 base_channels=64,
                 num_stages=4,
                 strides=(1, 2, 2, 2),
                 dilations=(1, 1, 1, 1),
                 out_indices=(0, 1, 2, 3),
                 style='pytorch',
                 deep_stem=False,
                 avg_down=False,
                 w_lut=False, # with or without 3DLUT
                 fea_c_s = [256, 512, 1024],
                 merge_ratio=1.0,
                 frozen_stages=-1,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 norm_eval=True,
                 dcn=None,
                 stage_with_dcn=(False, False, False, False),
                 plugins=None,
                 with_cp=False,
                 zero_init_residual=True,
                 pretrained=None,
                 init_cfg=None,
                 isp_pretrained=None,
                 model=None,
                 is_removedk=True,
                 ISP_version = 'v3_n2s_ccm_global_map_v2',
                 pred_nonlinear_map_channels=3, # 3rgb，1rgb
                 continuous_gamma=False, # gammamap，gamma
                 enable_local_linear=True,
                 enable_global_linear=True,
                 enable_nonlinear=True,
                 normal_image_root=None,
                 dark_image_root=None,
                 ccms_flag=True,
                 nonlinear_use_res_flag=True,
                 concate_features=[],
                 weight_func=None,
                 nonlinear_input='linear_residual',
                 loss_mat_start_epoch=0,
                 loss_curv_start_epoch=0,
                 loss_curv_alpha=0.01,
                 resnet_input=None,
                 img_postprocess=None,
                 glo_ccm_initial_biases=None,
                 # Loss 
                 local_contrast_loss_row=False,
                 local_contrast_loss_weight=0.0, # ，
                 local_lightness_contrast_loss_weight=0.0, # Loss （）
                 local_lightness_contrast_loss_v2_weight=0.0, # Loss （）
                 local_contrast_loss_margin=0.2, # margin loss margin
                 local_contrast_loss_type='margin', # 'margin', 'bg_suppress', 'soft_contrast'
                 # chromaticity loss
                 chromaticity_loss_linear_local_ccm_weight=0.0,
                 chromaticity_loss_linear_glo_ccm_weight=0.0,
                 chromaticity_loss_nonlinear_weight=0.0,
                 desat_loss_nonlinear_weight=0.0,
                 chroma_lc_spa_loss_linear_local_ccm_weight=0.0, # log_chroma_centered_cosine，L_spalc_centered，
                 chroma_lc_spa_loss_linear_glo_ccm_weight=0.0,
                 chroma_lc_spa_loss_nonlinear_weight=0.0, # log_chroma_centered_cosine，L_spalc_centered，
                 chromaticity_loss_linear_local_ccm_type='log_chroma_l2', # 'cosine', 'L1', 'L2', 'softplus', 'log_chroma_l1', 'log_chroma_l2'
                 chromaticity_loss_linear_glo_ccm_type='L1', # 'cosine', 'L1', 'L2', 'softplus', 'log_chroma_l1', 'log_chroma_l2'
                 chromaticity_loss_nonlinear_type='cosine', # 'cosine', 'L1', 'L2', 'softplus', 'log_chroma_l1', 'log_chroma_l2'
                 chromaticity_loss_nonlinear_light_weight_enhance=0.0, # chromaticity loss
                 chromaticity_ignore_dark_pixels=False, # loss
                 chromaticity_dark_pixels_threshold=0.02, # 
                 chromaticity_use_dark_weight=True, # loss
                 # ， [0, 1]
                 normalized_linear_camera_params=False,
                 # Loss 
                 exposure_loss_weight=0.0,
                 expousre_loss_type=['L2', 'L1'], # ['L2', 'L1']
                 adaptive_lift_ratio=1.0,
                 exposure_loss_target=0.2, # Loss 
                 exposure_loss_patch_size=-1, # Loss patch, global exposure
                 exposure_ignore_dark_pixels=False, # loss
                 exposure_ignore_dark_pixels_threshold=0.02, # 
                 exposure_loss_no_suppress_light_pixels=False, # losstarget
                 patch_exposure_tv_loss_weight=0.0, # Patch（TV loss on patch exposure map）
                 L_spa_loss_weight=0.0, # L_spa Loss 
                 ranking_bound=[1.0, 2.0], # Loss patch
                 ranking_max_patchs=5000, # Loss patch，pairpatchs
                 exposure_patch_ranking_loss_nonlinear_weight=0.0, # Loss patchranking loss
                 exposure_patch_ranking_loss_min_diff=0.00, # Loss patchranking loss，ranking loss
                 # GroupNorm, NoneInstanceNorm2d, group=1LayerNorm
                 group_norm_num=None,
                 # loss，
                 img_type_for_loss='nonlinear', # 'linear', 'nonlinear'
                 # L_spa_4D_cosine loss
                 L_spa_4D_cosine_loss_linear_local_ccm_weight=0.0, # 
                 L_spa_4D_cosine_loss_linear_global_ccm_weight=0.0, # linear，linear global ccm
                 L_spa_4D_cosine_loss_nonlinear_weight=0.0, # nonlinear，nonlinear local ccm
                 # L_color loss
                 L_color_loss_linear_weight=0.0,
                 L_color_loss_nonlinear_weight=0.0,
                 L_color_loss_type='L2', # 'L1', 'L2'
                 # relaxed L_color loss 
                 relaxed_L_color_nonlinear_weight=0.0,
                 relaxed_L_color_nonlinear_type='L2', # 'L1', 'L2'
                 relaxed_L_color_nonlinear_margin=0.05, # 0.05 0.05 ， Loss
                 # tv loss
                 tv_loss_weight=0.0,
                 linear_global_y_tv_loss_weight=0.0, # Ytv loss
                 linear_global_y_tv_loss_use_edge_weight=False, # edge weighthessian
                 linear_global_y_tv_loss_reverse_dark_weight=0.0, # weight，0.0
                 linear_global_cbcr_tv_loss_weight=0.0, # global ccmCb/Crtv loss
                 linear_global_cbcr_tv_loss_use_edge_weight=False, # edge weighthessian
                 linear_global_cbcr_tv_loss_reverse_dark_weight=0.0, # weight，0.0
                 nonlinear_y_tv_loss_weight=0.0, # Ytv loss
                 nonlinear_y_tv_loss_use_edge_weight=False, # edge weighthessian
                 nonlinear_y_tv_loss_reverse_dark_weight=0.0, # weight，0.0
                 nonlinear_cbcr_tv_loss_weight=0.0, # Cb/Crtv loss
                 nonlinear_cbcr_tv_loss_use_edge_weight=False, # edge weighthessian
                 nonlinear_cbcr_tv_loss_reverse_dark_weight=0.0, # weight，0.0
                 linear_local_img_tv_loss_weight=0.0, # local ccm
                 linear_local_img_tv_loss_use_edge_weight=False, # edge weighthessian
                 linear_global_img_tv_loss_weight=0.0, # global ccm
                 linear_global_img_tv_loss_use_edge_weight=False, # edge weighthessian
                 linear_global_img_tv_loss_reverse_dark_weight=0.0,
                 nonlinear_img_tv_loss_weight=0.0, # 
                 nonlinear_img_tv_loss_use_edge_weight=False, # edge weighthessian
                 tv_loss_linear_glo_ccm_magnitude=0.0, # 
                 tv_loss_nonlinear_magnitude=0.0, # 
                 # hessian smoothness loss
                 hessian_glo_ccm_weight=0.0, # hessian
                 hessian_glo_ccm_use_edge_weight=False, # edge weighthessian
                 hessian_nonlinear_weight=0.0, # hessian
                 hessian_nonlinear_use_edge_weight=False, # edge weighthessian
                 hessian_glo_ccm_img_magnitude_weight=0.0, # global ccmhessian
                 hessian_glo_ccm_img_magnitude_use_edge_weight=False, # edge weighthessian
                 hessian_nonlinear_img_magnitude_weight=0.0, # nonlinear ccmhessian
                 hessian_nonlinear_img_magnitude_use_edge_weight=False, # edge weighthessian
                 # param tv loss
                 linear_param_tv_loss_weight=0.0,
                 linear_local_ccm_param_tv_loss_weight=0.0,
                 linear_global_ccm_param_tv_loss_weight=0.0,
                 linear_global_ccm_param_tv_loss_use_edge_weight=False,
                 linear_global_ccm_param_tv_loss_relative=False, # True: TV, scale-invariant，TV
                 linear_global_ccm_param_tv_loss_reverse_dark_weight=0.0, # weight，0.0
                 linear_global_ccm_param_tv_loss_relative_tau=0.3, # TV，tauscale-invariant
                 nonlinear_param_tv_loss_weight=0.0,
                 nonlinear_param_tv_loss_use_edge_weight=False,
                 nonlinear_param_tv_loss_relative=False, # True: TV
                 nonlinear_param_tv_loss_reverse_dark_weight=0.0, # weight，0.0
                 nonlinear_param_tv_loss_relative_tau=0.3, # TV
                 # chrom tv loss
                 chrom_linear_glo_ccm_tv_loss_weight=0.0, # global ccmchromaticitytv loss
                 chrom_linear_glo_ccm_tv_loss_use_edge_weight=False, # edge weight
                 chrom_nonlinear_tv_loss_weight=0.0, # chromaticitytv loss
                 chrom_nonlinear_tv_loss_use_edge_weight=False, # edge weight
                # saturation loss
                saturation_loss_weight=0.0,
                saturation_loss_dark_weight=False,
                sat_preserve_loss_weight=0.0,
                # contrast preserve loss
                contrast_preserve_loss_weight=0.0,
                # ycbcr L_spa loss
                nonlinear_y_spa_loss_weight=0.0,
                nonlinear_cb_spa_loss_weight=0.0,
                nonlinear_cr_spa_loss_weight=0.0,
                # n2s loss
                n2s_loss_linear_weight=0.0,
                n2s_loss_linear_glo_ccm_weight=0.0,
                n2s_loss_nonlinear_weight=0.0,
                # range loss
                linear_range_loss_weight=0.0,
                nonlinear_range_loss_weight=0.0,
                # bm3d
                use_bm3d=False,
                # RAW ( default_ISP )
                raw_filter_type='none', # 'none', 'gaussian', 'box', 'bilateral', 'guided', 'median', 'soft_median'
                raw_filter_kernel_size=5,
                raw_filter_sigma=1.0, # sigma
                raw_filter_sigma_color=0.1, # sigma
                raw_filter_sigma_space=1.5, # sigma
                raw_filter_guided_eps=1e-3, # eps
                legacy_v2_predictor=False,
                # 
                metrics_print_interval=5, # ，0
                calculate_perceptual_metrics=False,
                # [3] params_predictor gradient checkpointing
                use_grad_checkpoint=False,
                # edge weight calculator
                edge_weight_dilate_radius=2,
                canny_low_threshold=0.02,
                canny_high_threshold=0.05,
                use_shared_loss_calculator=False,
                skip_isp_loss=False,
                detach_local_for_global=False,
                # imagenet
                use_imagenet_normalization=True,
                # global ccm1
                constrain_largeEqual_identity=False,
                tone_anchor=None,
                linear_floor_beta=50.0,
                ):
        super(LED_ResNet, self).__init__(init_cfg)
        if tone_anchor not in TONE_ANCHORS:
            raise ValueError(f'Unknown tone_anchor: {tone_anchor}')
        self.tone_anchor = tone_anchor
        if not linear_floor_beta > 0:
            raise ValueError('linear_floor_beta must be positive')
        self.linear_floor_beta = float(linear_floor_beta)
        self.use_grad_checkpoint = use_grad_checkpoint # [3]
        self.isp_pretrained = isp_pretrained
        self.zero_init_residual = zero_init_residual
        self.resnet_input = resnet_input
        if depth not in self.arch_settings:
            raise KeyError(f'invalid depth {depth} for resnet')

        block_init_cfg = None
        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be specified at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is None:
            if init_cfg is None:
                self.init_cfg = [
                    dict(type='Kaiming', layer='Conv2d'),
                    dict(
                        type='Constant',
                        val=1,
                        layer=['_BatchNorm', 'GroupNorm'])
                ]
                block = self.arch_settings[depth][0]
                if self.zero_init_residual:
                    if block is BasicBlock:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm2'))
                    elif block is Bottleneck:
                        block_init_cfg = dict(
                            type='Constant',
                            val=0,
                            override=dict(name='norm3'))
        else:
            raise TypeError('pretrained must be a str or None')

        self.depth = depth
        if stem_channels is None:
            stem_channels = base_channels
        self.stem_channels = stem_channels
        self.base_channels = base_channels
        self.num_stages = num_stages
        assert num_stages >= 1 and num_stages <= 4
        self.strides = strides
        self.dilations = dilations
        assert len(strides) == len(dilations) == num_stages
        self.out_indices = out_indices
        assert max(out_indices) < num_stages
        self.style = style
        self.deep_stem = deep_stem
        self.avg_down = avg_down
        self.frozen_stages = frozen_stages
        self.conv_cfg = conv_cfg
        self.norm_cfg = norm_cfg
        self.with_cp = with_cp
        self.norm_eval = norm_eval
        self.dcn = dcn
        self.stage_with_dcn = stage_with_dcn
        if dcn is not None:
            assert len(stage_with_dcn) == num_stages
        self.plugins = plugins
        self.block, stage_blocks = self.arch_settings[depth]
        self.stage_blocks = stage_blocks[:num_stages]
        self.inplanes = stem_channels
        self.w_lut = w_lut
        self.is_removedk = is_removedk
        self.version = ISP_version
        self.ccms_flag = ccms_flag
        self.nonlinear_use_res_flag = nonlinear_use_res_flag # nonlinearskip connection
        self.enable_local_linear = enable_local_linear
        self.enable_global_linear = enable_global_linear
        self.enable_nonlinear = enable_nonlinear
        self.detach_local_for_global = detach_local_for_global
        self.params_predictor = None
        self.nonlinear = None
        self.concate_features = concate_features # 
        self.weight_func = weight_func # 
        self.nonlinear_input = nonlinear_input # ，
        self.continuous_gamma = continuous_gamma # gammamap，gamma
        self.glo_ccm_initial_biases = glo_ccm_initial_biases # global ccm param
        # PSNR/SSIM
        self.normal_image_root = normal_image_root
        self.dark_image_root = dark_image_root
        # loss
        self.loss_mat_start_epoch = loss_mat_start_epoch
        self.loss_curv_start_epoch = loss_curv_start_epoch
        self.loss_curv_alpha = loss_curv_alpha
        self.skip_isp_loss = skip_isp_loss
        self.force_skip_isp_loss = skip_isp_loss
        # Loss 
        self.local_contrast_loss_row = local_contrast_loss_row
        self.local_contrast_loss_weight = local_contrast_loss_weight
        self.local_lightness_contrast_loss_weight = local_lightness_contrast_loss_weight
        self.local_lightness_contrast_loss_v2_weight = local_lightness_contrast_loss_v2_weight
        self.local_contrast_loss_margin = local_contrast_loss_margin
        self.local_contrast_loss_type = local_contrast_loss_type
        # Loss 
        self.chromaticity_loss_linear_local_ccm_weight = chromaticity_loss_linear_local_ccm_weight
        self.chromaticity_loss_linear_glo_ccm_weight = chromaticity_loss_linear_glo_ccm_weight
        self.chromaticity_loss_linear_glo_ccm_type = chromaticity_loss_linear_glo_ccm_type
        self.chromaticity_loss_nonlinear_weight = chromaticity_loss_nonlinear_weight
        self.desat_loss_nonlinear_weight = desat_loss_nonlinear_weight
        self.chroma_lc_spa_loss_linear_local_ccm_weight = chroma_lc_spa_loss_linear_local_ccm_weight
        self.chroma_lc_spa_loss_linear_glo_ccm_weight = chroma_lc_spa_loss_linear_glo_ccm_weight
        self.chroma_lc_spa_loss_nonlinear_weight = chroma_lc_spa_loss_nonlinear_weight
        self.chromaticity_loss_linear_local_ccm_type = chromaticity_loss_linear_local_ccm_type
        self.chromaticity_loss_nonlinear_type = chromaticity_loss_nonlinear_type
        self.chromaticity_loss_nonlinear_light_weight_enhance = chromaticity_loss_nonlinear_light_weight_enhance
        self.chromaticity_ignore_dark_pixels = chromaticity_ignore_dark_pixels
        self.chromaticity_dark_pixels_threshold = chromaticity_dark_pixels_threshold
        self.chromaticity_use_dark_weight = chromaticity_use_dark_weight
        # ，，
        self.img_postprocess = img_postprocess
        # ， [0, 1]
        self.normalized_linear_camera_params = normalized_linear_camera_params
        # Loss 
        self.exposure_loss_weight = torch.tensor(exposure_loss_weight)
        self.expousre_loss_type = expousre_loss_type
        self.adaptive_lift_ratio = adaptive_lift_ratio
        self.exposure_loss_target = exposure_loss_target
        self.exposure_loss_patch_size = exposure_loss_patch_size
        self.exposure_ignore_dark_pixels = exposure_ignore_dark_pixels
        self.exposure_ignore_dark_pixels_threshold = exposure_ignore_dark_pixels_threshold
        self.exposure_loss_no_suppress_light_pixels = exposure_loss_no_suppress_light_pixels
        self.patch_exposure_tv_loss_weight = patch_exposure_tv_loss_weight
        self.L_spa_loss_weight = L_spa_loss_weight
        self.exposure_patch_ranking_loss_nonlinear_weight = exposure_patch_ranking_loss_nonlinear_weight
        self.exposure_patch_ranking_loss_min_diff = exposure_patch_ranking_loss_min_diff
        self.L_spa = L_spa()
        self.L_spa_4D_cosine = L_spa_4D_cosine()
        self.hessian_smoothness_loss = HessianSmoothnessLoss()
        self.fidelity_ranking_loss = FidelityRankingLoss(min_diff=self.exposure_patch_ranking_loss_min_diff,
                                                         lower_bound_alpha=ranking_bound[0],
                                                         upper_bound_alpha=ranking_bound[1])
        self.ranking_max_patchs = ranking_max_patchs
        # GroupNorm, NoneInstanceNorm2d, group=1LayerNorm
        self.group_norm_num = group_norm_num
        # loss，
        self.img_type_for_loss = img_type_for_loss
        # L_spa_4D_cosine loss
        self.L_spa_4D_cosine_loss_linear_local_ccm_weight = L_spa_4D_cosine_loss_linear_local_ccm_weight
        self.L_spa_4D_cosine_loss_linear_global_ccm_weight = L_spa_4D_cosine_loss_linear_global_ccm_weight
        self.L_spa_4D_cosine_loss_nonlinear_weight = L_spa_4D_cosine_loss_nonlinear_weight
        # L_color loss
        self.L_color_loss_linear_weight = L_color_loss_linear_weight
        self.L_color_loss_nonlinear_weight = L_color_loss_nonlinear_weight
        self.L_color_loss_type = L_color_loss_type
        # relaxed L_color loss 
        self.relaxed_L_color_nonlinear_weight = relaxed_L_color_nonlinear_weight
        self.relaxed_L_color_nonlinear_type = relaxed_L_color_nonlinear_type
        self.relaxed_L_color_nonlinear_margin = relaxed_L_color_nonlinear_margin
        # tv loss
        self.tv_loss_weight = tv_loss_weight
        self.linear_global_y_tv_loss_weight = linear_global_y_tv_loss_weight
        self.linear_global_y_tv_loss_use_edge_weight = linear_global_y_tv_loss_use_edge_weight
        self.linear_global_y_tv_loss_reverse_dark_weight = linear_global_y_tv_loss_reverse_dark_weight
        self.linear_global_cbcr_tv_loss_weight = linear_global_cbcr_tv_loss_weight
        self.linear_global_cbcr_tv_loss_use_edge_weight = linear_global_cbcr_tv_loss_use_edge_weight
        self.linear_global_cbcr_tv_loss_reverse_dark_weight = linear_global_cbcr_tv_loss_reverse_dark_weight
        self.nonlinear_y_tv_loss_weight = nonlinear_y_tv_loss_weight
        self.nonlinear_y_tv_loss_use_edge_weight = nonlinear_y_tv_loss_use_edge_weight
        self.nonlinear_y_tv_loss_reverse_dark_weight = nonlinear_y_tv_loss_reverse_dark_weight
        self.nonlinear_cbcr_tv_loss_weight = nonlinear_cbcr_tv_loss_weight
        self.nonlinear_cbcr_tv_loss_use_edge_weight = nonlinear_cbcr_tv_loss_use_edge_weight
        self.nonlinear_cbcr_tv_loss_reverse_dark_weight = nonlinear_cbcr_tv_loss_reverse_dark_weight
        self.linear_local_img_tv_loss_weight = linear_local_img_tv_loss_weight
        self.linear_local_img_tv_loss_use_edge_weight = linear_local_img_tv_loss_use_edge_weight
        self.linear_global_img_tv_loss_weight = linear_global_img_tv_loss_weight
        self.linear_global_img_tv_loss_use_edge_weight = linear_global_img_tv_loss_use_edge_weight
        self.linear_global_img_tv_loss_reverse_dark_weight = linear_global_img_tv_loss_reverse_dark_weight
        self.nonlinear_img_tv_loss_weight = nonlinear_img_tv_loss_weight
        self.nonlinear_img_tv_loss_use_edge_weight = nonlinear_img_tv_loss_use_edge_weight
        self.tv_loss_linear_glo_ccm_magnitude = tv_loss_linear_glo_ccm_magnitude
        self.tv_loss_nonlinear_magnitude = tv_loss_nonlinear_magnitude
        # hessian smoothness loss
        self.hessian_glo_ccm_weight = hessian_glo_ccm_weight
        self.hessian_glo_ccm_use_edge_weight = hessian_glo_ccm_use_edge_weight
        self.hessian_nonlinear_weight = hessian_nonlinear_weight
        self.hessian_nonlinear_use_edge_weight = hessian_nonlinear_use_edge_weight
        self.hessian_glo_ccm_img_magnitude_weight = hessian_glo_ccm_img_magnitude_weight
        self.hessian_glo_ccm_img_magnitude_use_edge_weight = hessian_glo_ccm_img_magnitude_use_edge_weight
        self.hessian_nonlinear_img_magnitude_weight = hessian_nonlinear_img_magnitude_weight
        self.hessian_nonlinear_img_magnitude_use_edge_weight = hessian_nonlinear_img_magnitude_use_edge_weight
        # param tv loss
        self.linear_param_tv_loss_weight = linear_param_tv_loss_weight
        self.linear_local_ccm_param_tv_loss_weight = linear_local_ccm_param_tv_loss_weight
        self.linear_global_ccm_param_tv_loss_weight = linear_global_ccm_param_tv_loss_weight
        self.linear_global_ccm_param_tv_loss_reverse_dark_weight = linear_global_ccm_param_tv_loss_reverse_dark_weight
        self.linear_global_ccm_param_tv_loss_use_edge_weight = linear_global_ccm_param_tv_loss_use_edge_weight
        self.linear_global_ccm_param_tv_loss_relative = linear_global_ccm_param_tv_loss_relative
        self.linear_global_ccm_param_tv_loss_relative_tau = linear_global_ccm_param_tv_loss_relative_tau
        self.nonlinear_param_tv_loss_weight = nonlinear_param_tv_loss_weight
        self.nonlinear_param_tv_loss_reverse_dark_weight = nonlinear_param_tv_loss_reverse_dark_weight
        self.nonlinear_param_tv_loss_use_edge_weight = nonlinear_param_tv_loss_use_edge_weight
        self.nonlinear_param_tv_loss_relative = nonlinear_param_tv_loss_relative
        self.nonlinear_param_tv_loss_relative_tau = nonlinear_param_tv_loss_relative_tau
        # chrom tv loss
        self.chrom_linear_glo_ccm_tv_loss_weight = chrom_linear_glo_ccm_tv_loss_weight
        self.chrom_linear_glo_ccm_tv_loss_use_edge_weight = chrom_linear_glo_ccm_tv_loss_use_edge_weight
        self.chrom_nonlinear_tv_loss_weight = chrom_nonlinear_tv_loss_weight
        self.chrom_nonlinear_tv_loss_use_edge_weight = chrom_nonlinear_tv_loss_use_edge_weight
        # saturation loss
        self.saturation_loss_weight = saturation_loss_weight
        self.saturation_loss_dark_weight = saturation_loss_dark_weight
        self.sat_preserve_loss_weight = sat_preserve_loss_weight # 
        # contrast preserve loss
        self.contrast_preserve_loss_weight = contrast_preserve_loss_weight
        # ycbcr L_spa loss
        self.nonlinear_y_spa_loss_weight = nonlinear_y_spa_loss_weight
        self.nonlinear_cb_spa_loss_weight = nonlinear_cb_spa_loss_weight
        self.nonlinear_cr_spa_loss_weight = nonlinear_cr_spa_loss_weight
        # n2s loss
        self.n2s_loss_linear_weight = n2s_loss_linear_weight
        self.n2s_loss_linear_glo_ccm_weight = n2s_loss_linear_glo_ccm_weight
        self.n2s_loss_nonlinear_weight = n2s_loss_nonlinear_weight
        # range loss
        self.linear_range_loss_weight = linear_range_loss_weight
        self.nonlinear_range_loss_weight = nonlinear_range_loss_weight
        
        self.masker = Masker(width=3, mode='interpolate', infer_single_pass=False, include_mask_as_input=False)
        # bm3d
        self.use_bm3d = use_bm3d
        if self.use_bm3d and not BM3D_TORCH_AVAILABLE:
            warnings.warn(
                'use_bm3d=True but pytorch_bm3d is unavailable; '
                'disabling BM3D denoising for this model instance.')
            self.use_bm3d = False
        # RAW
        self.raw_filter_type = raw_filter_type
        self.legacy_v2_predictor = legacy_v2_predictor
        self.raw_filter = create_filter(
            filter_type=raw_filter_type,
            kernel_size=raw_filter_kernel_size,
            sigma=raw_filter_sigma,
            sigma_color=raw_filter_sigma_color,
            sigma_space=raw_filter_sigma_space,
            guided_eps=raw_filter_guided_eps
        )
        
        # edge weight calculator
        self.edge_weight_dilate_radius = edge_weight_dilate_radius
        self.canny_low_threshold = canny_low_threshold
        self.canny_high_threshold = canny_high_threshold

        # imagenet normalization
        self.use_imagenet_normalization = use_imagenet_normalization
        # global ccm1
        self.constrain_largeEqual_identity = constrain_largeEqual_identity

        self.use_shared_loss_calculator = use_shared_loss_calculator
        if use_shared_loss_calculator:
            self.isp_loss_calc = ISPEnhancementLossCalculator(
                chromaticity_loss_nonlinear_weight=chromaticity_loss_nonlinear_weight,
                chromaticity_loss_nonlinear_type=chromaticity_loss_nonlinear_type,
                chromaticity_loss_linear_local_ccm_weight=chromaticity_loss_linear_local_ccm_weight,
                chromaticity_loss_linear_local_ccm_type=chromaticity_loss_linear_local_ccm_type,
                chromaticity_loss_linear_glo_ccm_weight=chromaticity_loss_linear_glo_ccm_weight,
                chromaticity_loss_linear_glo_ccm_type=chromaticity_loss_linear_glo_ccm_type,
                chromaticity_loss_nonlinear_light_weight_enhance=chromaticity_loss_nonlinear_light_weight_enhance,
                chromaticity_ignore_dark_pixels=chromaticity_ignore_dark_pixels,
                chromaticity_dark_pixels_threshold=chromaticity_dark_pixels_threshold,
                chromaticity_use_dark_weight=chromaticity_use_dark_weight,
                desat_loss_nonlinear_weight=desat_loss_nonlinear_weight,
                chroma_lc_spa_loss_nonlinear_weight=chroma_lc_spa_loss_nonlinear_weight,
                chroma_lc_spa_loss_linear_local_ccm_weight=chroma_lc_spa_loss_linear_local_ccm_weight,
                chroma_lc_spa_loss_linear_glo_ccm_weight=chroma_lc_spa_loss_linear_glo_ccm_weight,
                exposure_loss_weight=exposure_loss_weight,
                expousre_loss_type=expousre_loss_type,
                adaptive_lift_ratio=adaptive_lift_ratio,
                exposure_loss_target=exposure_loss_target,
                exposure_loss_patch_size=exposure_loss_patch_size,
                exposure_ignore_dark_pixels=exposure_ignore_dark_pixels,
                exposure_loss_no_suppress_light_pixels=exposure_loss_no_suppress_light_pixels,
                tone_anchor=tone_anchor,
                patch_exposure_tv_loss_weight=patch_exposure_tv_loss_weight,
                exposure_patch_ranking_loss_nonlinear_weight=exposure_patch_ranking_loss_nonlinear_weight,
                ranking_max_patchs=ranking_max_patchs,
                ranking_bound=ranking_bound,
                exposure_patch_ranking_loss_min_diff=exposure_patch_ranking_loss_min_diff,
                L_spa_loss_weight=L_spa_loss_weight,
                L_spa_4D_cosine_loss_linear_local_ccm_weight=L_spa_4D_cosine_loss_linear_local_ccm_weight,
                L_spa_4D_cosine_loss_linear_global_ccm_weight=L_spa_4D_cosine_loss_linear_global_ccm_weight,
                L_spa_4D_cosine_loss_nonlinear_weight=L_spa_4D_cosine_loss_nonlinear_weight,
                L_color_loss_linear_weight=L_color_loss_linear_weight,
                L_color_loss_nonlinear_weight=L_color_loss_nonlinear_weight,
                L_color_loss_type=L_color_loss_type,
                relaxed_L_color_nonlinear_weight=relaxed_L_color_nonlinear_weight,
                relaxed_L_color_nonlinear_type=relaxed_L_color_nonlinear_type,
                relaxed_L_color_nonlinear_margin=relaxed_L_color_nonlinear_margin,
                tv_loss_weight=tv_loss_weight,
                tv_loss_linear_glo_ccm_magnitude=tv_loss_linear_glo_ccm_magnitude,
                tv_loss_nonlinear_magnitude=tv_loss_nonlinear_magnitude,
                linear_local_img_tv_loss_weight=linear_local_img_tv_loss_weight,
                linear_local_img_tv_loss_use_edge_weight=linear_local_img_tv_loss_use_edge_weight,
                linear_global_img_tv_loss_weight=linear_global_img_tv_loss_weight,
                linear_global_img_tv_loss_use_edge_weight=linear_global_img_tv_loss_use_edge_weight,
                linear_global_img_tv_loss_reverse_dark_weight=linear_global_img_tv_loss_reverse_dark_weight,
                nonlinear_img_tv_loss_weight=nonlinear_img_tv_loss_weight,
                nonlinear_img_tv_loss_use_edge_weight=nonlinear_img_tv_loss_use_edge_weight,
                linear_param_tv_loss_weight=linear_param_tv_loss_weight,
                linear_local_ccm_param_tv_loss_weight=linear_local_ccm_param_tv_loss_weight,
                linear_local_ccm_param_tv_loss_use_edge_weight=False,
                linear_global_ccm_param_tv_loss_weight=linear_global_ccm_param_tv_loss_weight,
                linear_global_ccm_param_tv_loss_use_edge_weight=linear_global_ccm_param_tv_loss_use_edge_weight,
                linear_global_ccm_param_tv_loss_reverse_dark_weight=linear_global_ccm_param_tv_loss_reverse_dark_weight,
                linear_global_ccm_param_tv_loss_relative=linear_global_ccm_param_tv_loss_relative,
                linear_global_ccm_param_tv_loss_relative_tau=linear_global_ccm_param_tv_loss_relative_tau,
                nonlinear_param_tv_loss_weight=nonlinear_param_tv_loss_weight,
                nonlinear_param_tv_loss_use_edge_weight=nonlinear_param_tv_loss_use_edge_weight,
                nonlinear_param_tv_loss_reverse_dark_weight=nonlinear_param_tv_loss_reverse_dark_weight,
                nonlinear_param_tv_loss_relative=nonlinear_param_tv_loss_relative,
                nonlinear_param_tv_loss_relative_tau=nonlinear_param_tv_loss_relative_tau,
                chrom_linear_glo_ccm_tv_loss_weight=chrom_linear_glo_ccm_tv_loss_weight,
                chrom_linear_glo_ccm_tv_loss_use_edge_weight=chrom_linear_glo_ccm_tv_loss_use_edge_weight,
                chrom_nonlinear_tv_loss_weight=chrom_nonlinear_tv_loss_weight,
                chrom_nonlinear_tv_loss_use_edge_weight=chrom_nonlinear_tv_loss_use_edge_weight,
                linear_global_y_tv_loss_weight=linear_global_y_tv_loss_weight,
                linear_global_y_tv_loss_use_edge_weight=linear_global_y_tv_loss_use_edge_weight,
                linear_global_y_tv_loss_reverse_dark_weight=linear_global_y_tv_loss_reverse_dark_weight,
                linear_global_cbcr_tv_loss_weight=linear_global_cbcr_tv_loss_weight,
                linear_global_cbcr_tv_loss_use_edge_weight=linear_global_cbcr_tv_loss_use_edge_weight,
                linear_global_cbcr_tv_loss_reverse_dark_weight=linear_global_cbcr_tv_loss_reverse_dark_weight,
                nonlinear_y_tv_loss_weight=nonlinear_y_tv_loss_weight,
                nonlinear_y_tv_loss_use_edge_weight=nonlinear_y_tv_loss_use_edge_weight,
                nonlinear_y_tv_loss_reverse_dark_weight=nonlinear_y_tv_loss_reverse_dark_weight,
                nonlinear_cbcr_tv_loss_weight=nonlinear_cbcr_tv_loss_weight,
                nonlinear_cbcr_tv_loss_use_edge_weight=nonlinear_cbcr_tv_loss_use_edge_weight,
                nonlinear_cbcr_tv_loss_reverse_dark_weight=nonlinear_cbcr_tv_loss_reverse_dark_weight,
                hessian_glo_ccm_weight=hessian_glo_ccm_weight,
                hessian_glo_ccm_use_edge_weight=hessian_glo_ccm_use_edge_weight,
                hessian_glo_ccm_img_magnitude_weight=hessian_glo_ccm_img_magnitude_weight,
                hessian_glo_ccm_img_magnitude_use_edge_weight=hessian_glo_ccm_img_magnitude_use_edge_weight,
                hessian_nonlinear_weight=hessian_nonlinear_weight,
                hessian_nonlinear_use_edge_weight=hessian_nonlinear_use_edge_weight,
                hessian_nonlinear_img_magnitude_weight=hessian_nonlinear_img_magnitude_weight,
                hessian_nonlinear_img_magnitude_use_edge_weight=hessian_nonlinear_img_magnitude_use_edge_weight,
                sat_preserve_loss_weight=sat_preserve_loss_weight,
                contrast_preserve_loss_weight=contrast_preserve_loss_weight,
                saturation_loss_weight=saturation_loss_weight,
                saturation_loss_dark_weight=saturation_loss_dark_weight,
                n2s_loss_linear_weight=n2s_loss_linear_weight,
                n2s_loss_linear_glo_ccm_weight=n2s_loss_linear_glo_ccm_weight,
                n2s_loss_nonlinear_weight=n2s_loss_nonlinear_weight,
                linear_range_loss_weight=linear_range_loss_weight,
                nonlinear_range_loss_weight=nonlinear_range_loss_weight,
                nonlinear_y_spa_loss_weight=nonlinear_y_spa_loss_weight,
                nonlinear_cb_spa_loss_weight=nonlinear_cb_spa_loss_weight,
                nonlinear_cr_spa_loss_weight=nonlinear_cr_spa_loss_weight,
                img_type_for_loss=img_type_for_loss,
                exposure_ignore_dark_pixels_threshold=exposure_ignore_dark_pixels_threshold,
                edge_weight_dilate_radius=edge_weight_dilate_radius,
                canny_low_threshold=canny_low_threshold,
                canny_high_threshold=canny_high_threshold,
            )

        # ISP module initialization (v3_n2s_ccm_global_map_v2 only)
        if self.enable_local_linear or self.enable_global_linear:
            self.params_predictor = YYX_Matrix_Predictor_v2_global_map(attn_drop=0.1, proj_drop=0.1, head_drop=0.2,
                                                            group_norm_num=self.group_norm_num, num_elements=9,
                                                            glo_ccm_initial_biases=self.glo_ccm_initial_biases,
                                                            use_grad_checkpoint=self.use_grad_checkpoint,
                                                            constrain_largeEqual_identity=self.constrain_largeEqual_identity,
                                                            )
        if self.enable_nonlinear:
            self.nonlinear = YYXColor_Level_Process_gamma(input_channels=3+len(concate_features),
                                                        weight_func=self.weight_func,
                                                        concate_features=self.concate_features,
                                                        pred_map_channels=pred_nonlinear_map_channels,
                                                        continuous_gamma=self.continuous_gamma,
                                                        gamma_min=0.1,
                                                        gamma_max=5.0)
        
        self.model = model
        
        if self.model == "Raw-adapter":
            self.pre_encoder = Input_level_Adapeter(mode = dict(type='low'), lut_dim = 32, k_size=3, w_lut=True) 
            self.model_adapter = Model_level_Adapeter(in_c=3, in_dim=12, w_lut=True)
            self.merge_1 = Merge_block(fea_c=64, ada_c=12, mid_c=32, return_ada=True)
            self.merge_2 = Merge_block(fea_c=128, ada_c=24, mid_c=32, return_ada=True)
            self.merge_3 = Merge_block(fea_c=256, ada_c=48, mid_c=64, return_ada=False)
            self.merge_blocks = [self.merge_1, self.merge_2, self.merge_3]
            self.merge_ratio = merge_ratio # Feature Merge Ratio
        elif self.model == "Enhancer":
            self.enhancer = FeatEnHancer(in_channels)
        elif self.model == "LIS":
            self.AdaD = nn.ModuleList([
                nn.Sequential(
                    nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
                    # nn.MaxPool2d(kernel_size=1, stride=1, padding=0),
                    # nn.MaxPool2d(kernel_size=2, stride=1),
                    # AdaDConv(in_channels=64, kernel_size=3, stride=2, groups=64),
                ),
                AdaDConv(in_channels=fea_c_s[0], kernel_size=3, stride=1, groups=fea_c_s[0]),
                AdaDConv(in_channels=fea_c_s[1], kernel_size=3, stride=1, groups=fea_c_s[1]),
                AdaDConv(in_channels=fea_c_s[2], kernel_size=3, stride=1, groups=fea_c_s[2]),
            ])
        elif self.model == "RAOD":
            self.pre_processor = Adaptive_Module(in_ch=3, nf=16, gamma_range=[1.,4.])
        elif self.model == "IA_ISP":
            self.pre_processor = ImageProcessor(cfg)
        
        if self.resnet_input is not None:
            for feat_input in self.resnet_input:
                if feat_input == "linear_camera_params":
                    in_channels += 12
        self._make_stem_layer(in_channels, stem_channels)
        self.fea_c_s = fea_c_s
        
        self.res_layers = []
        for i, num_blocks in enumerate(self.stage_blocks):
            stride = strides[i]
            dilation = dilations[i]
            dcn = self.dcn if self.stage_with_dcn[i] else None
            if plugins is not None:
                stage_plugins = self.make_stage_plugins(plugins, i)
            else:
                stage_plugins = None
            planes = base_channels * 2**i
            res_layer = self.make_res_layer(
                block=self.block,
                inplanes=self.inplanes,
                planes=planes,
                num_blocks=num_blocks,
                stride=stride,
                dilation=dilation,
                style=self.style,
                avg_down=self.avg_down,
                with_cp=with_cp,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                dcn=dcn,
                plugins=stage_plugins,
                init_cfg=block_init_cfg)
            self.inplanes = planes * self.block.expansion
            layer_name = f'layer{i + 1}'
            self.add_module(layer_name, res_layer)
            self.res_layers.append(layer_name)

        self._freeze_stages()

        self.feat_dim = self.block.expansion * base_channels * 2**(
            len(self.stage_blocks) - 1)

        _has_show_dir = '--show-dir' in sys.argv and sys.argv[sys.argv.index('--show-dir') + 1:2+sys.argv.index('--show-dir')] != []
        self.calculate_perceptual_metrics = calculate_perceptual_metrics or _has_show_dir

        # （）
        # metric，EMA deepcopy
        self.lpips_net = None
        self.niqe_metric = None
        metrics_device = get_current_device_type()
        if metrics_device == 'cpu':
            metrics_device = 'cpu'
        if self.calculate_perceptual_metrics and LPIPS_AVAILABLE:
            try:
                self.lpips_net = lpips.LPIPS(net='alex', verbose=False)
                self.lpips_net = self.lpips_net.to(device=metrics_device)
                print("======= [Metrics] LPIPS model initialized =======")
            except Exception as e:
                print(f"[Metrics] LPIPS model initialization failed: {e}")
        
        if self.calculate_perceptual_metrics and PYIQA_AVAILABLE:
            try:
                self.niqe_metric = create_metric('niqe', device=metrics_device)
                print("======= [Metrics] NIQE metric initialized =======")
            except Exception as e:
                print(f"[Metrics] NIQE metric initialization failed: {e}")

        # 
        self.metrics_print_interval = metrics_print_interval
        
        # 
        self.metrics_accumulator = default_quality_metrics_accumulator()
        
        self.edge_weight_extractor = RobustEdgeWeightCalculator(
            dilate_radius=self.edge_weight_dilate_radius,
            canny_low_threshold=self.canny_low_threshold,
            canny_high_threshold=self.canny_high_threshold,
        )
        
        # ========== ==========
        # True， BRISQUE/NIQE/Noise Level 
        # model.visualize_quality_metrics = True 
        from mmengine.logging import MMLogger
        logger = MMLogger.get_current_instance()
        if hasattr(logger, 'log_file') and logger.log_file is not None:
            # log_file: work_dirs/xxx/timestamp/xxx.log
            # timestamp
            self.log_dir = os.path.dirname(logger.log_file)
            self.quality_metrics_vis_dir = os.path.join(self.log_dir, 'quality_metrics_vis')
            self.ycbcr_vis_dir = os.path.join(self.log_dir, 'ycbcr_vis')
            self.ranking_vis_dir = os.path.join(self.log_dir, 'ranking_vis')
            self.local_ccm_chromaticity_vis_dir = os.path.join(self.log_dir, 'local_ccm_chromaticity_vis')
            self.local_img_tv_loss_vis_dir = os.path.join(self.log_dir, 'local_img_tv_loss_vis')
            self.linear_global_y_tv_loss_vis_dir = os.path.join(self.log_dir, 'linear_global_y_tv_loss_vis')
            self.linear_global_cbcr_tv_loss_vis_dir = os.path.join(self.log_dir, 'linear_global_cbcr_tv_loss_vis')
            self.global_ccm_chromaticity_vis_dir = os.path.join(self.log_dir, 'global_ccm_chromaticity_vis')
            self.nonlinear_chromaticity_vis_dir = os.path.join(self.log_dir, 'nonlinear_ccm_chromaticity_vis')
            self.glo_ccm_param_tv_loss_vis_dir = os.path.join(self.log_dir, 'glo_ccm_param_tv_loss_vis')
            self.nonlinear_param_tv_loss_vis_dir = os.path.join(self.log_dir, 'nonlinear_param_tv_loss_vis')
            self.glo_ccm_param_hessian_loss_vis_dir = os.path.join(self.log_dir, 'glo_ccm_param_hessian_loss_vis')
            self.linear_glo_ccm_img_tv_loss_vis_dir = os.path.join(self.log_dir, 'linear_glo_ccm_img_tv_loss_vis')
            self.nonlinear_img_tv_loss_vis_dir = os.path.join(self.log_dir, 'nonlinear_img_tv_loss_vis')
            self.linear_glo_ccm_img_magnitude_vis_dir = os.path.join(self.log_dir, 'linear_glo_ccm_img_magnitude_vis')
            self.nonlinear_img_magnitude_vis_dir = os.path.join(self.log_dir, 'nonlinear_img_magnitude_vis')
            self.linear_glo_ccm_chrom_tv_loss_vis_dir = os.path.join(self.log_dir, 'linear_glo_ccm_chrom_tv_loss_vis')
            self.nonlinear_chrom_tv_loss_vis_dir = os.path.join(self.log_dir, 'nonlinear_chrom_tv_loss_vis')
            self.nonlinear_y_tv_loss_vis_dir = os.path.join(self.log_dir, 'nonlinear_y_tv_loss_vis')
            self.nonlinear_cbcr_tv_loss_vis_dir = os.path.join(self.log_dir, 'nonlinear_cbcr_tv_loss_vis')
            self.sat_preserve_loss_vis_dir = os.path.join(self.log_dir, 'sat_preserve_loss_vis')
        else:
            # logger，
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            self.log_dir = 'work_dirs'
            self.quality_metrics_vis_dir = f'{self.log_dir}/quality_metrics_vis_{timestamp}'
            self.ranking_vis_dir = f'{self.log_dir}/ranking_vis_{timestamp}'
            self.local_ccm_chromaticity_vis_dir = f'{self.log_dir}/local_ccm_chromaticity_vis_{timestamp}'
            self.local_img_tv_loss_vis_dir = f'{self.log_dir}/local_img_tv_loss_vis_{timestamp}'
            self.linear_global_y_tv_loss_vis_dir = f'{self.log_dir}/linear_global_y_tv_loss_vis_{timestamp}'
            self.linear_global_cbcr_tv_loss_vis_dir = f'{self.log_dir}/linear_global_cbcr_tv_loss_vis_{timestamp}'
            self.global_ccm_chromaticity_vis_dir = f'{self.log_dir}/global_ccm_chromaticity_vis_{timestamp}'
            self.nonlinear_chromaticity_vis_dir = f'{self.log_dir}/nonlinear_chromaticity_vis_{timestamp}'
            self.glo_ccm_param_tv_loss_vis_dir = f'{self.log_dir}/glo_ccm_param_tv_loss_vis_{timestamp}'
            self.nonlinear_param_tv_loss_vis_dir = f'{self.log_dir}/nonlinear_param_tv_loss_vis_{timestamp}'
            self.glo_ccm_param_hessian_loss_vis_dir = f'{self.log_dir}/glo_ccm_param_hessian_loss_vis_{timestamp}'
            self.linear_glo_ccm_img_tv_loss_vis_dir = f'{self.log_dir}/glo_ccm_img_tv_loss_vis_{timestamp}'
            self.nonlinear_img_tv_loss_vis_dir = f'{self.log_dir}/nonlinear_img_tv_loss_vis_{timestamp}'
            self.linear_glo_ccm_img_magnitude_vis_dir = f'{self.log_dir}/linear_glo_ccm_img_magnitude_vis_{timestamp}'
            self.nonlinear_img_magnitude_vis_dir = f'{self.log_dir}/nonlinear_img_magnitude_vis_{timestamp}'
            self.linear_glo_ccm_chrom_tv_loss_vis_dir = f'{self.log_dir}/linear_glo_ccm_chrom_tv_loss_vis_{timestamp}'
            self.nonlinear_chrom_tv_loss_vis_dir = f'{self.log_dir}/nonlinear_chrom_tv_loss_vis_{timestamp}'
            self.nonlinear_y_tv_loss_vis_dir = f'{self.log_dir}/nonlinear_y_img_tv_loss_vis_{timestamp}'
            self.nonlinear_cbcr_tv_loss_vis_dir = f'{self.log_dir}/nonlinear_cbcr_tv_loss_vis_{timestamp}'
            self.sat_preserve_loss_vis_dir = f'{self.log_dir}/sat_preserve_loss_vis_{timestamp}'
        
        self.visualize_quality_metrics = False
        self.visualize_waveform = False
        self.visualize_ycbcr = False
        self.visualize_ranking = False
        self.visualize_local_ccm_chromaticity = False
        self.visualize_local_img_tv_loss = False
        self.visualize_linear_global_y_tv_loss = False
        self.visualize_linear_global_cbcr_tv_loss = False
        self.visualize_global_ccm_chromaticity = False
        self.visualize_nonlinear_chromaticity = False
        self.visualize_glo_ccm_param_tv_loss = False
        self.visualize_nonlinear_param_tv_loss = False
        self.visualize_glo_ccm_param_hessian_loss = False
        self.visualize_linear_glo_ccm_img_tv_loss = False
        self.visualize_nonlinear_img_tv_loss = False
        self.visualize_linear_glo_ccm_img_magnitude = False
        self.visualize_nonlinear_img_magnitude = False
        self.visualize_linear_glo_ccm_chrom_tv_loss = False
        self.visualize_nonlinear_chrom_tv_loss = False
        self.visualize_nonlinear_y_tv_loss = False
        self.visualize_nonlinear_cbcr_tv_loss = False
        self.visualize_sat_preserve_loss = False

        if self.visualize_quality_metrics: os.makedirs(self.quality_metrics_vis_dir, exist_ok=True)
        if self.visualize_ycbcr: os.makedirs(self.ycbcr_vis_dir, exist_ok=True)
        if self.visualize_ranking: os.makedirs(self.ranking_vis_dir, exist_ok=True)
        if self.visualize_local_ccm_chromaticity: os.makedirs(self.local_ccm_chromaticity_vis_dir, exist_ok=True)
        if self.visualize_local_img_tv_loss: os.makedirs(self.local_img_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_linear_global_y_tv_loss: os.makedirs(self.linear_global_y_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_linear_global_cbcr_tv_loss: os.makedirs(self.linear_global_cbcr_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_global_ccm_chromaticity: os.makedirs(self.global_ccm_chromaticity_vis_dir, exist_ok=True)
        if self.visualize_nonlinear_chromaticity: os.makedirs(self.nonlinear_chromaticity_vis_dir, exist_ok=True)
        if self.visualize_glo_ccm_param_tv_loss: os.makedirs(self.glo_ccm_param_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_nonlinear_param_tv_loss: os.makedirs(self.nonlinear_param_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_glo_ccm_param_hessian_loss: os.makedirs(self.glo_ccm_param_hessian_loss_vis_dir, exist_ok=True)
        if self.visualize_linear_glo_ccm_img_tv_loss: os.makedirs(self.linear_glo_ccm_img_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_nonlinear_img_tv_loss: os.makedirs(self.nonlinear_img_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_linear_glo_ccm_img_magnitude: os.makedirs(self.linear_glo_ccm_img_magnitude_vis_dir, exist_ok=True)
        if self.visualize_nonlinear_img_magnitude: os.makedirs(self.nonlinear_img_magnitude_vis_dir, exist_ok=True)
        if self.visualize_linear_glo_ccm_chrom_tv_loss: os.makedirs(self.linear_glo_ccm_chrom_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_nonlinear_chrom_tv_loss: os.makedirs(self.nonlinear_chrom_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_nonlinear_y_tv_loss: os.makedirs(self.nonlinear_y_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_nonlinear_cbcr_tv_loss: os.makedirs(self.nonlinear_cbcr_tv_loss_vis_dir, exist_ok=True)
        if self.visualize_sat_preserve_loss: os.makedirs(self.sat_preserve_loss_vis_dir, exist_ok=True)
        
        # rank（）
        if dist.is_available() and dist.is_initialized():
            self._rank = dist.get_rank()
        else:
            self._rank = 0

    def make_stage_plugins(self, plugins, stage_idx):
        
        stage_plugins = []
        for plugin in plugins:
            plugin = plugin.copy()
            stages = plugin.pop('stages', None)
            assert stages is None or len(stages) == self.num_stages
            # whether to insert plugin into current stage
            if stages is None or stages[stage_idx]:
                stage_plugins.append(plugin)

        return stage_plugins

    def make_res_layer(self, **kwargs):
        """Pack all blocks in a stage into a ``ResLayer``."""
        return ResLayer(**kwargs)

    @property
    def norm1(self):
        """nn.Module: the normalization layer named "norm1" """
        return getattr(self, self.norm1_name)

    def _make_stem_layer(self, in_channels, stem_channels):
        if self.deep_stem:
            self.stem = nn.Sequential(
                build_conv_layer(
                    self.conv_cfg,
                    in_channels,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=2,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels // 2,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels // 2)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(
                    self.conv_cfg,
                    stem_channels // 2,
                    stem_channels,
                    kernel_size=3,
                    stride=1,
                    padding=1,
                    bias=False),
                build_norm_layer(self.norm_cfg, stem_channels)[1],
                nn.ReLU(inplace=True))
        else:
            self.conv1 = build_conv_layer(
                self.conv_cfg,
                in_channels,
                stem_channels,
                kernel_size=7,
                stride=2,
                padding=3,
                bias=False)
            self.norm1_name, norm1 = build_norm_layer(
                self.norm_cfg, stem_channels, postfix=1)
            self.add_module(self.norm1_name, norm1)
            self.relu = nn.ReLU(inplace=True)
            self.sigmoid = nn.Sigmoid()
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

    def _freeze_stages(self):
        if self.frozen_stages >= 0:
            if self.deep_stem:
                self.stem.eval()
                for param in self.stem.parameters():
                    param.requires_grad = False
            else:
                self.norm1.eval()
                for m in [self.conv1, self.norm1]:
                    for param in m.parameters():
                        param.requires_grad = False

        for i in range(1, self.frozen_stages + 1):
            m = getattr(self, f'layer{i}')
            m.eval()
            for param in m.parameters():
                param.requires_grad = False

    def init_weights(self):
        """ISP(backbone)，ResNetResNet"""
        if self.isp_pretrained is not None:
            from mmengine.logging import print_log
            import logging
            non_backbone_prefixes = ('neck.', 'bbox_head.', 'roi_head.', 'rpn_head.')
            resnet_prefixes = ('conv1', 'bn1', 'norm1', 'stem', 'maxpool',
                               'layer1', 'layer2', 'layer3', 'layer4')
            ckpt = torch.load(self.isp_pretrained, map_location='cpu')
            if 'state_dict' in ckpt:
                ckpt = ckpt['state_dict']
            isp_state = OrderedDict()
            for k, v in ckpt.items():
                key = k.replace('backbone.', '', 1) if k.startswith('backbone.') else k
                if key.startswith(non_backbone_prefixes) or key.startswith(resnet_prefixes):
                    continue
                isp_state[key] = v
            missing, unexpected = self.load_state_dict(isp_state, strict=False)
            loaded = len(isp_state) - len(unexpected)
            print_log(f'[ISP pretrained] loaded {loaded} keys from {self.isp_pretrained}',
                      logger='current', level=logging.INFO)
            if unexpected:
                print_log(f'[ISP pretrained] unexpected keys: {unexpected}',
                          logger='current', level=logging.WARNING)

        super().init_weights()

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        """Map legacy Dark_ResNet ISP checkpoint keys to LED_ResNet names."""
        own_state = self.state_dict()
        legacy_key_pairs = (
            (prefix + 'ISP.linear.', prefix + 'params_predictor.'),
            (prefix + 'ISP.nonlinear.', prefix + 'nonlinear.'),
        )
        for old_prefix, new_prefix in legacy_key_pairs:
            for old_key in list(state_dict.keys()):
                if not old_key.startswith(old_prefix):
                    continue
                new_key = new_prefix + old_key[len(old_prefix):]
                own_key = new_key[len(prefix):]
                if (new_key not in state_dict and own_key in own_state
                        and own_state[own_key].shape == state_dict[old_key].shape):
                    state_dict[new_key] = state_dict[old_key]
                    state_dict.pop(old_key)

        super()._load_from_state_dict(state_dict, prefix, local_metadata,
                                      strict, missing_keys, unexpected_keys,
                                      error_msgs)

    
    def calculate_psnr_ssim(self, enhanced_img, img_path,
                            ori_shape=None, img_shape=None,
                            normal_image_root=None, dark_image_root=None,
                            linear_enhanced_img=None,
                            linear_local_ccm_img=None):
        """
        GTPSNRSSIMLPIPSNIQEBRISQUE ()
        
        Args:
            enhanced_img: tensor [C, H, W]，padding
            img_path: ，GT
            ori_shape: (H, W)
            img_shape: Resize (H, W)，padding
            normal_image_root: GT
            linear_enhanced_img: tensor [C, H, W]
        
        Returns:
            dict: {'psnr': float, 'ssim': float, 'lpips': float, 'niqe': float, 'brisque': float, 'img_id': str}
        """
        return calculate_enhancement_quality_metrics(
            enhanced_img,
            img_path,
            ori_shape=ori_shape,
            img_shape=img_shape,
            normal_image_root=normal_image_root,
            dark_image_root=dark_image_root,
            linear_enhanced_img=linear_enhanced_img,
            linear_local_ccm_img=linear_local_ccm_img,
            lpips_net=self.lpips_net,
            niqe_metric=self.niqe_metric,
            metrics_accumulator=self.metrics_accumulator,
            visualize_quality_metrics=getattr(
                self, 'visualize_quality_metrics', False),
            quality_metrics_vis_dir=getattr(
                self, 'quality_metrics_vis_dir', None),
            visualize_quality_metrics_fn=visualize_quality_metrics_intermediate)
    
    def _add_loss(self, loss_dict, key, loss_value, preset_weight):
        loss_dict[key] = loss_value * preset_weight
        self._current_preset_weights[key] = preset_weight

    def _should_skip_isp_loss(self) -> bool:
        """Skip ISP enhancement losses when frozen or externally weighted to zero."""
        if (getattr(self, 'skip_isp_loss', False) or
                getattr(self, 'force_skip_isp_loss', False)) and self.training:
            return True

        enh_loss_weight = getattr(self, 'current_enh_loss_weight', None)
        if enh_loss_weight is not None and enh_loss_weight <= 0 and self.training:
            return True

        return False

    def _compute_image_quality_metrics(self, enhanced_images, batch_data_samples, gt_images=None):
        """（ metrics_print_interval ）"""
        num_images = 0
        for values in self.metrics_accumulator.values():
            if len(values) > 0:
                num_images = len(values)
                break
        if num_images == 0:
            return
        
        interval = self.metrics_print_interval
        # 1(idx=0)，interval，
        if interval > 0 and (num_images == 1 or num_images % interval == 0):
            self._print_metrics_stats()
    
    def _print_metrics_stats(self, image_types=None, metric_types=None, stats=('mean', 'std')):
        """
         + 
        
        Args:
            image_types: list of (display_name, accumulator_prefix)， DEFAULT_IMAGE_TYPES
            metric_types: list of metric_name ( 'psnr', 'ssim')， DEFAULT_METRIC_TYPES
            stats: tuple，， 'mean', 'std', 'min', 'max'
        """
        print_quality_metrics_stats(
            self.metrics_accumulator,
            image_types=image_types,
            metric_types=metric_types,
            stats=stats)
    
    def reset_metrics_accumulator(self):
        """（epoch）"""
        # ： + TensorBoard
        num_images = max((len(v) for v in self.metrics_accumulator.values()), default=0)
        if num_images > 0:
            self._print_metrics_stats()
        self._log_metrics_to_tensorboard()
        for key in self.metrics_accumulator.keys():
            self.metrics_accumulator[key] = []
        # print("[Metrics] Accumulator reset")
    
    def _log_metrics_to_tensorboard(self):
        """ TensorBoard"""
        has_data = any(len(v) > 0 for v in self.metrics_accumulator.values())
        if not has_data:
            # print("No data to log to TensorBoard")
            return
        
        try:
            from mmengine.visualization import Visualizer
            visualizer = Visualizer.get_current_instance()
            
            # forward cur_epoch，
            step = getattr(self, '_cur_epoch', None)
            if step is None:
                step = getattr(self, '_tb_val_step', 0)
            
            scalar_dict = {}
            for metric_name, values in self.metrics_accumulator.items():
                if len(values) > 0:
                    scalar_dict[f'val_metrics/{metric_name}'] = float(np.mean(values))
            
            for tag, value in scalar_dict.items():
                visualizer.add_scalar(tag, value, step=step)
            
            self._tb_val_step = getattr(self, '_tb_val_step', 0) + 1
            print(f"[Metrics] Logged {len(scalar_dict)} metrics to TensorBoard (step={step})")
        except Exception as e:
            print(f"[Metrics] Warning: Failed to log to TensorBoard: {e}")
            
    
    def resize_image(self, img, target_size):
        """
        PSNR/SSIM
        padding
        
        Args:
            img: numpy array [H, W, C]
            ori_shape: 
        
        Returns:
            tuple: resized_img 
        """
        h_orig, w_orig = target_size
        resized_img = F.interpolate(
            img.unsqueeze(0), 
            size=(h_orig, w_orig), 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)
        
        return resized_img

    def _store_enhanced_images(self, batch_data_samples, info_dict,
                               linear_enhanced_image=None,
                               nonlinear_enhanced_image=None,
                               linear_local_ccm_image=None,
                               ):
        """batch_data_samples，，PSNR/SSIM"""
        for i, data_sample in enumerate(batch_data_samples):
            # 
            enhanced_img = nonlinear_enhanced_image[i] # [C, H, W]
            linear_img = linear_enhanced_image[i] if linear_enhanced_image is not None else None
            linear_local_ccm_img = linear_local_ccm_image[i] if linear_local_ccm_image is not None else None
            
            # 
            img_path = data_sample.metainfo.get('img_path', '')
            
            # PSNRSSIM ()
            metrics = self.calculate_psnr_ssim(enhanced_img, img_path,
                                                ori_shape=data_sample.metainfo.get('ori_shape'),
                                                img_shape=data_sample.metainfo.get('img_shape'),
                                                normal_image_root=self.normal_image_root,
                                                dark_image_root=self.dark_image_root,
                                                linear_enhanced_img=linear_img,
                                                linear_local_ccm_img=linear_local_ccm_img)
            # data_sample，
            data_sample.set_metainfo(metrics)
            data_sample.set_metainfo({"info_dict": info_dict})
            if 'error' in metrics:
                print(f"Warning: {metrics['error']} for image {img_path}")
    
    def _store_comprehensive_analysis_data(self, local_tensor, glo_tensor, r_list, nonlinear_residual, linear_enhanced_ccm,
                                           default_enhanced_image,
                                           linear_enhanced_image, linear_residual, gray_img,
                                           nonlinear_enhanced_image, input_image,
                                           batch_data_samples,
                                           patch_exposure_map=None, # loss，patch_exposure_map（）
                                           default_patch_exposure_map=None, # (defaultISP)map，
                                           chrom_linear_map=None,
                                           chrom_nonlinear_map=None,
                                           img_type_for_loss=None,
                                           default_linear_enhanced_image=None,
                                           chromaticity_default_linear_enhanced_dark_mask=None,
                                           exposure_default_linear_enhanced_dark_mask=None,
                                           default_enhanced_dark_mask=None,
                                           default_linear_enhanced_ycbcr=None,
                                           default_enhanced_ycbcr=None,
                                           pred_linear_enhanced_ycbcr=None,
                                           pred_nonlinear_enhanced_ycbcr=None,
                                           pred_nonlinear_residual_ycbcr=None,
                                           loss_tv_nonlinear_y_xdim=None,
                                           loss_tv_nonlinear_y_ydim=None,
                                           loss_tv_nonlinear_enh_xdim=None,
                                           loss_tv_nonlinear_enh_ydim=None,
                                           loss_tv_default_enh_xdim=None,
                                           loss_tv_default_enh_ydim=None,
                                           loss_L_spa_map=None,
                                           loss_contrast_preserve_nonlinear_map=None,
                                           loss_tv_linear_enh_xdim=None,
                                           loss_tv_linear_enh_ydim=None,
                                           loss_tv_default_linear_enh_xdim=None,
                                           loss_tv_default_linear_enh_ydim=None,
                                           linear_local_ccm_image=None,
                                           loss_L_spa_4D_cosine_linear_local_ccm_map=None,
                                           loss_L_spa_4D_cosine_linear_global_ccm_map=None,
                                           loss_L_spa_4D_cosine_nonlinear_map=None,
                                           hessian_glo_ccm_loss_map=None, # predccmhessianloss map
                                           hessian_nonlinear_loss_map=None, # predhessianloss map
                                           patch_loss_map=None, # losspatch_loss_map
                                           ):
        """
        batch_data_samples，hook
        （bbox）
        """
        for i, data_sample in enumerate(batch_data_samples):
            tmp_h, tmp_w = data_sample.metainfo.get('img_shape')
            # （batch_size=1）
            if i > 0:
                continue
            
            # numpy
            analysis_data = {
                'has_comprehensive_analysis': True,
            }
            
            # local_tensor: [bs, 12, H, W]
            if local_tensor is not None:
                analysis_data['local_tensor'] = local_tensor[i, :, :tmp_h, :tmp_w].detach().cpu().numpy()
            else:
                analysis_data['local_tensor'] = None
            
            if glo_tensor is not None:
                analysis_data['glo_tensor'] = glo_tensor[i, :, :tmp_h, :tmp_w].detach().cpu().numpy()
            else:
                analysis_data['glo_tensor'] = None
            
            if linear_enhanced_ccm is not None:
                analysis_data['linear_enhanced_ccm'] = linear_enhanced_ccm[i, :, :tmp_h, :tmp_w].detach().cpu().numpy()
            else:
                analysis_data['linear_enhanced_ccm'] = None
                
            # r_list: list of [bs, C, H, W]
            if r_list is not None:
                analysis_data['r_list'] = [r[i, :, :tmp_h, :tmp_w].detach().cpu().numpy() for r in r_list]
            else:
                analysis_data['r_list'] = None
            
            # nonlinear_residual: [bs, 3, H, W]
            if nonlinear_residual is not None:
                analysis_data['nonlinear_residual'] = nonlinear_residual[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['nonlinear_residual'] = None
            
            # enhanced images: [H, W, C] numpy
            if default_enhanced_image is not None:
                analysis_data['default_enhanced_image'] = default_enhanced_image[i, :, :tmp_h, :tmp_w].permute(1,2,0).cpu().numpy()
            else:
                analysis_data['default_enhanced_image'] = None
            
            if gray_img is not None:
                analysis_data['gray_img'] = gray_img[i, :tmp_h, :tmp_w].detach().cpu().numpy()
            else:
                analysis_data['gray_img'] = None
            
            if default_linear_enhanced_image is not None:
                analysis_data['default_linear_enhanced_image'] = default_linear_enhanced_image[i, :, :tmp_h, :tmp_w].permute(1,2,0).cpu().numpy()
            else:
                analysis_data['default_linear_enhanced_image'] = None
            
            if pred_nonlinear_residual_ycbcr is not None:
                analysis_data['pred_nonlinear_residual_ycbcr'] = pred_nonlinear_residual_ycbcr[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['pred_nonlinear_residual_ycbcr'] = None
            
            if loss_tv_linear_enh_xdim is not None:
                analysis_data['loss_tv_linear_enh_xdim'] = loss_tv_linear_enh_xdim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
                analysis_data['loss_tv_linear_enh_ydim'] = loss_tv_linear_enh_ydim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['loss_tv_linear_enh_xdim'] = None
                analysis_data['loss_tv_linear_enh_ydim'] = None
            
            if loss_tv_default_linear_enh_xdim is not None:
                analysis_data['loss_tv_default_linear_enh_xdim'] = loss_tv_default_linear_enh_xdim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
                analysis_data['loss_tv_default_linear_enh_ydim'] = loss_tv_default_linear_enh_ydim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['loss_tv_default_linear_enh_xdim'] = None
                analysis_data['loss_tv_default_linear_enh_ydim'] = None
            
            if loss_tv_nonlinear_y_xdim is not None:
                analysis_data['loss_tv_nonlinear_y_xdim'] = loss_tv_nonlinear_y_xdim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
                analysis_data['loss_tv_nonlinear_y_ydim'] = loss_tv_nonlinear_y_ydim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['loss_tv_nonlinear_y_xdim'] = None
                analysis_data['loss_tv_nonlinear_y_ydim'] = None
            
            if loss_tv_nonlinear_enh_xdim is not None:
                analysis_data['loss_tv_nonlinear_enh_xdim'] = loss_tv_nonlinear_enh_xdim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
                analysis_data['loss_tv_nonlinear_enh_ydim'] = loss_tv_nonlinear_enh_ydim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['loss_tv_nonlinear_enh_xdim'] = None
                analysis_data['loss_tv_nonlinear_enh_ydim'] = None
            
            if loss_tv_default_enh_xdim is not None:
                analysis_data['loss_tv_default_enh_xdim'] = loss_tv_default_enh_xdim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
                analysis_data['loss_tv_default_enh_ydim'] = loss_tv_default_enh_ydim[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['loss_tv_default_enh_xdim'] = None
                analysis_data['loss_tv_default_enh_ydim'] = None
            
            if chrom_linear_map is not None:
                analysis_data['chrom_linear_map'] = chrom_linear_map[..., :tmp_h, :tmp_w]
            else:
                analysis_data['chrom_linear_map'] = None

            if chrom_nonlinear_map is not None:
                analysis_data['chrom_nonlinear_map'] = chrom_nonlinear_map[..., :tmp_h, :tmp_w]
            else:
                analysis_data['chrom_nonlinear_map'] = None

            if loss_L_spa_map is not None:
                analysis_data['loss_L_spa_map'] = loss_L_spa_map[i].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['loss_L_spa_map'] = None
                
            if loss_contrast_preserve_nonlinear_map is not None:
                analysis_data['loss_contrast_preserve_nonlinear_map'] = loss_contrast_preserve_nonlinear_map[i].detach().cpu().numpy()
            else:
                analysis_data['loss_contrast_preserve_nonlinear_map'] = None

            if linear_local_ccm_image is not None:
                analysis_data['linear_local_ccm_image'] = linear_local_ccm_image[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['linear_local_ccm_image'] = None

            if loss_L_spa_4D_cosine_linear_local_ccm_map is not None:
                analysis_data['loss_L_spa_4D_cosine_linear_local_ccm_map'] = loss_L_spa_4D_cosine_linear_local_ccm_map[i].detach().cpu().numpy()
            else:
                analysis_data['loss_L_spa_4D_cosine_linear_local_ccm_map'] = None

            if loss_L_spa_4D_cosine_linear_global_ccm_map is not None:
                analysis_data['loss_L_spa_4D_cosine_linear_global_ccm_map'] = loss_L_spa_4D_cosine_linear_global_ccm_map[i].detach().cpu().numpy()
            else:
                analysis_data['loss_L_spa_4D_cosine_linear_global_ccm_map'] = None

            if loss_L_spa_4D_cosine_nonlinear_map is not None:
                analysis_data['loss_L_spa_4D_cosine_nonlinear_map'] = loss_L_spa_4D_cosine_nonlinear_map[i].detach().cpu().numpy()
            else:
                analysis_data['loss_L_spa_4D_cosine_nonlinear_map'] = None

            if hessian_glo_ccm_loss_map is not None:
                analysis_data['hessian_glo_ccm_loss_map'] = hessian_glo_ccm_loss_map[i].detach().cpu().numpy()
            else:
                analysis_data['hessian_glo_ccm_loss_map'] = None

            if hessian_nonlinear_loss_map is not None:
                analysis_data['hessian_nonlinear_loss_map'] = hessian_nonlinear_loss_map[i].detach().cpu().numpy()
            else:
                analysis_data['hessian_nonlinear_loss_map'] = None

            if patch_loss_map is not None:
                analysis_data['patch_loss_map'] = patch_loss_map[i].detach().cpu().numpy()
            else:
                analysis_data['patch_loss_map'] = None

            if chromaticity_default_linear_enhanced_dark_mask is not None:
                analysis_data['chromaticity_default_linear_enhanced_dark_mask'] = chromaticity_default_linear_enhanced_dark_mask[:, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['chromaticity_default_linear_enhanced_dark_mask'] = None
            if exposure_default_linear_enhanced_dark_mask is not None:
                analysis_data['exposure_default_linear_enhanced_dark_mask'] = exposure_default_linear_enhanced_dark_mask[:, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['exposure_default_linear_enhanced_dark_mask'] = None
            if default_enhanced_dark_mask is not None:
                analysis_data['default_enhanced_dark_mask'] = default_enhanced_dark_mask[:, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['default_enhanced_dark_mask'] = None
            if default_linear_enhanced_ycbcr is not None:
                analysis_data['default_linear_enhanced_ycbcr'] = default_linear_enhanced_ycbcr[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['default_linear_enhanced_ycbcr'] = None
            if default_enhanced_ycbcr is not None:
                analysis_data['default_enhanced_ycbcr'] = default_enhanced_ycbcr[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['default_enhanced_ycbcr'] = None
            if pred_linear_enhanced_ycbcr is not None:
                analysis_data['pred_linear_enhanced_ycbcr'] = pred_linear_enhanced_ycbcr[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['pred_linear_enhanced_ycbcr'] = None
            if pred_nonlinear_enhanced_ycbcr is not None:
                analysis_data['pred_nonlinear_enhanced_ycbcr'] = pred_nonlinear_enhanced_ycbcr[i, :, :tmp_h, :tmp_w].permute(1,2,0).detach().cpu().numpy()
            else:
                analysis_data['pred_nonlinear_enhanced_ycbcr'] = None
            if linear_residual is not None:
                analysis_data['linear_residual'] = linear_residual[i, :, :tmp_h, :tmp_w].permute(1,2,0).cpu().numpy()
            else:
                analysis_data['linear_residual'] = None

            analysis_data['linear_enhanced_image'] = linear_enhanced_image[i, :, :tmp_h, :tmp_w].permute(1,2,0).cpu().numpy()
            analysis_data['nonlinear_enhanced_image'] = nonlinear_enhanced_image[i, :, :tmp_h, :tmp_w].permute(1,2,0).cpu().numpy()
            analysis_data['patch_exposure_map'] = patch_exposure_map
            analysis_data['default_patch_exposure_map'] = default_patch_exposure_map # map
            analysis_data['img_type_for_loss'] = img_type_for_loss
            
            # input_image: [bs, 4, H, W] RGGB
            if input_image.shape[1] == 4: # RGGB
                dark_rgb = torch.stack([
                    input_image[i, 0], # R
                    (input_image[i, 1] + input_image[i, 3]) / 2, # G
                    input_image[i, 2] # B
                ], dim=0).permute(1, 2, 0)[:tmp_h, :tmp_w].detach().cpu().numpy()
            else:
                dark_rgb = input_image[i, :, :tmp_h, :tmp_w].permute(1, 2, 0).detach().cpu().numpy()
            analysis_data['dark_rgb_model_size'] = np.clip(dark_rgb, 0, 1)
            
            # metainfo
            data_sample.set_metainfo(analysis_data)

    def forward(self, x_i, metainfo, cur_epoch=None, cur_iter=None, batch_data_samples=None):
        # cur_epoch，TensorBoard
        if cur_epoch is not None:
            self._cur_epoch = cur_epoch
        B, C, H, W = x_i.shape
        # x_i = x.clip(0, 1)
        x_l = None
        x_g = None
        x_nl = None
        r_list, nonlinear_residual, local, linear_enhanced_ccm, glo = None, None, None, None, None
        linear_enhanced_image, nonlinear_enhanced_image, default_enhanced_image = None, None, None
        default_linear_enhanced_image = None
        gray_img, linear_residual, valid_mask = None, None, None
        patch_exposure_map = chrom_linear_map = chrom_nonlinear_map = None
        default_patch_exposure_map = None # (defaultISP)map，
        default_linear_enhanced_intensity, default_enhanced_intensity = None, None
        chromaticity_default_linear_enhanced_dark_mask, exposure_default_linear_enhanced_dark_mask, default_enhanced_dark_mask = None, None, None
        nonlinear_residual_ycbcr = loss_L_spa_map = loss_contrast_preserve_nonlinear_map = None
        loss_tv_nonlinear_y_xdim = loss_tv_nonlinear_y_ydim = loss_tv_default_enh_xdim = loss_tv_default_enh_ydim =None
        loss_tv_nonlinear_enh_xdim = loss_tv_nonlinear_enh_ydim = loss_tv_linear_enh_xdim = loss_tv_linear_enh_ydim = None
        pred_linear_enhanced_ycbcr = pred_nonlinear_enhanced_ycbcr = loss_tv_default_linear_enh_xdim = loss_tv_default_linear_enh_ydim = None
        default_linear_enhanced_ycbcr = default_enhanced_ycbcr = None
        ycbcr_linear_org = ycbcr_nonlinear_org = ycbcr_linear_enh = ycbcr_nonlinear_enh = None
        n2s_mask = linear_local_residual = linear_global_residual = linear_local_ccm_image = None
        loss_L_spa_4D_cosine_linear_local_ccm_map = loss_L_spa_4D_cosine_linear_global_ccm_map = loss_L_spa_4D_cosine_nonlinear_map = None
        hessian_glo_ccm_loss_map = hessian_nonlinear_loss_map = patch_loss_map = None
        loss_dict = {}
        self._current_preset_weights = {}
        
        # MessageHub val test： test 
        try:
            _stage = MessageHub.get_current_instance().get_info('loop_stage', default=None)
        except Exception:
            _stage = None
        self._is_testing = (_stage == 'test')
        
        # img_id
        if self._is_testing and batch_data_samples is not None:
            img_id = batch_data_samples[0].metainfo.get('img_id', 'unknown')
        else:
            img_id = None

        sample_img_path = ''
        if batch_data_samples is not None:
            sample_img_path = batch_data_samples[0].metainfo.get(
                'img_path', '').lower().replace('\\', '/')
        is_coco_or_rod_dataset = (
            'coco' in sample_img_path
        )

        x_i_filtered = self.raw_filter(x_i) if self.raw_filter_type != 'none' else x_i
        # Negative n2s_loss_* weights enable spatial input masking and masked chromatic supervision.
        if self.training and (self.n2s_loss_linear_weight < 0 or
                              self.n2s_loss_linear_glo_ccm_weight < 0 or
                              self.n2s_loss_nonlinear_weight < 0):
            x_i_filtered, n2s_mask = self.masker.mask(x_i_filtered, iteration=(cur_iter or 0))
        use_masked_input = self.training and n2s_mask is not None
        if use_masked_input:
            input_raw = x_i_filtered
        else:
            input_raw = x_i

        reference_rgb, reference_linear = default_ISP(x_i, metainfo)
        default_enhanced_image = reference_rgb.detach()
        default_linear_enhanced_image = reference_linear.detach()
        if use_masked_input:
            _, input_linear_isp_image = default_ISP(input_raw, metainfo)
        else:
            input_linear_isp_image = reference_linear

        wb_ccm_mat = self.whittened_mat(metainfo)
        linear_enhanced_ccm, glo, local = None, None, None
        if self.params_predictor is not None:
            linear_enhanced_ccm, glo, local = self.params_predictor(input_raw, wb_ccm_mat)
        if self.normalized_linear_camera_params and local is not None and glo is not None:
            vmin, vmax = local.min(2, keepdim=True)[0].min(3, keepdim=True)[0], local.max(2, keepdim=True)[0].max(3, keepdim=True)[0]
            local = (local - vmin) / (vmax - vmin)
            linear_enhanced_ccm = glo + local

        zero = torch.zeros_like(wb_ccm_mat)
        linear_local_ccm_image = None
        linear_residual = torch.zeros_like(input_linear_isp_image)
        linear_enhanced_image = input_linear_isp_image

        if self.params_predictor is not None:
            linear_local_residual = None
            local_for_global = input_linear_isp_image

            if self.enable_local_linear:
                linear_local_residual, _ = color_transform(input_raw, zero, dmat=local)
                linear_local_ccm_image = linear_local_residual + input_linear_isp_image
                if is_coco_or_rod_dataset:
                    linear_local_ccm_image = soft_clamp_min0(linear_local_ccm_image)
                linear_local_ccm_image = F.relu(linear_local_ccm_image)
                local_for_global = linear_local_ccm_image
            else:
                linear_local_ccm_image = None
                local = None

            if self.enable_global_linear:
                if self.detach_local_for_global:
                    local_for_global = local_for_global.detach()
                glo_3x3 = glo.permute(0, 2, 3, 1).reshape(B, H, W, 3, 3)
                linear_enhanced_image = glo_3x3 @ local_for_global.permute(0, 2, 3, 1).unsqueeze(-1)
                linear_enhanced_image = linear_enhanced_image.squeeze(-1).permute(0, 3, 1, 2)
                linear_enhanced_image = soft_clamp_min0(linear_enhanced_image, beta=self.linear_floor_beta)
            else:
                glo = None
                if self.enable_local_linear:
                    linear_enhanced_image = linear_local_ccm_image
                else:
                    linear_enhanced_image = input_linear_isp_image

            if self.enable_local_linear:
                linear_residual = linear_local_residual
            elif self.enable_global_linear:
                linear_residual = linear_enhanced_image - input_linear_isp_image
            else:
                linear_residual = torch.zeros_like(input_linear_isp_image)

        linear_enhanced_image = torch.clamp(linear_enhanced_image, max=1.0)

        # ========== Nonlinear Enhancement (RGB) ==========
        if self.nonlinear is not None:
            nonlinear_enhanced_image, r_list, nonlinear_residual = self.nonlinear(
                linear_enhanced_image, use_res_flag=self.nonlinear_use_res_flag
            )
            nonlinear_enhanced_image = soft_clamp_min0(nonlinear_enhanced_image)
        else:
            nonlinear_residual = None
            nonlinear_enhanced_image = linear_enhanced_image
        
        x_l = nonlinear_enhanced_image
        if self.resnet_input is not None:
            if "linear_camera_params" in self.resnet_input:
                x_l = torch.cat([x_l, local], dim=1)

        if self.img_postprocess == "sigmoid_linear_camera_params_multi":
            attention = local.mean(dim=1, keepdim=True)
            attention = torch.sigmoid(attention)
            x_l = x_l * (1.0 + 0.5 * attention)
            x_l = x_l.clip(0, 1)

        x_nl = nonlinear_enhanced_image


        # ，clip0～1
        if nonlinear_enhanced_image is not None:
            nonlinear_enhanced_image = nonlinear_enhanced_image.clip(0, 1)

        # Baseline/default ISP branches do not run the learnable enhancement
        # path, but the legacy loss and visualization code below still expects
        # the same image references as enhancement branches.
        if (default_linear_enhanced_image is None and x_g is not None and
                x_g.dim() == 4 and x_g.shape[1] == 3):
            default_linear_enhanced_image = x_g.detach()
        if (default_enhanced_image is None and x_l is not None and
                x_l.dim() == 4 and x_l.shape[1] == 3):
            default_enhanced_image = x_l.detach()
        if (default_linear_enhanced_image is None and
                default_enhanced_image is not None):
            default_linear_enhanced_image = default_enhanced_image
        if linear_enhanced_image is None and default_linear_enhanced_image is not None:
            linear_enhanced_image = default_linear_enhanced_image
        if nonlinear_enhanced_image is None and default_enhanced_image is not None:
            nonlinear_enhanced_image = default_enhanced_image
        if (linear_residual is None and linear_enhanced_image is not None and
                default_linear_enhanced_image is not None):
            linear_residual = linear_enhanced_image - default_linear_enhanced_image
        if x_nl is None:
            x_nl = nonlinear_enhanced_image if nonlinear_enhanced_image is not None else x_l


        if cur_epoch is None or cur_epoch < self.loss_mat_start_epoch:
            loss_mat = torch.zeros_like(x_l)

        # skip_isp_loss: ISPloss
        # current_enh_loss_weight: 0loss
        _skip = self._should_skip_isp_loss()
        if _skip:
            loss_dict = {}
        else:
            self._add_loss(loss_dict, 'loss_mat', loss_mat, 1.0)

        if not _skip and self.use_shared_loss_calculator:
            isp_losses = self.isp_loss_calc(
                nonlinear_enhanced_image=nonlinear_enhanced_image,
                default_enhanced_image=default_enhanced_image,
                linear_enhanced_image=linear_enhanced_image,
                default_linear_enhanced_image=default_linear_enhanced_image,
                linear_local_ccm_image=linear_local_ccm_image,
                glo=glo,
                local=local,
                r_list=r_list,
                linear_enhanced_ccm=linear_enhanced_ccm,
                valid_mask=valid_mask,
                n2s_mask=n2s_mask,
                batch_data_samples=batch_data_samples,
            )
            loss_dict.update(isp_losses)

        info_dict = {}

        # RGBYCbCr，loss
        if not _skip and not self.use_shared_loss_calculator:
            # Convert RGB to YCbCr for loss computation
            ycbcr_linear_org = rgb_to_ycbcr(default_linear_enhanced_image)
            ycbcr_nonlinear_org = rgb_to_ycbcr(default_enhanced_image)
            ycbcr_linear_enh = rgb_to_ycbcr(linear_enhanced_image)
            ycbcr_nonlinear_enh = rgb_to_ycbcr(nonlinear_enhanced_image)
            if linear_local_ccm_image is not None:
                ycbcr_linear_local_ccm = rgb_to_ycbcr(linear_local_ccm_image)

            default_enhanced_edge_weight = self.edge_weight_extractor(default_enhanced_image)
            # mask, hard weight
            # linear chrom loss weight
            thres = self.chromaticity_dark_pixels_threshold
            chromaticity_default_linear_enhanced_dark_mask = (ycbcr_linear_org[:, 0, ...] > thres).to(ycbcr_linear_org.dtype)
            # linear exposure loss weight
            thres = self.exposure_ignore_dark_pixels_threshold
            exposure_default_linear_enhanced_dark_mask = (ycbcr_linear_org[:, 0, ...] > thres).to(ycbcr_linear_org.dtype)
            # nonlinear loss weight
            default_enhanced_dark_mask = (ycbcr_nonlinear_org[:, 0, ...] > thres).to(ycbcr_nonlinear_org.dtype)

            # weightweight
            default_enhanced_dark_weight = ycbcr_nonlinear_org[:, 0, ...] / (ycbcr_nonlinear_org[:, 0, ...] + 0.04) # [B,H,W]
            # weightweight
            if self.linear_global_ccm_param_tv_loss_reverse_dark_weight > 0:
                reverse_default_enhanced_dark_weight = (1 - default_enhanced_dark_weight).unsqueeze(1)
            else:
                reverse_default_enhanced_dark_weight = torch.ones_like(default_enhanced_dark_weight).unsqueeze(1)

            if self.chromaticity_loss_nonlinear_light_weight_enhance > 0:
                default_light_weight_enhance = ycbcr_linear_org[:, 0, ...].detach() > self.chromaticity_dark_pixels_threshold
                default_light_weight_enhance = default_light_weight_enhance * self.chromaticity_loss_nonlinear_light_weight_enhance
                default_light_weight_enhance = default_light_weight_enhance.clamp_min(1.0)

            # nonlinear_residual_ycbcr（tv_loss）
            # v3_n2s（RGB），nonlinear_residual
            if nonlinear_residual_ycbcr is None and nonlinear_residual is not None:
                nonlinear_residual_ycbcr = rgb_to_ycbcr(nonlinear_residual)


        if not _skip: # loss
            # valid mask，padding（test-time vis）
            valid_mask = torch.zeros((B, H, W), device=x_i.device, dtype=x_i.dtype)
            for i, data_sample in enumerate(batch_data_samples):
                img_shape = data_sample.metainfo.get('img_shape', (H, W))
                H_img, W_img = img_shape[:2]
                valid_mask[i, :H_img, :W_img] = 1.0

            if self.img_type_for_loss == 'linear':
                vis_image = linear_enhanced_image
            elif self.img_type_for_loss == 'nonlinear':
                vis_image = nonlinear_enhanced_image
            else:
                assert False, f"Invalid img_type_for_loss: {self.img_type_for_loss}"

        if not _skip and not self.use_shared_loss_calculator:
            # Loss（ local ）
            if (self.local_contrast_loss_weight > 0 and 
                local is not None and 
                batch_data_samples is not None):

                if self.local_contrast_loss_row:
                    loss_local_contrast_row = self.compute_local_contrast_loss_row(local,
                                                                                   batch_data_samples,
                                                                                   vis_image,
                                                                                   valid_mask)
                    self._add_loss(loss_dict, 'loss_local_contrast_row', loss_local_contrast_row, self.local_contrast_loss_weight)
                    if self._is_testing:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss'] = loss_dict['loss_local_contrast_row'].item()
                        tmp_info_dict['original_loss'] = loss_local_contrast_row.item()
                        info_dict['loss_local_contrast_row'] = tmp_info_dict
                else:
                    loss_local_contrast = self.compute_local_contrast_loss(local,
                                                                           batch_data_samples,
                                                                           vis_image,
                                                                           valid_mask)
                    self._add_loss(loss_dict, 'loss_local_contrast', loss_local_contrast, self.local_contrast_loss_weight)
                    if self._is_testing:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss'] = loss_dict['loss_local_contrast'].item()
                        tmp_info_dict['original_loss'] = loss_local_contrast.item()
                        info_dict['loss_local_contrast'] = tmp_info_dict

            if self.local_lightness_contrast_loss_weight > 0:
                loss_local_lightness_contrast, obj_response, \
                    bg_response, linear_enhanced_gray = self.compute_local_lightness_contrast_loss(vis_image,
                                                                                                   batch_data_samples,
                                                                                                   valid_mask=valid_mask)
                self._add_loss(loss_dict, 'loss_local_lightness_contrast', loss_local_lightness_contrast, self.local_lightness_contrast_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss'] = loss_dict['loss_local_lightness_contrast'].item()
                    tmp_info_dict['original_loss'] = loss_local_lightness_contrast.item()
                    tmp_info_dict['obj_response'] = obj_response.item()
                    tmp_info_dict['bg_response'] = bg_response.item()
                    info_dict['loss_local_lightness_contrast'] = tmp_info_dict

            if self.local_lightness_contrast_loss_v2_weight > 0:
                loss_local_lightness_contrast, obj_response, \
                    bg_response, linear_enhanced_gray = self.compute_local_lightness_contrast_loss_v2(vis_image,
                                                                                              default_enhanced_image,
                                                                                              batch_data_samples,
                                                                                              valid_mask=valid_mask)
                self._add_loss(loss_dict, 'loss_local_lightness_contrast_v2', loss_local_lightness_contrast, self.local_lightness_contrast_loss_v2_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss'] = loss_dict['loss_local_lightness_contrast_v2'].item()
                    tmp_info_dict['original_loss'] = loss_local_lightness_contrast.item()
                    tmp_info_dict['obj_response'] = obj_response.item()
                    tmp_info_dict['bg_response'] = bg_response.item()
                    info_dict['loss_local_lightness_contrast_v2'] = tmp_info_dict

            if self.exposure_loss_weight.sum() > 0 or self.patch_exposure_tv_loss_weight > 0:
                if self.img_type_for_loss == 'linear':
                    gray_img = ycbcr_linear_enh[:, 0, ...]
                elif self.img_type_for_loss == 'nonlinear':
                    gray_img = ycbcr_nonlinear_enh[:, 0, ...]
            
                adaptive_lift_ratio = self.adaptive_lift_ratio
                ranking_org_gray = ycbcr_nonlinear_org[:, 0:1, ...]
                if self.tone_anchor is not None:
                    tone_anchor_img = compute_tone_anchor(default_linear_enhanced_image, self.exposure_loss_target,
                                                          valid_mask=valid_mask, mode=self.tone_anchor)
                    reference_gray = rgb_to_ycbcr(tone_anchor_img)[:, 0, ...]
                    ranking_org_gray = reference_gray.unsqueeze(1)
                    adaptive_lift_ratio = 0.0
                elif self.exposure_loss_no_suppress_light_pixels:
                    reference_gray = ycbcr_nonlinear_org[:, 0, ...]
                else:
                    reference_gray = None
                loss_global_exposure, loss_patch_exposure, mean_global_exposure, \
                    mean_patch_exposure, patch_exposure_map, \
                    patch_mean_tensor, valid_patches_tensor, patch_loss_map = exposure_loss(gray_img,
                                                                            target_exposure=self.exposure_loss_target,
                                                                            patch_size=self.exposure_loss_patch_size,
                                                                            valid_mask=valid_mask,
                                                                            training=not self._is_testing,
                                                                            exposure_loss_weight=self.exposure_loss_weight,
                                                                            exposure_loss_type=self.expousre_loss_type,
                                                                            adaptive_lift_ratio=adaptive_lift_ratio,
                                                                            ignore_dark_pixels=self.exposure_ignore_dark_pixels,
                                                                            dark_mask=exposure_default_linear_enhanced_dark_mask,
                                                                            reference_gray_image=reference_gray,
                                                                            )
                self._add_loss(loss_dict, 'loss_global_exposure', loss_global_exposure, self.exposure_loss_weight[0])
                self._add_loss(loss_dict, 'loss_patch_exposure', loss_patch_exposure, self.exposure_loss_weight[1])
            
                if self.patch_exposure_tv_loss_weight > 0:
                    loss_patch_exposure_tv, _, _ = tv_loss_weighted_channelwise(
                        patch_mean_tensor, 
                        valid_mask=valid_patches_tensor.squeeze(1), # [B, H', W']
                        training=not self._is_testing,
                    )
                    self._add_loss(loss_dict, 'loss_patch_exposure_tv', loss_patch_exposure_tv, self.patch_exposure_tv_loss_weight)
            
                if sum(self.exposure_patch_ranking_loss_nonlinear_weight) > 0:
                    loss_lower_bound_ranking, loss_upper_bound_ranking = self.fidelity_ranking_loss(org=ranking_org_gray,
                                                                             enhance=ycbcr_nonlinear_enh[:, 0:1, ...],
                                                                             valid_mask=valid_mask,
                                                                             save_dir=self.ranking_vis_dir if self.visualize_ranking else None,
                                                                             img_id=img_id,
                                                                             max_pairs=self.ranking_max_patchs
                                                                             )
                    self._add_loss(loss_dict, 'loss_patch_exposure_lower_bound_ranking', loss_lower_bound_ranking, self.exposure_patch_ranking_loss_nonlinear_weight[0])
                    self._add_loss(loss_dict, 'loss_patch_exposure_upper_bound_ranking', loss_upper_bound_ranking, self.exposure_patch_ranking_loss_nonlinear_weight[1])
            
                if self.L_spa_loss_weight > 0:
                    loss_L_spa, loss_L_spa_map = self.L_spa(ycbcr_linear_org[:, 0:1, ...], ycbcr_linear_enh[:, 0:1, ...],
                                            valid_mask=valid_mask,
                                            training=not self._is_testing)
                    self._add_loss(loss_dict, 'loss_L_spa', loss_L_spa, self.L_spa_loss_weight)
                    if self._is_testing:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss'] = loss_dict['loss_L_spa'].item()
                        tmp_info_dict['original_loss'] = loss_L_spa
                        info_dict['loss_L_spa'] = tmp_info_dict
            
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss'] = loss_dict['loss_global_exposure'].item()
                    tmp_info_dict['original_loss'] = loss_global_exposure.item()
                    tmp_info_dict['mean_global_exposure'] = mean_global_exposure
                    info_dict['loss_global_exposure'] = tmp_info_dict
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss'] = loss_dict['loss_patch_exposure'].item()
                    tmp_info_dict['original_loss'] = loss_patch_exposure.item()
                    tmp_info_dict['mean_patch_exposure'] = mean_patch_exposure
                    info_dict['loss_patch_exposure'] = tmp_info_dict
                    if self.patch_exposure_tv_loss_weight > 0:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss'] = loss_dict['loss_patch_exposure_tv'].item()
                        tmp_info_dict['original_loss'] = loss_patch_exposure_tv.item()
                        info_dict['loss_patch_exposure_tv'] = tmp_info_dict
            
                # (defaultISP)map，
                if self._is_testing:
                    default_gray_img = ycbcr_nonlinear_org[:, 0, ...] # defaultISPY
                    default_patch_exposure_map = compute_patch_exposure_map(
                        default_gray_img, valid_mask=valid_mask, patch_size=16)

            chromaticity_weight = default_enhanced_dark_weight if self.chromaticity_use_dark_weight \
                else torch.ones_like(default_enhanced_dark_weight)

            if self.chromaticity_loss_linear_local_ccm_weight > 0 and linear_local_ccm_image is not None:
                loss_chromaticity_linear_local_ccm, _, chrom_linear_local_ccm_map, \
                    lc_centered_orig_linear_local_ccm_mean, lc_centered_enh_linear_local_ccm_mean = \
                        chromaticity_loss(linear_local_ccm_image, default_linear_enhanced_image,
                                          batch_data_samples=batch_data_samples,
                                          valid_mask=valid_mask,
                                          loss_type=self.chromaticity_loss_linear_local_ccm_type,
                                          ignore_dark_pixels=self.chromaticity_ignore_dark_pixels,
                                          dark_mask=chromaticity_default_linear_enhanced_dark_mask,
                                          n2s_mask=n2s_mask if self.n2s_loss_linear_weight < 0 else None,
                                          weight=chromaticity_weight,
                                          training=not self._is_testing,
                                          )
                self._add_loss(loss_dict, 'loss_chromaticity_linear_local_ccm', loss_chromaticity_linear_local_ccm, self.chromaticity_loss_linear_local_ccm_weight)
            
                if lc_centered_orig_linear_local_ccm_mean is not None and lc_centered_enh_linear_local_ccm_mean is not None and self.chroma_lc_spa_loss_linear_local_ccm_weight > 0:
                    loss_chroma_lc_spa_linear_local_ccm, _ = \
                        self.L_spa(lc_centered_orig_linear_local_ccm_mean,
                                   lc_centered_enh_linear_local_ccm_mean,
                                   valid_mask=valid_mask,
                                   training=not self._is_testing)
                    self._add_loss(loss_dict, 'loss_chroma_lc_spa_linear_local_ccm', loss_chroma_lc_spa_linear_local_ccm, self.chroma_lc_spa_loss_linear_local_ccm_weight)
                    if self._is_testing:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss_chroma_lc_spa_linear_local_ccm'] = loss_dict['loss_chroma_lc_spa_linear_local_ccm'].item()
                        tmp_info_dict['original_loss_chroma_lc_spa_linear_local_ccm'] = loss_chroma_lc_spa_linear_local_ccm.item()
                        info_dict['loss_chroma_lc_spa_linear_local_ccm'] = tmp_info_dict
            
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_chromaticity_linear_local_ccm'] = loss_dict['loss_chromaticity_linear_local_ccm'].item()
                    tmp_info_dict['original_loss_chromaticity_linear_local_ccm'] = loss_chromaticity_linear_local_ccm.item()
                    info_dict['loss_chromaticity_linear_local_ccm'] = tmp_info_dict

            if self.chromaticity_loss_linear_glo_ccm_weight > 0:
                loss_chromaticity_linear_glo_ccm, _, chrom_linear_glo_ccm_map, \
                    lc_centered_orig_linear_glo_ccm_mean, lc_centered_enh_linear_glo_ccm_mean = \
                        chromaticity_loss(linear_enhanced_image, default_linear_enhanced_image,
                                          batch_data_samples=batch_data_samples,
                                          valid_mask=valid_mask,
                                          loss_type=self.chromaticity_loss_linear_glo_ccm_type,
                                          ignore_dark_pixels=False,
                                          dark_mask=None,
                                          n2s_mask=n2s_mask if self.n2s_loss_linear_glo_ccm_weight < 0 else None,
                                          weight=chromaticity_weight,
                                          training=not self._is_testing,
                                          )
                self._add_loss(loss_dict, 'loss_chromaticity_linear_glo_ccm', loss_chromaticity_linear_glo_ccm, self.chromaticity_loss_linear_glo_ccm_weight)

                if lc_centered_orig_linear_glo_ccm_mean is not None and lc_centered_enh_linear_glo_ccm_mean is not None and self.chroma_lc_spa_loss_linear_glo_ccm_weight > 0:
                    loss_chroma_lc_spa_linear_glo_ccm, _ = self.L_spa(lc_centered_orig_linear_glo_ccm_mean,
                                                              lc_centered_enh_linear_glo_ccm_mean,
                                                              valid_mask=valid_mask,
                                                              training=not self._is_testing)
                    self._add_loss(loss_dict, 'loss_chroma_lc_spa_linear_glo_ccm', loss_chroma_lc_spa_linear_glo_ccm, self.chroma_lc_spa_loss_linear_glo_ccm_weight)
                    if self._is_testing:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss_chroma_lc_spa_linear_glo_ccm'] = loss_dict['loss_chroma_lc_spa_linear_glo_ccm'].item()
                        tmp_info_dict['original_loss_chroma_lc_spa_linear_glo_ccm'] = loss_chroma_lc_spa_linear_glo_ccm.item()
                        info_dict['loss_chroma_lc_spa_linear_glo_ccm'] = tmp_info_dict
            
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_chromaticity_linear_glo_ccm'] = loss_dict['loss_chromaticity_linear_glo_ccm'].item()
                    tmp_info_dict['original_loss_chromaticity_linear_glo_ccm'] = loss_chromaticity_linear_glo_ccm.item()
                    info_dict['loss_chromaticity_linear_glo_ccm'] = tmp_info_dict
                
            if self.chromaticity_loss_nonlinear_weight > 0:
                nonlinear_chromaticity_weight = chromaticity_weight
                if self.chromaticity_loss_nonlinear_light_weight_enhance > 0:
                    nonlinear_chromaticity_weight = nonlinear_chromaticity_weight * default_light_weight_enhance
                loss_chromaticity_nonlinear, loss_desat_nonlinear, chrom_nonlinear_map, \
                    lc_centered_orig_nonlinear_mean, lc_centered_enh_nonlinear_mean = chromaticity_loss(nonlinear_enhanced_image, default_enhanced_image,
                                                                batch_data_samples=batch_data_samples,
                                                                valid_mask=valid_mask,
                                                                loss_type=self.chromaticity_loss_nonlinear_type,
                                                                ignore_dark_pixels=self.chromaticity_ignore_dark_pixels,
                                                                dark_mask=default_enhanced_dark_mask,
                                                                n2s_mask=n2s_mask if self.n2s_loss_nonlinear_weight < 0 else None,
                                                                weight=nonlinear_chromaticity_weight,
                                                                training=not self._is_testing,
                                                                )
                self._add_loss(loss_dict, 'loss_chromaticity_nonlinear', loss_chromaticity_nonlinear, self.chromaticity_loss_nonlinear_weight)
                self._add_loss(loss_dict, 'loss_desat_nonlinear', loss_desat_nonlinear, self.desat_loss_nonlinear_weight)
            
                if lc_centered_orig_nonlinear_mean is not None and lc_centered_enh_nonlinear_mean is not None and self.chroma_lc_spa_loss_nonlinear_weight > 0:
                    loss_chroma_lc_spa_nonlinear, _ = \
                        self.L_spa(lc_centered_orig_nonlinear_mean,
                                   lc_centered_enh_nonlinear_mean,
                                   valid_mask=valid_mask,
                                   training=not self._is_testing)
                    self._add_loss(loss_dict, 'loss_chroma_lc_spa_nonlinear', loss_chroma_lc_spa_nonlinear, self.chroma_lc_spa_loss_nonlinear_weight)
                    if self._is_testing:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss_chroma_lc_spa_nonlinear'] = loss_dict['loss_chroma_lc_spa_nonlinear'].item()
                        tmp_info_dict['original_loss_chroma_lc_spa_nonlinear'] = loss_chroma_lc_spa_nonlinear.item()
                        info_dict['loss_chroma_lc_spa_nonlinear'] = tmp_info_dict
            
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_chromaticity_nonlinear'] = loss_dict['loss_chromaticity_nonlinear'].item()
                    tmp_info_dict['original_loss_chromaticity_nonlinear'] = loss_chromaticity_nonlinear.item()
                    info_dict['loss_chromaticity_nonlinear'] = tmp_info_dict
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_desat_nonlinear'] = loss_dict['loss_desat_nonlinear'].item()
                    tmp_info_dict['original_loss_desat_nonlinear'] = loss_desat_nonlinear.item()
                    info_dict['loss_desat_nonlinear'] = tmp_info_dict
                
            if self.L_spa_4D_cosine_loss_linear_local_ccm_weight > 0 and ycbcr_linear_local_ccm is not None:
                loss_L_spa_4D_cosine_linear_local_ccm, loss_L_spa_4D_cosine_linear_local_ccm_map = \
                    self.L_spa_4D_cosine(ycbcr_linear_org[:, 0:1, ...],
                                         ycbcr_linear_local_ccm[:, 0:1, ...],
                                         valid_mask=valid_mask,
                                         training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_L_spa_4D_cosine_linear_local_ccm', loss_L_spa_4D_cosine_linear_local_ccm, self.L_spa_4D_cosine_loss_linear_local_ccm_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_L_spa_4D_cosine_linear_local_ccm'] = loss_dict['loss_L_spa_4D_cosine_linear_local_ccm'].item()
                    tmp_info_dict['original_loss_L_spa_4D_cosine_linear_local_ccm'] = loss_L_spa_4D_cosine_linear_local_ccm.item()
                    info_dict['loss_L_spa_4D_cosine_linear_local_ccm'] = tmp_info_dict

            if self.L_spa_4D_cosine_loss_linear_global_ccm_weight > 0:
                loss_L_spa_4D_cosine_linear_global_ccm, loss_L_spa_4D_cosine_linear_global_ccm_map = \
                    self.L_spa_4D_cosine(ycbcr_linear_org[:, 0:1, ...],
                                         ycbcr_linear_enh[:, 0:1, ...],
                                         valid_mask=valid_mask,
                                         training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_L_spa_4D_cosine_linear_global_ccm', loss_L_spa_4D_cosine_linear_global_ccm, self.L_spa_4D_cosine_loss_linear_global_ccm_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_L_spa_4D_cosine_linear_global_ccm'] = loss_dict['loss_L_spa_4D_cosine_linear_global_ccm'].item()
                    tmp_info_dict['original_loss_L_spa_4D_cosine_linear_global_ccm'] = loss_L_spa_4D_cosine_linear_global_ccm.item()
                    info_dict['loss_L_spa_4D_cosine_linear_global_ccm'] = tmp_info_dict

            if self.L_spa_4D_cosine_loss_nonlinear_weight > 0:
                loss_L_spa_4D_cosine_nonlinear, loss_L_spa_4D_cosine_nonlinear_map = \
                    self.L_spa_4D_cosine(ycbcr_nonlinear_org[:, 0:1, ...],
                                         ycbcr_nonlinear_enh[:, 0:1, ...],
                                         valid_mask=valid_mask,
                                         training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_L_spa_4D_cosine_nonlinear', loss_L_spa_4D_cosine_nonlinear, self.L_spa_4D_cosine_loss_nonlinear_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_L_spa_4D_cosine_nonlinear'] = loss_dict['loss_L_spa_4D_cosine_nonlinear'].item()

            if self.L_color_loss_linear_weight > 0:
                loss_L_color_linear = L_color(linear_enhanced_image, valid_mask=valid_mask,
                                              loss_type=self.L_color_loss_type)
                self._add_loss(loss_dict, 'loss_L_color_linear', loss_L_color_linear, self.L_color_loss_linear_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_L_color_linear'] = loss_dict['loss_L_color_linear'].item()
                    tmp_info_dict['original_loss_L_color_linear'] = loss_L_color_linear.item()
                    info_dict['loss_L_color_linear'] = tmp_info_dict
            
            if self.L_color_loss_nonlinear_weight > 0:
                loss_L_color_nonlinear = L_color(nonlinear_enhanced_image, valid_mask=valid_mask,
                                                 loss_type=self.L_color_loss_type)
                self._add_loss(loss_dict, 'loss_L_color_nonlinear', loss_L_color_nonlinear, self.L_color_loss_nonlinear_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_L_color_nonlinear'] = loss_dict['loss_L_color_nonlinear'].item()
                    tmp_info_dict['original_loss_L_color_nonlinear'] = loss_L_color_nonlinear.item()
                    info_dict['loss_L_color_nonlinear'] = tmp_info_dict

            if self.relaxed_L_color_nonlinear_weight > 0:
                loss_relaxed_L_color_nonlinear = relaxed_L_color(nonlinear_enhanced_image, valid_mask=valid_mask,
                                                                loss_type=self.relaxed_L_color_nonlinear_type,
                                                                margin=self.relaxed_L_color_nonlinear_margin)
                self._add_loss(loss_dict, 'loss_relaxed_L_color_nonlinear', loss_relaxed_L_color_nonlinear, self.relaxed_L_color_nonlinear_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_relaxed_L_color_nonlinear'] = loss_dict['loss_relaxed_L_color_nonlinear'].item()
                    tmp_info_dict['original_loss_relaxed_L_color_nonlinear'] = loss_relaxed_L_color_nonlinear.item()
                    info_dict['loss_relaxed_L_color_nonlinear'] = tmp_info_dict

            if self.hessian_glo_ccm_img_magnitude_weight > 0:
                loss_hessian_glo_ccm_img_magnitude, hessian_glo_ccm_img_magnitude_map = \
                    self.hessian_smoothness_loss(torch.linalg.norm(linear_enhanced_image, 2, dim=1, keepdim=True),
                                                 valid_mask=valid_mask,
                                                 edge_weight=default_enhanced_edge_weight if self.hessian_glo_ccm_img_magnitude_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_hessian_glo_ccm_img_magnitude', loss_hessian_glo_ccm_img_magnitude, self.hessian_glo_ccm_img_magnitude_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_hessian_glo_ccm_img_magnitude'] = loss_dict['loss_hessian_glo_ccm_img_magnitude'].item()
                    tmp_info_dict['original_loss_hessian_glo_ccm_img_magnitude'] = loss_hessian_glo_ccm_img_magnitude.item()
                    info_dict['loss_hessian_glo_ccm_img_magnitude'] = tmp_info_dict

            if self.hessian_nonlinear_img_magnitude_weight > 0:
                loss_hessian_nonlinear_img_magnitude, hessian_nonlinear_img_magnitude_map = \
                    self.hessian_smoothness_loss(torch.linalg.norm(nonlinear_enhanced_image, 2, dim=1, keepdim=True),
                                                 valid_mask=valid_mask,
                                                 edge_weight=default_enhanced_edge_weight if self.hessian_nonlinear_img_magnitude_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_hessian_nonlinear_img_magnitude', loss_hessian_nonlinear_img_magnitude, self.hessian_nonlinear_img_magnitude_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_hessian_nonlinear_img_magnitude'] = loss_dict['loss_hessian_nonlinear_img_magnitude'].item()
                    tmp_info_dict['original_loss_hessian_nonlinear_img_magnitude'] = loss_hessian_nonlinear_img_magnitude.item()
                    info_dict['loss_hessian_nonlinear_img_magnitude'] = tmp_info_dict

            if self.tv_loss_linear_glo_ccm_magnitude > 0:
                linear_glo_ccm_image_magnitude = torch.linalg.norm(linear_enhanced_image, 2, dim=1, keepdim=True)
                loss_tv_linear, tmp_loss_x, tmp_loss_y = \
                    tv_loss_isotropic_edge_aware(linear_glo_ccm_image_magnitude,
                                                 valid_mask=valid_mask,
                                                # weight_map=default_enhanced_edge_weight if self.tv_loss_linear_glo_ccm_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_tv_linear_magnitude', loss_tv_linear, self.tv_loss_linear_glo_ccm_magnitude)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_tv_linear_magnitude'] = loss_dict['loss_tv_linear_magnitude'].item()
                    tmp_info_dict['original_loss_tv_linear_magnitude'] = loss_tv_linear.item()
                    info_dict['loss_tv_linear_magnitude'] = tmp_info_dict
                
            if self.tv_loss_nonlinear_magnitude > 0:
                nonlinear_enhanced_image_magnitude = torch.linalg.norm(nonlinear_enhanced_image, 2, dim=1, keepdim=True)
                loss_tv_nonlinear, tmp_loss_x, tmp_loss_y = \
                    tv_loss_isotropic_edge_aware(nonlinear_enhanced_image_magnitude,
                                                 valid_mask=valid_mask,
                                                # weight_map=default_enhanced_edge_weight if self.tv_loss_nonlinear_use_edge_weight else None
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_tv_nonlinear_magnitude', loss_tv_nonlinear, self.tv_loss_nonlinear_magnitude)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_tv_nonlinear_magnitude'] = loss_dict['loss_tv_nonlinear_magnitude'].item()
                    tmp_info_dict['original_loss_tv_nonlinear_magnitude'] = loss_tv_nonlinear.item()
                    info_dict['loss_tv_nonlinear_magnitude'] = tmp_info_dict

            if self.tv_loss_weight > 0:
                # Ytv loss
                loss_tv_nonlinear_y, loss_tv_nonlinear_y_xdim, loss_tv_nonlinear_y_ydim = \
                    tv_loss_weighted_channelwise(nonlinear_residual_ycbcr[:, 0:1],
                                     valid_mask=valid_mask,
                                     training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_tv_nonlinear_y', loss_tv_nonlinear_y, self.tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_tv_nonlinear_y'] = loss_dict['loss_tv_nonlinear_y'].item()
                    tmp_info_dict['original_loss_tv_nonlinear_y'] = loss_tv_nonlinear_y.item()
                    info_dict['loss_tv_nonlinear_y'] = tmp_info_dict

            if self.linear_local_img_tv_loss_weight > 0 and linear_local_ccm_image is not None:
                loss_tv_linear_local, loss_tv_linear_local_xdim, loss_tv_linear_local_ydim = \
                    tv_loss_isotropic_edge_aware(linear_local_ccm_image,
                                                 valid_mask=valid_mask,
                                                 weight_map=default_enhanced_edge_weight if self.linear_local_img_tv_loss_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_tv_linear_local', loss_tv_linear_local, self.linear_local_img_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_tv_linear_local'] = loss_dict['loss_tv_linear_local'].item()
                    tmp_info_dict['original_loss_tv_linear_local'] = loss_tv_linear_local.item()
                    info_dict['loss_tv_linear_local'] = tmp_info_dict
                
            if self.linear_global_img_tv_loss_weight > 0:
                _edge_w = default_enhanced_edge_weight if self.linear_global_img_tv_loss_use_edge_weight else None
                if self.linear_global_img_tv_loss_reverse_dark_weight > 0 and _edge_w is not None:
                    _edge_w = _edge_w * (reverse_default_enhanced_dark_weight * self.linear_global_img_tv_loss_reverse_dark_weight).clamp_min(1.0)
            
                loss_tv_linear_enh, loss_tv_linear_enh_xdim, loss_tv_linear_enh_ydim = \
                    tv_loss_isotropic_edge_aware(linear_enhanced_image,
                                                 valid_mask=valid_mask,
                                                 weight_map=_edge_w,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_tv_linear_enh', loss_tv_linear_enh, self.linear_global_img_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_tv_linear_enh'] = loss_dict['loss_tv_linear_enh'].item()
                    tmp_info_dict['original_loss_tv_linear_enh'] = loss_tv_linear_enh.item()
                    info_dict['loss_tv_linear_enh'] = tmp_info_dict
                
                    # defaultISPtv loss
                    loss_tv_default_linear_enh, loss_tv_default_linear_enh_xdim, loss_tv_default_linear_enh_ydim = \
                        tv_loss_isotropic_edge_aware(default_linear_enhanced_image,
                                         valid_mask=valid_mask,
                                         training=not self._is_testing)
                    self._add_loss(loss_dict, 'loss_tv_default_linear_enh', loss_tv_default_linear_enh, self.linear_global_img_tv_loss_weight)
                    if self._is_testing:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss_tv_default_linear_enh'] = loss_dict['loss_tv_default_linear_enh'].item()
                        tmp_info_dict['original_loss_tv_default_linear_enh'] = loss_tv_default_linear_enh.item()

            if self.nonlinear_img_tv_loss_weight > 0:
                loss_tv_nonlinear_enh, loss_tv_nonlinear_enh_xdim, loss_tv_nonlinear_enh_ydim = \
                    tv_loss_isotropic_edge_aware(nonlinear_enhanced_image,
                                                 valid_mask=valid_mask,
                                                 weight_map=default_enhanced_edge_weight if self.nonlinear_img_tv_loss_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_tv_nonlinear_enh', loss_tv_nonlinear_enh, self.nonlinear_img_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_tv_nonlinear_enh'] = loss_dict['loss_tv_nonlinear_enh'].item()
                    tmp_info_dict['original_loss_tv_nonlinear_enh'] = loss_tv_nonlinear_enh.item()
                    info_dict['loss_tv_nonlinear_enh'] = tmp_info_dict
                
                    # defaultISPtv loss
                    loss_tv_default_enh, loss_tv_default_enh_xdim, loss_tv_default_enh_ydim = \
                        tv_loss_weighted_channelwise(default_enhanced_image,
                                         valid_mask=valid_mask,
                                         training=not self._is_testing)
                    self._add_loss(loss_dict, 'loss_tv_default_enh', loss_tv_default_enh, self.nonlinear_img_tv_loss_weight)
                    if self._is_testing:
                        tmp_info_dict = OrderedDict()
                        tmp_info_dict['weighted_loss_tv_default_enh'] = loss_dict['loss_tv_default_enh'].item()
                        tmp_info_dict['original_loss_tv_default_enh'] = loss_tv_default_enh.item()
                        info_dict['loss_tv_default_enh'] = tmp_info_dict

            # linear ccm: global @ local
            if self.linear_param_tv_loss_weight > 0:
                loss_linear_tv, tmp_loss_x, tmp_loss_y = tv_loss_weighted_vector(linear_enhanced_ccm,
                                                                                 valid_mask=valid_mask,
                                                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_linear_param_tv', loss_linear_tv, self.linear_param_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_linear_param_tv'] = loss_dict['loss_linear_param_tv'].item()
                    tmp_info_dict['original_loss_linear_param_tv'] = loss_linear_tv.item()
                    info_dict['loss_linear_param_tv'] = tmp_info_dict

            # linearlocal ccm
            if self.linear_local_ccm_param_tv_loss_weight > 0 and local is not None:
                loss_linear_local_ccm_tv, tmp_loss_x, tmp_loss_y = tv_loss_weighted_channelwise(local,
                                                                                           valid_mask=valid_mask,
                                                                                           weight_map=default_enhanced_edge_weight if self.linear_local_ccm_param_tv_loss_use_edge_weight else None,
                                                                                           training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_linear_local_ccm_param_tv', loss_linear_local_ccm_tv, self.linear_local_ccm_param_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_linear_local_ccm_param_tv'] = loss_dict['loss_linear_local_ccm_param_tv'].item()
                    tmp_info_dict['original_loss_linear_local_ccm_param_tv'] = loss_linear_local_ccm_tv.item()
                    info_dict['loss_linear_local_ccm_param_tv'] = tmp_info_dict

            # linearglobal ccm
            if self.linear_global_ccm_param_tv_loss_weight > 0 and glo is not None and glo.shape[-1] > 1:
                _edge_w = default_enhanced_edge_weight if self.linear_global_ccm_param_tv_loss_use_edge_weight else None
                if self.linear_global_ccm_param_tv_loss_reverse_dark_weight > 0 and _edge_w is not None:
                    _edge_w = _edge_w * (reverse_default_enhanced_dark_weight * self.linear_global_ccm_param_tv_loss_reverse_dark_weight).clamp_min(1.0)
                if self.linear_global_ccm_param_tv_loss_relative:
                    loss_linear_global_ccm_tv, tmp_loss_x, tmp_loss_y = \
                        tv_loss_relative_isotropic_edge_aware(glo, valid_mask=valid_mask, weight_map=_edge_w,
                                                             tau=self.linear_global_ccm_param_tv_loss_relative_tau,
                                                             training=not self._is_testing)
                else:
                    loss_linear_global_ccm_tv, tmp_loss_x, tmp_loss_y = \
                        tv_loss_isotropic_edge_aware(glo, valid_mask=valid_mask, weight_map=_edge_w, training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_linear_global_ccm_param_tv', loss_linear_global_ccm_tv, self.linear_global_ccm_param_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_linear_global_ccm_param_tv'] = loss_dict['loss_linear_global_ccm_param_tv'].item()
                    tmp_info_dict['original_loss_linear_global_ccm_param_tv'] = loss_linear_global_ccm_tv.item()
                    info_dict['loss_linear_global_ccm_param_tv'] = tmp_info_dict

            if self.nonlinear_param_tv_loss_weight > 0:
                _nl_edge_w = default_enhanced_edge_weight if self.nonlinear_param_tv_loss_use_edge_weight else None
                if self.nonlinear_param_tv_loss_reverse_dark_weight > 0 and _nl_edge_w is not None:
                    _nl_edge_w = _nl_edge_w * (reverse_default_enhanced_dark_weight * self.nonlinear_param_tv_loss_reverse_dark_weight).clamp_min(1.0)
                _nl_cat = torch.cat(r_list, dim=1)
                if self.nonlinear_param_tv_loss_relative:
                    loss_nonlinear_tv, tmp_loss_x, tmp_loss_y = \
                        tv_loss_relative_isotropic_edge_aware(_nl_cat, valid_mask=valid_mask, weight_map=_nl_edge_w,
                                                             tau=self.nonlinear_param_tv_loss_relative_tau,
                                                             training=not self._is_testing)
                else:
                    loss_nonlinear_tv, tmp_loss_x, tmp_loss_y = \
                        tv_loss_isotropic_edge_aware(_nl_cat, valid_mask=valid_mask, weight_map=_nl_edge_w, training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_nonlinear_param_tv', loss_nonlinear_tv, self.nonlinear_param_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_nonlinear_param_tv'] = loss_dict['loss_nonlinear_param_tv'].item()
                    tmp_info_dict['original_loss_nonlinear_param_tv'] = loss_nonlinear_tv.item()
                    info_dict['loss_nonlinear_param_tv'] = tmp_info_dict

            if self.chrom_linear_glo_ccm_tv_loss_weight > 0:
                normalized_linear_glo_ccm_chromaticity = F.normalize(linear_enhanced_image, p=2, dim=1, eps=1e-6)
                loss_chrom_linear_glo_ccm_tv, tmp_loss_x, tmp_loss_y = \
                    tv_loss_isotropic_edge_aware(normalized_linear_glo_ccm_chromaticity,
                                                 valid_mask=valid_mask,
                                                 weight_map=default_enhanced_edge_weight if self.chrom_linear_glo_ccm_tv_loss_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_chrom_linear_glo_ccm_tv', loss_chrom_linear_glo_ccm_tv, self.chrom_linear_glo_ccm_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_chrom_linear_glo_ccm_tv'] = loss_dict['loss_chrom_linear_glo_ccm_tv'].item()
                    tmp_info_dict['original_loss_chrom_linear_glo_ccm_tv'] = loss_chrom_linear_glo_ccm_tv.item()
                    info_dict['loss_chrom_linear_glo_ccm_tv'] = tmp_info_dict

            if self.chrom_nonlinear_tv_loss_weight > 0:
                normalized_nonlinear_glo_ccm_chromaticity = F.normalize(nonlinear_enhanced_image, p=2, dim=1, eps=1e-6)
                loss_chrom_nonlinear_glo_ccm_tv, tmp_loss_x, tmp_loss_y = \
                    tv_loss_isotropic_edge_aware(normalized_nonlinear_glo_ccm_chromaticity,
                                                 valid_mask=valid_mask,
                                                 weight_map=default_enhanced_edge_weight if self.chrom_nonlinear_tv_loss_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_chrom_nonlinear_glo_ccm_tv', loss_chrom_nonlinear_glo_ccm_tv, self.chrom_nonlinear_tv_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_chrom_nonlinear_glo_ccm_tv'] = loss_dict['loss_chrom_nonlinear_glo_ccm_tv'].item()
                    tmp_info_dict['original_loss_chrom_nonlinear_glo_ccm_tv'] = loss_chrom_nonlinear_glo_ccm_tv.item()
                    info_dict['loss_chrom_nonlinear_glo_ccm_tv'] = tmp_info_dict

            if self.sat_preserve_loss_weight > 0:
                loss_sat_preserve_nonlinear = sat_preserve_hinge_nodiv(default_enhanced_image, nonlinear_enhanced_image,
                                                                       valid_mask=valid_mask,
                                                                       )
                self._add_loss(loss_dict, 'loss_sat_preserve_nonlinear', loss_sat_preserve_nonlinear, self.sat_preserve_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_sat_preserve_nonlinear'] = loss_dict['loss_sat_preserve_nonlinear'].item()
                    tmp_info_dict['original_loss_sat_preserve_nonlinear'] = loss_sat_preserve_nonlinear.item()
                    info_dict['loss_sat_preserve_nonlinear'] = tmp_info_dict
        
            if self.contrast_preserve_loss_weight > 0:
                loss_contrast_preserve_nonlinear, loss_contrast_preserve_nonlinear_map = contrast_preserve_hinge(ycbcr_nonlinear_enh[:, 0, ...], ycbcr_nonlinear_org[:, 0, ...],
                                                                          valid_mask=valid_mask,
                                                                          dark_weight=default_enhanced_dark_weight,
                                                                          training=not self._is_testing,
                                                                          )
                self._add_loss(loss_dict, 'loss_contrast_preserve_nonlinear', loss_contrast_preserve_nonlinear, self.contrast_preserve_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_contrast_preserve_nonlinear'] = loss_dict['loss_contrast_preserve_nonlinear'].item()
                    tmp_info_dict['original_loss_contrast_preserve_nonlinear'] = loss_contrast_preserve_nonlinear.item()
                    info_dict['loss_contrast_preserve_nonlinear'] = tmp_info_dict
            
            if self.saturation_loss_weight > 0:
                if self.saturation_loss_dark_weight:
                    dark_weight = dark_weight_smoothstep(ycbcr_linear_org[:, 0, ...], valid_mask)
                else:
                    dark_weight = None
                loss_saturation_linear, vis_info_linear = saturation_loss_ycbcr(ycbcr_linear_enh,
                                                                                ycbcr_linear_org,
                                                                                valid_mask=valid_mask,
                                                                                training=not self._is_testing,
                                                                                dark_weight=dark_weight)
                self._add_loss(loss_dict, 'loss_saturation_linear', loss_saturation_linear, self.saturation_loss_weight)
                loss_saturation_nonlinear, vis_info_nonlinear = saturation_loss_ycbcr(ycbcr_nonlinear_enh,
                                                                                      ycbcr_nonlinear_org,
                                                                                      valid_mask=valid_mask,
                                                                                      training=not self._is_testing,
                                                                                      dark_weight=dark_weight)
                self._add_loss(loss_dict, 'loss_saturation_nonlinear', loss_saturation_nonlinear, self.saturation_loss_weight)
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_saturation_linear'] = loss_dict['loss_saturation_linear'].item()
                    tmp_info_dict['original_loss_saturation_linear'] = loss_saturation_linear.item()
                    info_dict['loss_saturation_linear'] = tmp_info_dict
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_saturation_nonlinear'] = loss_dict['loss_saturation_nonlinear'].item()
                    tmp_info_dict['original_loss_saturation_nonlinear'] = loss_saturation_nonlinear.item()
                    info_dict['loss_saturation_nonlinear'] = tmp_info_dict


            if self.n2s_loss_linear_weight > 0:
                if n2s_mask == None:
                    n2s_mask = valid_mask
                # v2，loss
                n2s_loss_linear = compute_self_supervised_loss_v2(default_linear_enhanced_image, linear_enhanced_image, n2s_mask, valid_mask)
                self._add_loss(loss_dict, 'loss_n2s_linear', n2s_loss_linear, self.n2s_loss_linear_weight)

            if self.n2s_loss_nonlinear_weight > 0:
                if n2s_mask == None:
                    n2s_mask = valid_mask
                n2s_loss_nonlinear = compute_self_supervised_loss_v2(default_enhanced_image, nonlinear_enhanced_image, n2s_mask, valid_mask)
                self._add_loss(loss_dict, 'loss_n2s_nonlinear', n2s_loss_nonlinear, self.n2s_loss_nonlinear_weight)

            if self.linear_range_loss_weight > 0:
                linear_range_loss = range_loss(linear_enhanced_image)
                self._add_loss(loss_dict, 'loss_linear_range', linear_range_loss, self.linear_range_loss_weight)
            if self.nonlinear_range_loss_weight > 0:
                nonlinear_range_loss = range_loss(nonlinear_enhanced_image)
                self._add_loss(loss_dict, 'loss_nonlinear_range', nonlinear_range_loss, self.nonlinear_range_loss_weight)

            # ，default ISP，，
            if self._is_testing and default_enhanced_image is None:
                default_enhanced_image, _ = default_ISP(x_i, metainfo)

            if self.nonlinear_y_spa_loss_weight > 0:
                nonlinear_y_spa_loss, nonlinear_y_spa_loss_map = \
                    self.L_spa(ycbcr_linear_org[:, 0:1, :, :],
                               ycbcr_nonlinear_enh[:, 0:1, :, :],
                               valid_mask,
                               training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_nonlinear_y_spa', nonlinear_y_spa_loss, self.nonlinear_y_spa_loss_weight)

            if self.nonlinear_cb_spa_loss_weight > 0:
                nonlinear_cb_spa_loss, nonlinear_cb_spa_loss_map = \
                    self.L_spa(ycbcr_linear_org[:, 1:2, :, :],
                               ycbcr_nonlinear_enh[:, 1:2, :, :],
                               valid_mask,
                               training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_nonlinear_cb_spa', nonlinear_cb_spa_loss, self.nonlinear_cb_spa_loss_weight)
        
            if self.nonlinear_cr_spa_loss_weight > 0:
                nonlinear_cr_spa_loss, nonlinear_cr_spa_loss_map = \
                    self.L_spa(ycbcr_linear_org[:, 2:3, :, :],
                               ycbcr_nonlinear_enh[:, 2:3, :, :],
                               valid_mask,
                               training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_nonlinear_cr_spa', nonlinear_cr_spa_loss, self.nonlinear_cr_spa_loss_weight)

            if self.hessian_glo_ccm_weight > 0 and glo is not None:
                hessian_glo_ccm_loss, hessian_glo_ccm_loss_map = \
                    self.hessian_smoothness_loss(glo, valid_mask=valid_mask,
                                                 edge_weight=default_enhanced_edge_weight if self.hessian_glo_ccm_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_hessian_glo_ccm', hessian_glo_ccm_loss, self.hessian_glo_ccm_weight)
            
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_hessian_glo_ccm'] = loss_dict['loss_hessian_glo_ccm'].item()
                    tmp_info_dict['original_loss_hessian_glo_ccm'] = hessian_glo_ccm_loss.item()
                    info_dict['loss_hessian_glo_ccm'] = tmp_info_dict
                
            if self.hessian_nonlinear_weight > 0:
                hessian_nonlinear_loss, hessian_nonlinear_loss_map = \
                    self.hessian_smoothness_loss(torch.cat(r_list, dim=1),
                                                 valid_mask=valid_mask,
                                                 edge_weight=default_enhanced_edge_weight if self.hessian_nonlinear_use_edge_weight else None,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_hessian_nonlinear', hessian_nonlinear_loss, self.hessian_nonlinear_weight)
            
                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_hessian_nonlinear'] = loss_dict['loss_hessian_nonlinear'].item()
                    tmp_info_dict['original_loss_hessian_nonlinear'] = hessian_nonlinear_loss.item()
                    info_dict['loss_hessian_nonlinear'] = tmp_info_dict

            if self.linear_global_y_tv_loss_weight > 0:
                _edge_w = default_enhanced_edge_weight if self.linear_global_y_tv_loss_use_edge_weight else None
                if self.linear_global_y_tv_loss_reverse_dark_weight > 0 and _edge_w is not None:
                    _edge_w = _edge_w * (reverse_default_enhanced_dark_weight * self.linear_global_y_tv_loss_reverse_dark_weight).clamp_min(1.0)
                linear_global_y_tv_loss, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(ycbcr_linear_enh[:, 0:1, :, :],
                                                                             valid_mask=valid_mask,
                                                                             weight_map=_edge_w,
                                                                             training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_linear_global_y_tv', linear_global_y_tv_loss, self.linear_global_y_tv_loss_weight)
        
            if self.nonlinear_y_tv_loss_weight > 0:
                _edge_w = default_enhanced_edge_weight if self.nonlinear_y_tv_loss_use_edge_weight else None
                if self.nonlinear_y_tv_loss_reverse_dark_weight > 0 and _edge_w is not None:
                    _edge_w = _edge_w * (reverse_default_enhanced_dark_weight * self.nonlinear_y_tv_loss_reverse_dark_weight).clamp_min(1.0)
                nonlinear_y_tv_loss, tmp_loss_x, tmp_loss_y = \
                    tv_loss_isotropic_edge_aware(ycbcr_nonlinear_enh[:, 0:1, :, :],
                                                 valid_mask=valid_mask,
                                                 weight_map=_edge_w,
                                                 training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_nonlinear_y_tv', nonlinear_y_tv_loss, self.nonlinear_y_tv_loss_weight)

                if self._is_testing:
                    tmp_info_dict = OrderedDict()
                    tmp_info_dict['weighted_loss_nonlinear_y_tv'] = loss_dict['loss_nonlinear_y_tv'].item()
                    tmp_info_dict['original_loss_nonlinear_y_tv'] = nonlinear_y_tv_loss.item()
                    info_dict['loss_nonlinear_y_tv'] = tmp_info_dict
                
            if self.nonlinear_cbcr_tv_loss_weight > 0:
                _edge_w = default_enhanced_edge_weight if self.nonlinear_cbcr_tv_loss_use_edge_weight else None
                if self.nonlinear_cbcr_tv_loss_reverse_dark_weight > 0 and _edge_w is not None:
                    _edge_w = _edge_w * (reverse_default_enhanced_dark_weight * self.nonlinear_cbcr_tv_loss_reverse_dark_weight).clamp_min(1.0)
                nonlinear_cbcr_tv_loss, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(ycbcr_nonlinear_enh[:, 1:3, :, :],
                                                                             valid_mask=valid_mask,
                                                                             weight_map=_edge_w,
                                                                             training=not self._is_testing)
                self._add_loss(loss_dict, 'loss_nonlinear_cbcr_tv', nonlinear_cbcr_tv_loss, self.nonlinear_cbcr_tv_loss_weight)

        if self.model == "Enhancer":
            x_nl = self.enhancer(x_l).clip(0, 1)
            x_l = x_nl
            enhancer_enhanced_image = x_nl.detach()
            linear_enhanced_image = enhancer_enhanced_image
            nonlinear_enhanced_image = enhancer_enhanced_image
        elif self.model == "Raw-adapter":
            x = self.pre_encoder(x_l) # Input-level Adapter
            # ada = self.model_adapter([x[0], x[1], x[2], x[3]]) # 1 24 104 152
            raw_adapter_image = x[-1].clip(0, 1) # 4 3 416 608
            x_l = raw_adapter_image
            x_nl = raw_adapter_image
            nonlinear_enhanced_image = raw_adapter_image
            if linear_enhanced_image is not None:
                nonlinear_residual = raw_adapter_image - linear_enhanced_image
        elif self.model == "RAOD":
            start_time = time.time()
            x_l = self.pre_processor(x_l)
            end_time = time.time()
            elapsed_time = end_time - start_time
            print(f": {elapsed_time:.6f} ")
        elif self.model == "IA_ISP":
            x_l = self.pre_processor(x_l)
        

        # batch_data_samples，
        if batch_data_samples is not None and self._is_testing and self.calculate_perceptual_metrics:
            self._store_enhanced_images(batch_data_samples, info_dict,
                                        linear_enhanced_image=linear_enhanced_image,
                                        nonlinear_enhanced_image=nonlinear_enhanced_image,
                                        linear_local_ccm_image=linear_local_ccm_image)
        
        # batch_data_samples，(bbox)
        if self._is_testing and batch_data_samples is not None and self.calculate_perceptual_metrics:
            self._store_comprehensive_analysis_data(
                local, glo, r_list, nonlinear_residual, linear_enhanced_ccm,
                default_enhanced_image,
                linear_enhanced_image, linear_residual, gray_img,
                nonlinear_enhanced_image,
                x_i, batch_data_samples,
                patch_exposure_map=patch_exposure_map,
                default_patch_exposure_map=default_patch_exposure_map, # map
                chrom_linear_map=chrom_linear_map,
                chrom_nonlinear_map=chrom_nonlinear_map,
                img_type_for_loss=self.img_type_for_loss,
                default_linear_enhanced_image=default_linear_enhanced_image,
                default_linear_enhanced_ycbcr=ycbcr_linear_org, # defaultISP YCbCr
                default_enhanced_ycbcr=ycbcr_nonlinear_org, # defaultISP YCbCr
                pred_linear_enhanced_ycbcr=ycbcr_linear_enh, # YCbCr
                pred_nonlinear_enhanced_ycbcr=ycbcr_nonlinear_enh, # YCbCr
                pred_nonlinear_residual_ycbcr=nonlinear_residual_ycbcr,
                chromaticity_default_linear_enhanced_dark_mask=chromaticity_default_linear_enhanced_dark_mask,
                exposure_default_linear_enhanced_dark_mask=exposure_default_linear_enhanced_dark_mask,
                default_enhanced_dark_mask=default_enhanced_dark_mask,
                loss_tv_linear_enh_xdim=loss_tv_linear_enh_xdim, # predxtv loss
                loss_tv_linear_enh_ydim=loss_tv_linear_enh_ydim, # predytv loss
                loss_tv_default_linear_enh_xdim=loss_tv_default_linear_enh_xdim, # defaultISPxtv loss
                loss_tv_default_linear_enh_ydim=loss_tv_default_linear_enh_ydim, # defaultISPytv loss
                loss_tv_nonlinear_y_xdim=loss_tv_nonlinear_y_xdim, # predYxtv loss
                loss_tv_nonlinear_y_ydim=loss_tv_nonlinear_y_ydim, # predYytv loss
                loss_tv_nonlinear_enh_xdim=loss_tv_nonlinear_enh_xdim, # predxtv loss
                loss_tv_nonlinear_enh_ydim=loss_tv_nonlinear_enh_ydim, # predytv loss
                loss_tv_default_enh_xdim=loss_tv_default_enh_xdim, # defaultISPxtv loss
                loss_tv_default_enh_ydim=loss_tv_default_enh_ydim, # defaultISPytv loss
                loss_L_spa_map=loss_L_spa_map, # predL_spa loss map
                loss_contrast_preserve_nonlinear_map=loss_contrast_preserve_nonlinear_map, # predloss map
                linear_local_ccm_image=linear_local_ccm_image, # predlocal ccm
                loss_L_spa_4D_cosine_linear_local_ccm_map=loss_L_spa_4D_cosine_linear_local_ccm_map,
                loss_L_spa_4D_cosine_linear_global_ccm_map=loss_L_spa_4D_cosine_linear_global_ccm_map,
                loss_L_spa_4D_cosine_nonlinear_map=loss_L_spa_4D_cosine_nonlinear_map,
                hessian_glo_ccm_loss_map=hessian_glo_ccm_loss_map, # predccmhessianloss map
                hessian_nonlinear_loss_map=hessian_nonlinear_loss_map, # predhessianloss map
                patch_loss_map=patch_loss_map, # losspatch_loss_map
            )

        # FIDLPIPSSSIMNIQEBRISQUE
        if self._is_testing and batch_data_samples is not None and self.calculate_perceptual_metrics:
            self._compute_image_quality_metrics(
                vis_image, 
                batch_data_samples,
                default_enhanced_image
            )

        """Forward function."""
        # （ImageNet），TwoStageRAWDetector proposal/bbox
        if self.training:
            self._last_vis_image = x_nl.detach()

        if self.use_imagenet_normalization:
            _imagenet_mean = x_nl.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            _imagenet_std = x_nl.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            x_nl = (x_nl - _imagenet_mean) / _imagenet_std

        if self.deep_stem: # False
            x = self.stem(x_nl)
        else: # True
            x = self.conv1(x_nl) # 1 64 208 304
            x = self.norm1(x) 
            x = self.relu(x)
        if self.model != "LIS":
            x = self.maxpool(x) # 1 64 208 304
        outs = []
        for i, layer_name in enumerate(self.res_layers):
            res_layer = getattr(self, layer_name)
            if self.model == "LIS":
                x = self.AdaD[i](x)
            x = res_layer(x) # (104 152) (52 76) (26 38) (13 19)
            if i in self.out_indices: # self.out_indices (0,1,2,3)
                outs.append(x)
        return tuple(outs), loss_dict

    def compute_local_contrast_loss(self, local, batch_data_samples, vis_image=None, valid_mask=None):
        """
         Loss， local (CCM) object 
        
        Args:
            local: [B, 12, H, W] - pixel-wise CCM 
            batch_data_samples: GT bboxes 
            vis_image: [B, 3, H, W] - debug（）
            
        Returns:
            loss: loss
        
        Loss :
            - 'margin': margin loss, max(0, margin - (obj_response - bg_response))
            - 'bg_suppress': 
            - 'soft_contrast': soft , -log(sigmoid(obj_response - bg_response))
        """
        B, C, H, W = local.shape
        device = local.device
        
        # （12L2）
        # [B, H, W]
        local_response = torch.norm(local, dim=1)
        
        # batch_data_samples object mask
        # object_mask: [B, H, W], object=1, =0
        object_mask = torch.zeros(B, H, W, device=device)
        all_bboxes_feat = [] # 
        
        for i, data_sample in enumerate(batch_data_samples):
            # （padding）
            # img_shape resize (H_img, W_img)
            img_shape = data_sample.metainfo.get('img_shape', (H, W))
            H_img, W_img = img_shape[:2]
            
            if not hasattr(data_sample, 'gt_instances'):
                continue
            if not hasattr(data_sample.gt_instances, 'bboxes'):
                continue
            bboxes = data_sample.gt_instances.bboxes
            if len(bboxes) == 0:
                continue
                
            # ，
            # img_shape resize (H_img, W_img)
            img_shape = data_sample.metainfo.get('img_shape', (H, W))
            H_img, W_img = img_shape[:2]
            
            for bbox in bboxes:
                if not self.training:
                    scale_factor = bbox.new_tensor(data_sample.metainfo.get('scale_factor', (1, 1))).repeat(2)
                    bbox = bbox * scale_factor
                
                # bbox img_shape 
                x1, y1, x2, y2 = bbox.detach().cpu().numpy()
                x1_feat = int(max(0, min(x1, W-1)))
                y1_feat = int(max(0, min(y1, H-1)))
                x2_feat = int(max(0, min(x2, W-1)))
                y2_feat = int(max(0, min(y2, H-1)))
                
                if i == 0: # bbox
                    all_bboxes_feat.append([x1_feat, y1_feat, x2_feat, y2_feat])
                
                # object 
                if y2_feat > y1_feat and x2_feat > x1_feat:
                    object_mask[i, y1_feat:y2_feat, x1_feat:x2_feat] = 1.0
        
        # mask
        bg_mask = valid_mask * (1.0 - object_mask)
        
        # object 
        obj_pixels = object_mask.sum(dim=(1, 2))
        bg_pixels = bg_mask.sum(dim=(1, 2))
        
        # ， batch 
        obj_response = (local_response * object_mask).sum(dim=(1, 2)) / (obj_pixels + 1e-8) # [B]
        bg_response = (local_response * bg_mask).sum(dim=(1, 2)) / (bg_pixels + 1e-8) # [B]
        
        # 
        valid_samples = (obj_pixels >= 1) & (bg_pixels >= 1)
        if valid_samples.sum() < 1:
            return torch.tensor(0.0, device=device)
        
        obj_response = obj_response[valid_samples]
        bg_response = bg_response[valid_samples]
        

        # loss 
        if self.local_contrast_loss_type == 'margin':
            # Margin Loss: obj_response > bg_response + margin
            loss = F.relu(self.local_contrast_loss_margin - (obj_response - bg_response))
            loss = loss.mean()
        elif self.local_contrast_loss_type == 'bg_suppress':
            # ：， object 
            loss = bg_response.mean()
        elif self.local_contrast_loss_type == 'soft_contrast':
            # Soft ： sigmoid 
            # obj_response > bg_response
            diff = obj_response - bg_response
            loss = (-torch.log(torch.sigmoid(diff) + 1e-8)).mean()
        else:
            loss = torch.tensor(0.0, device=device)
        
        return loss

    def compute_local_lightness_contrast_loss(self, enhanced_image, batch_data_samples,
                                              valid_mask=None):
        """
         Loss
        
        Args:
            enhanced_image: [B, 3, H, W] - RGB 
            batch_data_samples: GT bboxes 
            
        Returns:
            loss: loss
        """
        B, C, H, W = enhanced_image.shape
        device = enhanced_image.device
        
        # vis_image [0, 1] 
        # [B, 1, H, W] -> Squeeze -> [B, H, W]
        # rgb_to_grayscale
        enhanced_image_gray = rgb_to_grayscale(enhanced_image).squeeze(1)

        # 2. batch_data_samples object mask
        # object_mask: [B, H, W], object=1, =0
        object_mask = torch.zeros(B, H, W, device=device)
        all_bboxes_feat = [] # 
        
        for i, data_sample in enumerate(batch_data_samples):
            # （padding）
            # img_shape resize (H_img, W_img)
            img_shape = data_sample.metainfo.get('img_shape', (H, W))
            H_img, W_img = img_shape[:2]
            
            if not hasattr(data_sample, 'gt_instances'):
                continue
            if not hasattr(data_sample.gt_instances, 'bboxes'):
                continue
            bboxes = data_sample.gt_instances.bboxes
            if len(bboxes) == 0:
                continue
                
            for bbox in bboxes:
                if not self.training:
                    scale_factor = bbox.new_tensor(data_sample.metainfo.get('scale_factor', (1, 1))).repeat(2)
                    bbox = bbox * scale_factor
                
                # bbox img_shape 
                x1, y1, x2, y2 = bbox.detach().cpu().numpy()
                x1_feat = int(max(0, min(x1, W-1)))
                y1_feat = int(max(0, min(y1, H-1)))
                x2_feat = int(max(0, min(x2, W-1)))
                y2_feat = int(max(0, min(y2, H-1)))
                
                if i == 0: # bbox
                    all_bboxes_feat.append([x1_feat, y1_feat, x2_feat, y2_feat])
                
                # object 
                if y2_feat > y1_feat and x2_feat > x1_feat:
                    object_mask[i, y1_feat:y2_feat, x1_feat:x2_feat] = 1.0
        
        # mask
        bg_mask = valid_mask * (1.0 - object_mask)
        
        # object background ， batch 
        obj_pixels = object_mask.sum(dim=(1, 2)) # [B]
        bg_pixels = bg_mask.sum(dim=(1, 2)) # [B]

        # ， batch 
        obj_response = (enhanced_image_gray * object_mask).sum(dim=(1, 2)) / (obj_pixels + 1e-8) # [B]
        bg_response = (enhanced_image_gray * bg_mask).sum(dim=(1, 2)) / (bg_pixels + 1e-8) # [B]
        
        # （objectbackground）
        valid_samples = (obj_pixels >= 1) & (bg_pixels >= 1)
        if valid_samples.sum() < 1:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device), None
        
        # loss
        obj_response = obj_response[valid_samples] # [N_valid]
        bg_response = bg_response[valid_samples] # [N_valid]
        
        # loss loss，
        if self.local_contrast_loss_type == 'margin':
            # Margin Loss: Object > Background + margin
            loss_per_image = F.relu(self.local_contrast_loss_margin - (obj_response - bg_response))
            loss = loss_per_image.mean()
        elif self.local_contrast_loss_type == 'fg_encourage':
            obj_response = obj_response.clamp(0, 1)
            # Object （，，）
            loss = (1.0 - obj_response).mean()
        elif self.local_contrast_loss_type == 'soft_contrast':
            # Soft ： sigmoid 
            # obj_response > bg_response
            diff = obj_response - bg_response
            loss = (-torch.log(torch.sigmoid(diff) + 1e-8)).mean()
        else:
            loss = torch.tensor(0.0, device=device)
        
        return loss, obj_response, bg_response, enhanced_image_gray

    def compute_local_lightness_contrast_loss_v2(self, enhanced_image, default_enhanced_image, batch_data_samples,
                                                 valid_mask=None):
        """
         Loss
        compute_local_lightness_contrast_loss，
        
        Args:
            enhanced_image: [B, 3, H, W] - RGB 
            batch_data_samples: GT bboxes 
            
        Returns:
            loss: loss
        """
        B, C, H, W = enhanced_image.shape
        device = enhanced_image.device
        
        # vis_image [0, 1] 
        # [B, 1, H, W] -> Squeeze -> [B, H, W]
        # rgb_to_grayscale
        default_enhanced_image_gray = rgb_to_grayscale(default_enhanced_image).squeeze(1)
        enhanced_image_gray = rgb_to_grayscale(enhanced_image).squeeze(1)
        
        # 2. batch_data_samples object mask
        # object_mask: [B, H, W], object=1, =0
        object_mask = torch.zeros(B, H, W, device=device)
        all_bboxes_feat = [] # 
        
        for i, data_sample in enumerate(batch_data_samples):
            # （padding）
            # img_shape resize (H_img, W_img)
            img_shape = data_sample.metainfo.get('img_shape', (H, W))
            H_img, W_img = img_shape[:2]
            
            if not hasattr(data_sample, 'gt_instances'):
                continue
            if not hasattr(data_sample.gt_instances, 'bboxes'):
                continue
            bboxes = data_sample.gt_instances.bboxes
            if len(bboxes) == 0:
                continue
                
            # ，
            # img_shape resize (H_img, W_img)
            img_shape = data_sample.metainfo.get('img_shape', (H, W))
            H_img, W_img = img_shape[:2]
            
            for bbox in bboxes:
                if not self.training:
                    scale_factor = bbox.new_tensor(data_sample.metainfo.get('scale_factor', (1, 1))).repeat(2)
                    bbox = bbox * scale_factor
                
                # bbox img_shape 
                x1, y1, x2, y2 = bbox.detach().cpu().numpy()
                x1_feat = int(max(0, min(x1, W-1)))
                y1_feat = int(max(0, min(y1, H-1)))
                x2_feat = int(max(0, min(x2, W-1)))
                y2_feat = int(max(0, min(y2, H-1)))
                
                if i == 0: # bbox
                    all_bboxes_feat.append([x1_feat, y1_feat, x2_feat, y2_feat])
                
                # object 
                if y2_feat > y1_feat and x2_feat > x1_feat:
                    object_mask[i, y1_feat:y2_feat, x1_feat:x2_feat] = 1.0
        
        # mask
        bg_mask = valid_mask * (1.0 - object_mask)
        
        # object 
        obj_pixels = object_mask.sum(dim=(1, 2))
        bg_pixels = bg_mask.sum(dim=(1, 2))
        
        # （objectbackground）
        valid_samples = (obj_pixels >= 1) & (bg_pixels >= 1)
        if valid_samples.sum() < 1:
            return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device), None
        
        # ， batch 
        mean_obj_response_enhanced = (enhanced_image_gray * object_mask).sum(dim=(1, 2)) / (obj_pixels + 1e-8) # [B]
        mean_obj_response_default = (default_enhanced_image_gray * object_mask).sum(dim=(1, 2)) / (obj_pixels + 1e-8) # [B]
        mean_bg_response_enhanced = (enhanced_image_gray * bg_mask).sum(dim=(1, 2)) / (bg_pixels + 1e-8) # [B]
        mean_bg_response_default = (default_enhanced_image_gray * bg_mask).sum(dim=(1, 2)) / (bg_pixels + 1e-8) # [B]
        
        delta_default = (mean_obj_response_default - mean_bg_response_default)[valid_samples].abs()
        delta_enhanced = (mean_obj_response_enhanced - mean_bg_response_enhanced)[valid_samples].abs()
        
        # loss 
        if self.local_contrast_loss_type == 'margin':
            # Margin Loss: Object > Background + margin
            loss = F.relu(self.local_contrast_loss_margin - (delta_enhanced - delta_default))
            loss = loss.mean()
        elif self.local_contrast_loss_type == 'fg_encourage':
            delta_enhanced = delta_enhanced.clamp(0, 1)
            # Object （，，）
            loss = (1.0 - delta_enhanced).mean()
        elif self.local_contrast_loss_type == 'soft_contrast':
            # Soft ： sigmoid 
            # obj_response > bg_response
            diff = delta_enhanced - delta_default
            loss = (-torch.log(torch.sigmoid(diff) + 1e-8)).mean()
        else:
            loss = torch.tensor(0.0, device=device)
        
        return loss, mean_obj_response_enhanced, mean_bg_response_enhanced, enhanced_image_gray

    def compute_local_contrast_loss_row(self, local, batch_data_samples, vis_image=None, valid_mask=None):
        """
         Loss， local (CCM) object 
        
        Args:
            local: [B, 12, H, W] - pixel-wise CCM 
            batch_data_samples: GT bboxes 
            vis_image: [B, 3, H, W] - debug（）
            
        Returns:
            loss: loss
        
        Loss :
            - 'margin': margin loss, max(0, margin - (obj_response - bg_response))
            - 'bg_suppress': 
            - 'soft_contrast': soft , -log(sigmoid(obj_response - bg_response))
        """
        B, C, H, W = local.shape
        device = local.device
        
        local_rows = local.reshape(B, 3, 4, H, W)

        # （12L2）
        # [B, H, W]
        row_norms = torch.norm(local_rows, dim=2)
        local_response = row_norms.sum(dim=1)
        
        # batch_data_samples object mask
        # object_mask: [B, H, W], object=1, =0
        object_mask = torch.zeros(B, H, W, device=device)
        all_bboxes_feat = [] # 
        
        for i, data_sample in enumerate(batch_data_samples):
            # （padding）
            # img_shape resize (H_img, W_img)
            img_shape = data_sample.metainfo.get('img_shape', (H, W))
            H_img, W_img = img_shape[:2]
            
            if not hasattr(data_sample, 'gt_instances'):
                continue
            if not hasattr(data_sample.gt_instances, 'bboxes'):
                continue
            bboxes = data_sample.gt_instances.bboxes
            if len(bboxes) == 0:
                continue
                
            # ，
            # img_shape resize (H_img, W_img)
            img_shape = data_sample.metainfo.get('img_shape', (H, W))
            H_img, W_img = img_shape[:2]
            
            for bbox in bboxes:
                if not self.training:
                    scale_factor = bbox.new_tensor(data_sample.metainfo.get('scale_factor', (1, 1))).repeat(2)
                    bbox = bbox * scale_factor
                
                # bbox img_shape 
                x1, y1, x2, y2 = bbox.detach().cpu().numpy()
                x1_feat = int(max(0, min(x1, W-1)))
                y1_feat = int(max(0, min(y1, H-1)))
                x2_feat = int(max(0, min(x2, W-1)))
                y2_feat = int(max(0, min(y2, H-1)))
                
                if i == 0: # bbox
                    all_bboxes_feat.append([x1_feat, y1_feat, x2_feat, y2_feat])
                
                # object 
                if y2_feat > y1_feat and x2_feat > x1_feat:
                    object_mask[i, y1_feat:y2_feat, x1_feat:x2_feat] = 1.0
        
        # mask
        bg_mask = valid_mask * (1.0 - object_mask)
        
        # object 
        obj_pixels = object_mask.sum(dim=(1, 2))
        bg_pixels = bg_mask.sum(dim=(1, 2))
        
        # ， batch 
        obj_response = (local_response * object_mask).sum(dim=(1, 2)) / obj_pixels # [B]
        bg_response = (local_response * bg_mask).sum(dim=(1, 2)) / bg_pixels # [B]
        
        # 
        valid_samples = (obj_pixels >= 1) & (bg_pixels >= 1)
        if valid_samples.sum() < 1:
            return torch.tensor(0.0, device=device)
        
        obj_response = obj_response[valid_samples]
        bg_response = bg_response[valid_samples]
        
        # loss 
        if self.local_contrast_loss_type == 'margin':
            # Margin Loss: obj_response > bg_response + margin
            loss = F.relu(self.local_contrast_loss_margin - (obj_response - bg_response))
            loss = loss.mean()
        elif self.local_contrast_loss_type == 'bg_suppress':
            # ：， object 
            loss = bg_response.mean()
        elif self.local_contrast_loss_type == 'soft_contrast':
            # Soft ： sigmoid 
            # obj_response > bg_response
            diff = obj_response - bg_response
            loss = (-torch.log(torch.sigmoid(diff) + 1e-8)).mean()
        else:
            loss = torch.tensor(0.0, device=device)
        
        return loss


    def mat_loss(self, x_i, x_l, P):
        b, c, h, w = x_i.shape
        x_i = x_i.view(b, c, -1) # [4 4 hw]
        # 
        x_l = x_l.view(b, 3, -1) # [4, 3, hw]
        x_iT = x_i.permute(0, 2, 1) # [4, hw, 4]
        # 
        result1 = torch.bmm(x_l, x_iT) # [4, 3, 4]
        result2 = torch.bmm(x_i, x_iT) # [4, 4, 4]
        det = torch.linalg.det(result2) # 
        if torch.any(det == 0):
            raise ValueError("Has zeor determinant")
        # inverse_tensor = []
        # for i in range(result2.shape[0]):
        # if det[i] == 0:
        # # 
        # inverse_tensor.append(torch.linalg.pinv(result2[i]))
        # else:
        # # 
        # inverse_tensor.append(torch.linalg.inv(result2[i]))
        # result2 = torch.stack(inverse_tensor)
        result2 = torch.linalg.inv(result2)
        A = torch.bmm(result1, result2)
        A = A.unsqueeze(1).unsqueeze(2).repeat(1, h, w, 1, 1)

        return cosine_similarity(P, A) * 0.01

    def whittened_mat(self, metainfo, increment: List = None):
        """ 
        Args : 
            metainfo: Dictionary of parameters.
            increment: A list of increment for ccm r1 b1 (dccm, dr1, db1)
            weights: A list of weights for increments (wccm, wr1, wb1)
        Returns :
            enhanced_representation : enhanced aggregated feature representations of
            three feature maps from different scales.enhanced features in (B, 1, H, W)
        """
        ccm = metainfo['ccm']
        second = ccm[:,:,1].unsqueeze(-1) 
        ccm = torch.cat((ccm, second), dim=2)
        wb = metainfo['wb'].unsqueeze(1)
        if increment is not None:
            dccm = increment[0]
            second = dccm[:,:,1].unsqueeze(-1) 
            dccm = torch.cat((dccm, second), dim=2)
            dr1 = increment[1]
            db1 = increment[2]
            ccm += dccm
            wb[:,:,0] += dr1
            wb[:,:,2] += db1
        wb[:,:,1] *= 0.5
        wb[:,:,3] *= 0.5
        a = wb * ccm
        return a

    def train(self, mode=True):
        """Convert the model into training mode while keep normalization layer
        freezed."""
        # ：TensorBoard++accumulator，
        if mode and hasattr(self, 'metrics_accumulator'):
            self.reset_metrics_accumulator()
        super(LED_ResNet, self).train(mode)
        self._freeze_stages()
        if mode and self.norm_eval:
            for m in self.modules():
                # trick: eval have effect on BatchNorm only
                if isinstance(m, _BatchNorm):
                    m.eval()

    def test_bm3d_torch(self, img, sigma_psd):
        if not BM3D_TORCH_AVAILABLE:
            raise RuntimeError(
                'pytorch_bm3d is unavailable, cannot run test_bm3d_torch.')
        img = (img * 255).int().contiguous()
        # shape(bs, C, H, W)
        img = BM3D(two_step=True)(img, sigma_psd)
        img = (img / 255.).clip(0, 1)
        tmp_brisque = float(brisque(img, data_range=1.0, reduction='none').item())
        tmp_niqe = float(self.niqe_metric(img).item())
        img = img[0].permute(1, 2, 0).detach().cpu().numpy()
        noise_level = float(noise_estimate(img, pch_size=8)) * 255.0

        return img, noise_level, tmp_brisque, tmp_niqe
