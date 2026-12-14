# Copyright (c) OpenMMLab. All rights reserved.
import math
import warnings
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as cp
import torch.distributed as dist
from typing import List
import numpy as np
import cv2
from mmcv.cnn import Conv2d, build_activation_layer, build_norm_layer
from mmcv.cnn.bricks.drop import build_dropout
from mmcv.cnn.bricks.transformer import MultiheadAttention
from mmengine.model import BaseModule, ModuleList, Sequential
from mmengine.model.weight_init import (constant_init, normal_init,
                                        trunc_normal_init)
from matplotlib import pyplot as plt
import datetime
import os
import sys

os.environ.setdefault('MMDET_LIGHT_IMPORT', '1')

from mmseg.registry import MODELS
from ..utils import PatchEmbed, nchw_to_nlc, nlc_to_nchw

from .RAW_Adapter.input_adapter import Input_level_Adapeter
from .RAW_Adapter.model_adapter import Model_level_Adapeter, Merge_block

from mmdet.models.backbones.LED_Adapter.utils import cam_process, color_transform, default_ISP, default_ISP_binning, gamma_expansion, default_ISP_3c, cosine_similarity, apply_wb
from mmdet.models.backbones.LED_Adapter.noise_predictor import Params_Predictor, LUT3D, Color_Level_Process_v2, Matrix_Predictor_v2, \
    Matrix_Predictor_v3, Color_Level_Process_v3, Weight_Merge, Matrix_Predictor_v1_5, Level, Matrix_Predictor_v4, \
        Color_Level_Process_v4, Zero_DCE, Matrix_Predictor_v5, NILUT, YYXColor_Level_Process_gamma, \
        YYX_Matrix_Predictor_v2, YYX_Matrix_Predictor_v2_global_map
from mmdet.models.backbones.n2s_utils import Masker
from mmdet.models.backbones.loss_utils import chromaticity_loss
from mmdet.models.backbones.isp_loss_calculator import ISPEnhancementLossCalculator
from mmdet.models.backbones.isp_loss_visualizer import ISPLossVisualizer


def soft_clamp_min0(x, beta=50.0, eps=1e-6):
    return (F.softplus(beta * x)) / beta + eps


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

    return np.sqrt(max(sig_value[0], 0))


class MixFFN(BaseModule):
    """An implementation of MixFFN of Segformer.

    The differences between MixFFN & FFN:
        1. Use 1X1 Conv to replace Linear layer.
        2. Introduce 3X3 Conv to encode positional information.
    Args:
        embed_dims (int): The feature dimension. Same as
            `MultiheadAttention`. Defaults: 256.
        feedforward_channels (int): The hidden dimension of FFNs.
            Defaults: 1024.
        act_cfg (dict, optional): The activation config for FFNs.
            Default: dict(type='ReLU')
        ffn_drop (float, optional): Probability of an element to be
            zeroed in FFN. Default 0.0.
        dropout_layer (obj:`ConfigDict`): The dropout_layer used
            when adding the shortcut.
        init_cfg (obj:`mmcv.ConfigDict`): The Config for initialization.
            Default: None.
    """

    def __init__(self,
                 embed_dims,
                 feedforward_channels,
                 act_cfg=dict(type='GELU'),
                 ffn_drop=0.,
                 dropout_layer=None,
                 init_cfg=None):
        super().__init__(init_cfg)

        self.embed_dims = embed_dims
        self.feedforward_channels = feedforward_channels
        self.act_cfg = act_cfg
        self.activate = build_activation_layer(act_cfg)

        in_channels = embed_dims
        fc1 = Conv2d(
            in_channels=in_channels,
            out_channels=feedforward_channels,
            kernel_size=1,
            stride=1,
            bias=True)
        # 3x3 depth wise conv to provide positional encode information
        pe_conv = Conv2d(
            in_channels=feedforward_channels,
            out_channels=feedforward_channels,
            kernel_size=3,
            stride=1,
            padding=(3 - 1) // 2,
            bias=True,
            groups=feedforward_channels)
        fc2 = Conv2d(
            in_channels=feedforward_channels,
            out_channels=in_channels,
            kernel_size=1,
            stride=1,
            bias=True)
        drop = nn.Dropout(ffn_drop)
        layers = [fc1, pe_conv, self.activate, drop, fc2, drop]
        self.layers = Sequential(*layers)
        self.dropout_layer = build_dropout(
            dropout_layer) if dropout_layer else torch.nn.Identity()

    def forward(self, x, hw_shape, identity=None):
        out = nlc_to_nchw(x, hw_shape)
        out = self.layers(out)
        out = nchw_to_nlc(out)
        if identity is None:
            identity = x
        return identity + self.dropout_layer(out)


class EfficientMultiheadAttention(MultiheadAttention):
    """An implementation of Efficient Multi-head Attention of Segformer.

    This module is modified from MultiheadAttention which is a module from
    mmcv.cnn.bricks.transformer.
    Args:
        embed_dims (int): The embedding dimension.
        num_heads (int): Parallel attention heads.
        attn_drop (float): A Dropout layer on attn_output_weights.
            Default: 0.0.
        proj_drop (float): A Dropout layer after `nn.MultiheadAttention`.
            Default: 0.0.
        dropout_layer (obj:`ConfigDict`): The dropout_layer used
            when adding the shortcut. Default: None.
        init_cfg (obj:`mmcv.ConfigDict`): The Config for initialization.
            Default: None.
        batch_first (bool): Key, Query and Value are shape of
            (batch, n, embed_dim)
            or (n, batch, embed_dim). Default: False.
        qkv_bias (bool): enable bias for qkv if True. Default True.
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='LN').
        sr_ratio (int): The ratio of spatial reduction of Efficient Multi-head
            Attention of Segformer. Default: 1.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 attn_drop=0.,
                 proj_drop=0.,
                 dropout_layer=None,
                 init_cfg=None,
                 batch_first=True,
                 qkv_bias=False,
                 norm_cfg=dict(type='LN'),
                 sr_ratio=1):
        super().__init__(
            embed_dims,
            num_heads,
            attn_drop,
            proj_drop,
            dropout_layer=dropout_layer,
            init_cfg=init_cfg,
            batch_first=batch_first,
            bias=qkv_bias)

        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = Conv2d(
                in_channels=embed_dims,
                out_channels=embed_dims,
                kernel_size=sr_ratio,
                stride=sr_ratio)
            # The ret[0] of build_norm_layer is norm name.
            self.norm = build_norm_layer(norm_cfg, embed_dims)[1]

        # handle the BC-breaking from https://github.com/open-mmlab/mmcv/pull/1418 # noqa
        from mmseg import digit_version, mmcv_version
        if mmcv_version < digit_version('1.3.17'):
            warnings.warn('The legacy version of forward function in'
                          'EfficientMultiheadAttention is deprecated in'
                          'mmcv>=1.3.17 and will no longer support in the'
                          'future. Please upgrade your mmcv.')
            self.forward = self.legacy_forward

    def forward(self, x, hw_shape, identity=None):

        x_q = x
        if self.sr_ratio > 1:
            x_kv = nlc_to_nchw(x, hw_shape)
            x_kv = self.sr(x_kv)
            x_kv = nchw_to_nlc(x_kv)
            x_kv = self.norm(x_kv)
        else:
            x_kv = x

        if identity is None:
            identity = x_q

        # Because the dataflow('key', 'query', 'value') of
        # ``torch.nn.MultiheadAttention`` is (num_query, batch,
        # embed_dims), We should adjust the shape of dataflow from
        # batch_first (batch, num_query, embed_dims) to num_query_first
        # (num_query ,batch, embed_dims), and recover ``attn_output``
        # from num_query_first to batch_first.
        if self.batch_first:
            x_q = x_q.transpose(0, 1)
            x_kv = x_kv.transpose(0, 1)

        out = self.attn(query=x_q, key=x_kv, value=x_kv)[0]

        if self.batch_first:
            out = out.transpose(0, 1)

        return identity + self.dropout_layer(self.proj_drop(out))

    def legacy_forward(self, x, hw_shape, identity=None):
        """multi head attention forward in mmcv version < 1.3.17."""

        x_q = x
        if self.sr_ratio > 1:
            x_kv = nlc_to_nchw(x, hw_shape)
            x_kv = self.sr(x_kv)
            x_kv = nchw_to_nlc(x_kv)
            x_kv = self.norm(x_kv)
        else:
            x_kv = x

        if identity is None:
            identity = x_q

        # `need_weights=True` will let nn.MultiHeadAttention
        # `return attn_output, attn_output_weights.sum(dim=1) / num_heads`
        # The `attn_output_weights.sum(dim=1)` may cause cuda error. So, we set
        # `need_weights=False` to ignore `attn_output_weights.sum(dim=1)`.
        # This issue - `https://github.com/pytorch/pytorch/issues/37583` report
        # the error that large scale tensor sum operation may cause cuda error.
        out = self.attn(query=x_q, key=x_kv, value=x_kv, need_weights=False)[0]

        return identity + self.dropout_layer(self.proj_drop(out))


class TransformerEncoderLayer(BaseModule):
    """Implements one encoder layer in Segformer.

    Args:
        embed_dims (int): The feature dimension.
        num_heads (int): Parallel attention heads.
        feedforward_channels (int): The hidden dimension for FFNs.
        drop_rate (float): Probability of an element to be zeroed.
            after the feed forward layer. Default 0.0.
        attn_drop_rate (float): The drop out rate for attention layer.
            Default 0.0.
        drop_path_rate (float): stochastic depth rate. Default 0.0.
        qkv_bias (bool): enable bias for qkv if True.
            Default: True.
        act_cfg (dict): The activation config for FFNs.
            Default: dict(type='GELU').
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='LN').
        batch_first (bool): Key, Query and Value are shape of
            (batch, n, embed_dim)
            or (n, batch, embed_dim). Default: False.
        init_cfg (dict, optional): Initialization config dict.
            Default:None.
        sr_ratio (int): The ratio of spatial reduction of Efficient Multi-head
            Attention of Segformer. Default: 1.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save
            some memory while slowing down the training speed. Default: False.
    """

    def __init__(self,
                 embed_dims,
                 num_heads,
                 feedforward_channels,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 qkv_bias=True,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN'),
                 batch_first=True,
                 sr_ratio=1,
                 with_cp=False):
        super().__init__()

        # The ret[0] of build_norm_layer is norm name.
        self.norm1 = build_norm_layer(norm_cfg, embed_dims)[1]

        self.attn = EfficientMultiheadAttention(
            embed_dims=embed_dims,
            num_heads=num_heads,
            attn_drop=attn_drop_rate,
            proj_drop=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            batch_first=batch_first,
            qkv_bias=qkv_bias,
            norm_cfg=norm_cfg,
            sr_ratio=sr_ratio)

        # The ret[0] of build_norm_layer is norm name.
        self.norm2 = build_norm_layer(norm_cfg, embed_dims)[1]

        self.ffn = MixFFN(
            embed_dims=embed_dims,
            feedforward_channels=feedforward_channels,
            ffn_drop=drop_rate,
            dropout_layer=dict(type='DropPath', drop_prob=drop_path_rate),
            act_cfg=act_cfg)

        self.with_cp = with_cp

    def forward(self, x, hw_shape):

        def _inner_forward(x):
            x = self.attn(self.norm1(x), hw_shape, identity=x)
            x = self.ffn(self.norm2(x), hw_shape, identity=x)
            return x

        if self.with_cp and x.requires_grad:
            x = cp.checkpoint(_inner_forward, x)
        else:
            x = _inner_forward(x)
        return x


@MODELS.register_module()
class DarkISP_RAW_MixVisionTransformer(BaseModule):
    """RAW-Adapter with Segformer.

    This backbone is the implementation of `SegFormer: Simple and
    Efficient Design for Semantic Segmentation with
    Transformers <https://arxiv.org/abs/2105.15203>`_.
    Args:
        in_channels (int): Number of input channels. Default: 3.
        embed_dims (int): Embedding dimension. Default: 768.
        num_stags (int): The num of stages. Default: 4.
        num_layers (Sequence[int]): The layer number of each transformer encode
            layer. Default: [3, 4, 6, 3].
        num_heads (Sequence[int]): The attention heads of each transformer
            encode layer. Default: [1, 2, 4, 8].
        patch_sizes (Sequence[int]): The patch_size of each overlapped patch
            embedding. Default: [7, 3, 3, 3].
        strides (Sequence[int]): The stride of each overlapped patch embedding.
            Default: [4, 2, 2, 2].
        sr_ratios (Sequence[int]): The spatial reduction rate of each
            transformer encode layer. Default: [8, 4, 2, 1].
        out_indices (Sequence[int] | int): Output from which stages.
            Default: (0, 1, 2, 3).
        mlp_ratio (int): ratio of mlp hidden dim to embedding dim.
            Default: 4.
        qkv_bias (bool): Enable bias for qkv if True. Default: True.
        drop_rate (float): Probability of an element to be zeroed.
            Default 0.0
        attn_drop_rate (float): The drop out rate for attention layer.
            Default 0.0
        drop_path_rate (float): stochastic depth rate. Default 0.0
        norm_cfg (dict): Config dict for normalization layer.
            Default: dict(type='LN')
        act_cfg (dict): The activation config for FFNs.
            Default: dict(type='GELU').
        pretrained (str, optional): model pretrained path. Default: None.
        init_cfg (dict or list[dict], optional): Initialization config dict.
            Default: None.
        with_cp (bool): Use checkpoint or not. Using checkpoint will save
            some memory while slowing down the training speed. Default: False.
    """

    def __init__(self,
                 in_channels=3,
                 embed_dims=64,
                 num_stages=4,
                 num_layers=[3, 4, 6, 3],
                 num_heads=[1, 2, 4, 8],
                 patch_sizes=[7, 3, 3, 3],
                 strides=[4, 2, 2, 2],
                 sr_ratios=[8, 4, 2, 1],
                 out_indices=(0, 1, 2, 3),
                 mlp_ratio=4,
                 qkv_bias=True,
                 drop_rate=0.,
                 attn_drop_rate=0.,
                 drop_path_rate=0.,
                 w_lut=True,
                 light_mode='normal', # low & normal
                 lut_dim=32, # implicit lut network dim number
                 k_size=3, # denosing bluury kernel size
                 fea_c_s = [32, 64, 160],
                 ada_c_s = [8, 16, 32],
                 mid_c_s = [32, 48, 96],
                 merge_ratio=1.0,
                 act_cfg=dict(type='GELU'),
                 norm_cfg=dict(type='LN', eps=1e-6),
                pretrained=None,
                init_cfg=None,
                with_cp=False,
                # Dark-ISP
                ISP_version=None,
                pred_nonlinear_map_channels=3,
                continuous_gamma=True,
                enable_local_linear=True,
                enable_global_linear=True,
                enable_nonlinear=True,
                fixed_nonlinear_gamma=None,
                nonlinear_use_res_flag=False,
                group_norm_num=8,
                # Loss 
                loss_mat_start_epoch=100,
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
                 chromaticity_use_dark_weight=True, # chromaticity loss
                 # ， [0, 1]
                 normalized_linear_camera_params=False,
                 # Loss 
                 exposure_loss_weight=0.0,
                 expousre_loss_type=['L2', 'L1'], # ['L2', 'L1']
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
                 linear_local_ccm_param_tv_loss_use_edge_weight=False,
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
                # 
                metrics_print_interval=5, # ，0
                # [3] params_predictor gradient checkpointing
                use_grad_checkpoint=False,
                # edge weight calculator
                edge_weight_dilate_radius=2,
                canny_low_threshold=0.02,
                canny_high_threshold=0.05,
                isp_pretrained=None,
                concate_features=[],
                weight_func=None,
                # 
                calculate_perceptual_metrics=False,
                normal_image_root=None,
                dark_image_root=None,
                adaptive_lift_ratio=1.0,
                tone_anchor=None,
                n2s_input_masking=True,
                **kwargs
                ):
        super().__init__(init_cfg=init_cfg)

        assert not (init_cfg and pretrained), \
            'init_cfg and pretrained cannot be set at the same time'
        if isinstance(pretrained, str):
            warnings.warn('DeprecationWarning: pretrained is deprecated, '
                          'please use "init_cfg" instead')
            self.init_cfg = dict(type='Pretrained', checkpoint=pretrained)
        elif pretrained is not None:
            raise TypeError('pretrained must be a str or None')

        self.isp_pretrained = isp_pretrained
        self.embed_dims = embed_dims
        self.num_stages = num_stages
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.patch_sizes = patch_sizes
        self.strides = strides
        self.sr_ratios = sr_ratios
        self.with_cp = with_cp
        assert num_stages == len(num_layers) == len(num_heads) \
               == len(patch_sizes) == len(strides) == len(sr_ratios)

        self.out_indices = out_indices
        assert max(out_indices) < self.num_stages

        # transformer encoder
        dpr = [
            x.item()
            for x in torch.linspace(0, drop_path_rate, sum(num_layers))
        ] # stochastic num_layer decay rule

        cur = 0
        self.layers = ModuleList()
        for i, num_layer in enumerate(num_layers):
            embed_dims_i = embed_dims * num_heads[i]
            patch_embed = PatchEmbed(
                in_channels=in_channels,
                embed_dims=embed_dims_i,
                kernel_size=patch_sizes[i],
                stride=strides[i],
                padding=patch_sizes[i] // 2,
                norm_cfg=norm_cfg)
            layer = ModuleList([
                TransformerEncoderLayer(
                    embed_dims=embed_dims_i,
                    num_heads=num_heads[i],
                    feedforward_channels=mlp_ratio * embed_dims_i,
                    drop_rate=drop_rate,
                    attn_drop_rate=attn_drop_rate,
                    drop_path_rate=dpr[cur + idx],
                    qkv_bias=qkv_bias,
                    act_cfg=act_cfg,
                    norm_cfg=norm_cfg,
                    with_cp=with_cp,
                    sr_ratio=sr_ratios[i]) for idx in range(num_layer)
            ])
            in_channels = embed_dims_i
            # The ret[0] of build_norm_layer is norm name.
            norm = build_norm_layer(norm_cfg, embed_dims_i)[1]
            self.layers.append(ModuleList([patch_embed, layer, norm]))
            cur += num_layer

        self.w_lut = w_lut # with or without implicit 3D LUT
        self.pre_encoder = Input_level_Adapeter(mode = light_mode, lut_dim = lut_dim, k_size=k_size, w_lut=self.w_lut)
        
        self.model_adapter = Model_level_Adapeter(in_c=3, in_dim=ada_c_s[0], w_lut=self.w_lut)
        self.merge_1 = Merge_block(fea_c=fea_c_s[0], ada_c=ada_c_s[0], mid_c=mid_c_s[0], return_ada=True)
        self.merge_2 = Merge_block(fea_c=fea_c_s[1], ada_c=ada_c_s[1], mid_c=mid_c_s[1], return_ada=True)
        self.merge_3 = Merge_block(fea_c=fea_c_s[2], ada_c=ada_c_s[2], mid_c=mid_c_s[2], return_ada=False)
        self.merge_blocks = [self.merge_1, self.merge_2, self.merge_3]
        self.merge_ratio = merge_ratio # Feature Merge Ratio
        
        # Dark-ISP
        self.version = ISP_version
        self.skip_isp_loss = False
        self.weight_func = weight_func
        self.nonlinear_use_res_flag = nonlinear_use_res_flag
        self.enable_local_linear = enable_local_linear
        self.enable_global_linear = enable_global_linear
        self.enable_nonlinear = enable_nonlinear
        self.fixed_nonlinear_gamma = fixed_nonlinear_gamma
        if self.fixed_nonlinear_gamma is not None and self.fixed_nonlinear_gamma <= 0:
            raise ValueError(f'fixed_nonlinear_gamma must be positive, got {self.fixed_nonlinear_gamma}.')
        if self.version == 'v2':
            self.nonlinear = Color_Level_Process_v3()
        elif self.version in ['v3_n2s_ccm_global_map_v2']:
            self.params_predictor = None
            if self.enable_local_linear or self.enable_global_linear:
                self.params_predictor = YYX_Matrix_Predictor_v2_global_map(
                    attn_drop=0.1, proj_drop=0.1, head_drop=0.2,
                    group_norm_num=group_norm_num, num_elements=9,
                    use_grad_checkpoint=False,
                    enable_local_linear=self.enable_local_linear,
                    enable_global_linear=self.enable_global_linear)
            self.nonlinear = None
            if self.enable_nonlinear:
                self.nonlinear = YYXColor_Level_Process_gamma(input_channels=3+len(concate_features),
                                                              weight_func=self.weight_func,
                                                              concate_features=concate_features,
                                                              pred_map_channels=pred_nonlinear_map_channels,
                                                              continuous_gamma=continuous_gamma,
                                                              gamma_min=0.1,
                                                              gamma_max=5.0)

        # Loss calculator (shared with det framework)
        self.isp_loss_calc = ISPEnhancementLossCalculator(
            # chromaticity loss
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
            # chroma LC spatial loss
            chroma_lc_spa_loss_nonlinear_weight=chroma_lc_spa_loss_nonlinear_weight,
            chroma_lc_spa_loss_linear_local_ccm_weight=chroma_lc_spa_loss_linear_local_ccm_weight,
            chroma_lc_spa_loss_linear_glo_ccm_weight=chroma_lc_spa_loss_linear_glo_ccm_weight,
            # exposure loss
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
            # L_spa loss
            L_spa_loss_weight=L_spa_loss_weight,
            L_spa_4D_cosine_loss_linear_local_ccm_weight=L_spa_4D_cosine_loss_linear_local_ccm_weight,
            L_spa_4D_cosine_loss_linear_global_ccm_weight=L_spa_4D_cosine_loss_linear_global_ccm_weight,
            L_spa_4D_cosine_loss_nonlinear_weight=L_spa_4D_cosine_loss_nonlinear_weight,
            # L_color loss
            L_color_loss_linear_weight=L_color_loss_linear_weight,
            L_color_loss_nonlinear_weight=L_color_loss_nonlinear_weight,
            L_color_loss_type=L_color_loss_type,
            relaxed_L_color_nonlinear_weight=relaxed_L_color_nonlinear_weight,
            relaxed_L_color_nonlinear_type=relaxed_L_color_nonlinear_type,
            relaxed_L_color_nonlinear_margin=relaxed_L_color_nonlinear_margin,
            # TV losses on images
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
            # Param TV losses
            linear_param_tv_loss_weight=linear_param_tv_loss_weight,
            linear_local_ccm_param_tv_loss_weight=linear_local_ccm_param_tv_loss_weight,
            linear_local_ccm_param_tv_loss_use_edge_weight=linear_local_ccm_param_tv_loss_use_edge_weight,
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
            # Chrom TV losses
            chrom_linear_glo_ccm_tv_loss_weight=chrom_linear_glo_ccm_tv_loss_weight,
            chrom_linear_glo_ccm_tv_loss_use_edge_weight=chrom_linear_glo_ccm_tv_loss_use_edge_weight,
            chrom_nonlinear_tv_loss_weight=chrom_nonlinear_tv_loss_weight,
            chrom_nonlinear_tv_loss_use_edge_weight=chrom_nonlinear_tv_loss_use_edge_weight,
            # YCbCr TV losses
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
            # Hessian losses
            hessian_glo_ccm_weight=hessian_glo_ccm_weight,
            hessian_glo_ccm_use_edge_weight=hessian_glo_ccm_use_edge_weight,
            hessian_glo_ccm_img_magnitude_weight=hessian_glo_ccm_img_magnitude_weight,
            hessian_glo_ccm_img_magnitude_use_edge_weight=hessian_glo_ccm_img_magnitude_use_edge_weight,
            hessian_nonlinear_weight=hessian_nonlinear_weight,
            hessian_nonlinear_use_edge_weight=hessian_nonlinear_use_edge_weight,
            hessian_nonlinear_img_magnitude_weight=hessian_nonlinear_img_magnitude_weight,
            hessian_nonlinear_img_magnitude_use_edge_weight=hessian_nonlinear_img_magnitude_use_edge_weight,
            # Preservation losses
            sat_preserve_loss_weight=sat_preserve_loss_weight,
            contrast_preserve_loss_weight=contrast_preserve_loss_weight,
            saturation_loss_weight=saturation_loss_weight,
            saturation_loss_dark_weight=saturation_loss_dark_weight,
            # N2S losses
            n2s_loss_linear_weight=n2s_loss_linear_weight,
            n2s_loss_linear_glo_ccm_weight=n2s_loss_linear_glo_ccm_weight,
            n2s_loss_nonlinear_weight=n2s_loss_nonlinear_weight,
            # Range losses
            linear_range_loss_weight=linear_range_loss_weight,
            nonlinear_range_loss_weight=nonlinear_range_loss_weight,
            # Y/Cb/Cr spatial losses
            nonlinear_y_spa_loss_weight=nonlinear_y_spa_loss_weight,
            nonlinear_cb_spa_loss_weight=nonlinear_cb_spa_loss_weight,
            nonlinear_cr_spa_loss_weight=nonlinear_cr_spa_loss_weight,
            # General config
            img_type_for_loss=img_type_for_loss,
            exposure_ignore_dark_pixels_threshold=exposure_ignore_dark_pixels_threshold,
            edge_weight_dilate_radius=edge_weight_dilate_radius,
            canny_low_threshold=canny_low_threshold,
            canny_high_threshold=canny_high_threshold,
        )
        self._backbone_losses = {}
        self.calculate_perceptual_metrics = calculate_perceptual_metrics
        self._n2s_any = (
            n2s_loss_linear_weight < 0
            or n2s_loss_linear_glo_ccm_weight < 0
            or n2s_loss_nonlinear_weight < 0
        )
        self.n2s_input_masking = bool(n2s_input_masking)
        if self.n2s_input_masking and self._n2s_any:
            self.masker = Masker(
                width=3, mode='interpolate', infer_single_pass=False,
                include_mask_as_input=False)

        # rank（）
        if dist.is_available() and dist.is_initialized():
            self._rank = dist.get_rank()
        else:
            self._rank = 0
        
        _has_show_dir = '--show-dir' in sys.argv and sys.argv[sys.argv.index('--show-dir') + 1:2+sys.argv.index('--show-dir')] != []
        if _has_show_dir:
            self.calculate_perceptual_metrics = True
        # self.calculate_perceptual_metrics = False
        
        # 
        self.normal_image_root = normal_image_root
        self.dark_image_root = dark_image_root
        
        # 
        self._is_testing = False
        self.metrics_print_interval = metrics_print_interval
        self.metrics_accumulator = {
            'enhanced_psnr': [], 'enhanced_ssim': [], 'enhanced_lpips': [],
            'enhanced_niqe': [], 'enhanced_brisque': [], 'enhanced_noise_level': [],
            'linear_psnr': [], 'linear_ssim': [], 'linear_lpips': [],
            'linear_niqe': [], 'linear_brisque': [], 'linear_noise_level': [],
            'linear_local_ccm_psnr': [], 'linear_local_ccm_ssim': [], 'linear_local_ccm_lpips': [],
            'linear_local_ccm_niqe': [], 'linear_local_ccm_brisque': [], 'linear_local_ccm_noise_level': [],
            'dark_psnr': [], 'dark_ssim': [], 'dark_lpips': [],
            'dark_niqe': [], 'dark_brisque': [], 'dark_noise_level': [],
            'normal_niqe': [], 'normal_brisque': [], 'normal_noise_level': [],
        }
        
        # （）
        if self.calculate_perceptual_metrics:
            try:
                from piqa import LPIPS
                from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
                from pyiqa import create_metric
                self.psnr_metric = PeakSignalNoiseRatio(data_range=1.0).cuda()
                self.ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
                self.lpips_metric = LPIPS(network='vgg', reduction='mean').cuda()
                self.niqe_metric = create_metric('niqe', device=torch.device('cuda'))
                self.brisque_metric = create_metric('brisque', device=torch.device('cuda'))
                self.noise_estimate = noise_estimate
            except ImportError as e:
                print(f"Warning: Some metrics not available: {e}")
                self.calculate_perceptual_metrics = False

        self._register_checkpoint_compatibility_hooks()
        self._init_isp_loss_visualization()

    def _register_checkpoint_compatibility_hooks(self):
        ignored_prefixes = ('lpips_metric.', )

        def _ignore_metric_incompatible_keys(module, incompatible_keys):
            for key_list_name in ('missing_keys', 'unexpected_keys'):
                key_list = getattr(incompatible_keys, key_list_name, None)
                if key_list is None:
                    continue
                key_list[:] = [
                    key for key in key_list
                    if not any(key.startswith(prefix) for prefix in ignored_prefixes)
                ]

        self.register_load_state_dict_post_hook(_ignore_metric_incompatible_keys)

    def _init_isp_loss_visualization(self):
        from mmengine.logging import MMLogger

        logger = MMLogger.get_current_instance()
        if hasattr(logger, 'log_file') and logger.log_file is not None:
            self.log_dir = os.path.dirname(logger.log_file)
            suffix = None
        else:
            timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
            self.log_dir = 'work_dirs'
            suffix = timestamp

        dir_names = {
            'quality_metrics': 'quality_metrics_vis',
            'ycbcr': 'ycbcr_vis',
            'ranking': 'ranking_vis',
            'local_ccm_chromaticity': 'local_ccm_chromaticity_vis',
            'local_img_tv_loss': 'local_img_tv_loss_vis',
            'linear_global_y_tv_loss': 'linear_global_y_tv_loss_vis',
            'linear_global_cbcr_tv_loss': 'linear_global_cbcr_tv_loss_vis',
            'global_ccm_chromaticity': 'global_ccm_chromaticity_vis',
            'nonlinear_chromaticity': 'nonlinear_ccm_chromaticity_vis',
            'glo_ccm_param_tv_loss': 'glo_ccm_param_tv_loss_vis',
            'nonlinear_param_tv_loss': 'nonlinear_param_tv_loss_vis',
            'glo_ccm_param_hessian_loss': 'glo_ccm_param_hessian_loss_vis',
            'linear_glo_ccm_img_tv_loss': 'linear_glo_ccm_img_tv_loss_vis',
            'nonlinear_img_tv_loss': 'nonlinear_img_tv_loss_vis',
            'linear_glo_ccm_img_magnitude': 'linear_glo_ccm_img_magnitude_vis',
            'nonlinear_img_magnitude': 'nonlinear_img_magnitude_vis',
            'linear_glo_ccm_chrom_tv_loss': 'linear_glo_ccm_chrom_tv_loss_vis',
            'nonlinear_chrom_tv_loss': 'nonlinear_chrom_tv_loss_vis',
            'nonlinear_y_tv_loss': 'nonlinear_y_tv_loss_vis',
            'nonlinear_cbcr_tv_loss': 'nonlinear_cbcr_tv_loss_vis',
            'sat_preserve_loss': 'sat_preserve_loss_vis',
        }
        self._isp_vis_dir_attrs = {}
        for key, dirname in dir_names.items():
            attr_name = f'{key}_vis_dir'
            path = os.path.join(self.log_dir, dirname if suffix is None else f'{dirname}_{suffix}')
            setattr(self, attr_name, path)
            self._isp_vis_dir_attrs[key] = attr_name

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

        self.isp_loss_vis_interval = 1
        self._isp_loss_vis_step = 0
        self.isp_loss_visualizer = ISPLossVisualizer()

    def _extract_vis_sample_id(self, batch_data_samples):
        if not batch_data_samples:
            return None
        img_path = batch_data_samples[0].metainfo.get('img_path', None)
        if img_path is None:
            return None
        return os.path.splitext(os.path.basename(img_path))[0]

    def _ensure_isp_vis_dir(self, vis_name):
        dir_attr = self._isp_vis_dir_attrs.get(vis_name, None)
        if dir_attr is None:
            return None
        vis_dir = getattr(self, dir_attr, None)
        if vis_dir is None:
            return None
        os.makedirs(vis_dir, exist_ok=True)
        return vis_dir

    def _tensor_to_vis_image(self, tensor):
        if tensor is None or not torch.is_tensor(tensor):
            return None, None
        array = tensor.detach().float().cpu()
        if array.dim() == 4:
            array = array[0]
        elif array.dim() == 2:
            array = array.unsqueeze(0)
        if array.dim() != 3:
            return None, None

        if array.shape[0] == 3:
            return array.permute(1, 2, 0).clamp(0, 1).numpy(), 'rgb'

        if array.shape[0] == 1:
            return array[0].numpy(), 'heatmap'

        panels = []
        max_channels = min(array.shape[0], 4)
        for idx in range(max_channels):
            channel = array[idx].numpy()
            c_min = float(channel.min())
            c_max = float(channel.max())
            if c_max > c_min:
                channel = (channel - c_min) / (c_max - c_min)
            else:
                channel = np.zeros_like(channel)
            panels.append(channel)
        return np.concatenate(panels, axis=1), 'heatmap'

    def _save_isp_loss_visualization(self, vis_name, payload, file_stem):
        vis_dir = self._ensure_isp_vis_dir(vis_name)
        if vis_dir is None:
            return

        items = []
        for key, value in payload.items():
            if value is None:
                continue
            if torch.is_tensor(value):
                image, mode = self._tensor_to_vis_image(value)
                if image is not None:
                    items.append((key, image, mode))
            elif isinstance(value, (int, float)):
                items.append((key, value, 'scalar'))

        if not items:
            return

        ncols = min(3, len(items))
        nrows = int(math.ceil(len(items) / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
        axes = np.atleast_1d(axes).reshape(nrows, ncols)

        for ax, (title, value, mode) in zip(axes.flatten(), items):
            if mode == 'rgb':
                ax.imshow(value)
            elif mode == 'heatmap':
                ax.imshow(value, cmap='viridis')
            else:
                ax.text(0.05, 0.5, f'{float(value):.6f}', fontsize=12)
            ax.set_title(title)
            ax.axis('off')

        for ax in axes.flatten()[len(items):]:
            ax.axis('off')

        plt.tight_layout()
        plt.savefig(os.path.join(vis_dir, f'{file_stem}_{vis_name}.png'),
                    dpi=120, bbox_inches='tight')
        plt.close(fig)

    def _build_isp_loss_vis_hook(self, batch_data_samples=None):
        if self._rank != 0 or not self._is_testing:
            return None

        self._isp_loss_vis_step += 1
        interval = max(int(getattr(self, 'isp_loss_vis_interval', 50)), 1)
        if self._isp_loss_vis_step % interval != 0:
            return None

        sample_id = self._extract_vis_sample_id(batch_data_samples)
        file_stem = f'iter_{self._isp_loss_vis_step:06d}'
        if sample_id:
            file_stem = f'{file_stem}_{sample_id}'

        def _vis_hook(vis_name, **payload):
            if vis_name == 'ranking_prepare':
                if not getattr(self, 'visualize_ranking', False):
                    return None, sample_id
                return self._ensure_isp_vis_dir('ranking'), sample_id
            if not getattr(self, f'visualize_{vis_name}', False):
                return
            vis_dir = self._ensure_isp_vis_dir(vis_name)
            if vis_dir is None:
                return
            save_path = os.path.join(vis_dir, f'{file_stem}_{vis_name}.png')
            self.isp_loss_visualizer.visualize(vis_name, save_path=save_path, **payload)

        return _vis_hook

    def init_weights(self):
        """Load ISP weights first, then let init_cfg load MiT backbone weights."""
        if self.isp_pretrained is not None:
            from mmengine.logging import print_log
            import logging

            non_backbone_prefixes = ('decode_head.', 'auxiliary_head.')
            mit_prefixes = ('patch_embed', 'block', 'norm', 'layers')

            try:
                ckpt = torch.load(
                    self.isp_pretrained, map_location='cpu',
                    weights_only=False)
            except TypeError:
                ckpt = torch.load(self.isp_pretrained, map_location='cpu')
            if 'state_dict' in ckpt:
                ckpt = ckpt['state_dict']

            isp_state = OrderedDict()
            for k, v in ckpt.items():
                key = k.replace('backbone.', '', 1) if k.startswith('backbone.') else k
                if key.startswith(non_backbone_prefixes) or key.startswith(mit_prefixes):
                    continue
                isp_state[key] = v

            missing, unexpected = self.load_state_dict(isp_state, strict=False)
            loaded = len(isp_state) - len(unexpected)
            print_log(
                f'[ISP pretrained] loaded {loaded} keys from {self.isp_pretrained}',
                logger='current',
                level=logging.INFO)
            if unexpected:
                print_log(
                    f'[ISP pretrained] unexpected keys: {unexpected}',
                    logger='current',
                    level=logging.WARNING)

        if self.init_cfg is None:
            for m in self.modules():
                if isinstance(m, nn.Linear):
                    trunc_normal_init(m, std=.02, bias=0.)
                elif isinstance(m, nn.LayerNorm):
                    constant_init(m, val=1.0, bias=0.)
                elif isinstance(m, nn.Conv2d):
                    fan_out = m.kernel_size[0] * m.kernel_size[
                        1] * m.out_channels
                    fan_out //= m.groups
                    normal_init(
                        m, mean=0, std=math.sqrt(2.0 / fan_out), bias=0)
        else:
            super().init_weights()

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
        ccm = metainfo['ccm'].clone()
        second = ccm[:,:,1].unsqueeze(-1) 
        ccm = torch.cat((ccm, second), dim=2)
        wb = metainfo['wb'].clone().unsqueeze(1)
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

    def _raw_to_rgb(self, x_raw):
        """Convert 4-channel RAW Bayer to 3-channel RGB via simple demosaic."""
        return torch.stack([x_raw[:, 0], (x_raw[:, 1] + x_raw[:, 3]) / 2, x_raw[:, 2]], dim=1)
    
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
            dict: psnr, ssim, lpips, niqe, brisque，
        """
        if normal_image_root is None:
            return {'psnr': 0.0, 'ssim': 0.0, 'lpips': 0.0, 'niqe': 0.0, 'brisque': 0.0, 
                    'img_id': 'unknown', 'error': 'GT image root not specified'}
        
        # ID
        import os
        import cv2
        img_id = os.path.splitext(os.path.basename(img_path))[0]

        # （ LOD/NOD/ADE20K ）
        normal_img = self._try_load_reference_image(img_id, img_path, normal_image_root)
        if normal_img is None:
            return {'psnr': 0.0, 'ssim': 0.0, 'lpips': 0.0, 'niqe': 0.0, 'brisque': 0.0,
                    'img_id': img_id, 'error': 'GT image not found'}

        dark_img = None
        if dark_image_root:
            dark_img = self._try_load_reference_image(img_id, img_path, dark_image_root)
        if dark_img is None:
            # dark，
            dark_img = np.zeros_like(normal_img)
        
        # normal_img and dark_img are already loaded above by _try_load_reference_image
        
        # Step 1: padding（img_shape）
        if img_shape is not None:
            h_valid, w_valid = img_shape[:2]
            enhanced_img = enhanced_img[:, :h_valid, :w_valid]
            if linear_enhanced_img is not None:
                linear_enhanced_img = linear_enhanced_img[:, :h_valid, :w_valid]
            if linear_local_ccm_img is not None:
                linear_local_ccm_img = linear_local_ccm_img[:, :h_valid, :w_valid]
        
        # Step 2: GTenhanced_img
        _, h_enhanced, w_enhanced = enhanced_img.shape
        normal_img_resized = cv2.resize(normal_img, (w_enhanced, h_enhanced), interpolation=cv2.INTER_AREA)
        dark_img_resized = cv2.resize(dark_img, (w_enhanced, h_enhanced), interpolation=cv2.INTER_AREA)
        
        # tensornumpy [H, W, C]
        enhanced_clean = enhanced_img.permute(1, 2, 0).cpu().numpy()
        enhanced_clean = (enhanced_clean * 255).clip(0, 255).astype(np.uint8)
        if enhanced_clean.shape[2] != 3:
            enhanced_clean = enhanced_clean[:, :, :3]
        enhanced_metric_size = enhanced_clean.copy()
        
        # numpy
        linear_clean = None
        linear_metric_size = None
        if linear_enhanced_img is not None:
            linear_clean = linear_enhanced_img.permute(1, 2, 0).cpu().numpy()
            linear_clean = (linear_clean * 255).clip(0, 255).astype(np.uint8)
            linear_metric_size = linear_clean.copy()
        
        # linear_local_ccmnumpy
        linear_local_ccm_clean = None
        linear_local_ccm_metric_size = None
        if linear_local_ccm_img is not None:
            linear_local_ccm_clean = linear_local_ccm_img.permute(1, 2, 0).cpu().numpy()
            linear_local_ccm_clean = (linear_local_ccm_clean * 255).clip(0, 255).astype(np.uint8)
            linear_local_ccm_metric_size = linear_local_ccm_clean.copy()
        
        # ========== ==========
        # 
        gt_tensor = torch.from_numpy(normal_img_resized).float().permute(2, 0, 1).to(enhanced_img.device) / 255.0
        dark_tensor = torch.from_numpy(dark_img_resized).float().permute(2, 0, 1).to(enhanced_img.device) / 255.0

        all_imgs = {
            'enhanced': (enhanced_img, enhanced_clean, False),
            'linear': (linear_enhanced_img, linear_clean, False) if linear_enhanced_img is not None else None,
            'linear_local_ccm': (linear_local_ccm_img, linear_local_ccm_clean, False) if linear_local_ccm_img is not None else None,
            'dark': (dark_tensor, dark_img_resized, False),
            'normal': (gt_tensor, normal_img_resized, True)
        }
        
        all_metrics = {}
        for name, img_data in all_imgs.items():
            if img_data is None:
                continue
            
            tensor_img, numpy_img, is_reference = img_data
            metric_tensor = tensor_img.clamp(0.0, 1.0) \
                if tensor_img is not None else None
            
            # 
            metrics = {'psnr': 0.0, 'ssim': 0.0, 'lpips': 0.0, 'niqe': 0.0, 'brisque': 0.0, 'noise_level': 0.0}
            
            # （normal_img）
            if metric_tensor is not None and not is_reference:
                try:
                    # tensor
                    img_tensor = metric_tensor.unsqueeze(0).cuda()
                    gt_tensor_batched = gt_tensor.unsqueeze(0).cuda()
                    
                    if self.psnr_metric is not None:
                        metrics['psnr'] = float(self.psnr_metric(img_tensor, gt_tensor_batched).item())
                    if self.ssim_metric is not None:
                        metrics['ssim'] = float(self.ssim_metric(img_tensor, gt_tensor_batched).item())
                    if self.lpips_metric is not None:
                        metrics['lpips'] = float(self.lpips_metric(img_tensor, gt_tensor_batched).item())
                except Exception as e:
                    print(f"Warning: Failed to calculate reference metrics for {name}: {e}")
            
            # （NIQE, BRISQUE, Noise Level）
            try:
                if not is_reference:
                    img_for_niqe = metric_tensor.unsqueeze(0).cuda() if metric_tensor is not None else \
                                   torch.from_numpy(numpy_img).float().permute(2, 0, 1).unsqueeze(0).cuda() / 255.0
                else:
                    img_for_niqe = torch.from_numpy(numpy_img).float().permute(2, 0, 1).unsqueeze(0).cuda() / 255.0
                
                if self.niqe_metric is not None:
                    metrics['niqe'] = float(self.niqe_metric(img_for_niqe).item())
                if self.brisque_metric is not None:
                    metrics['brisque'] = float(self.brisque_metric(img_for_niqe).item())
                
                # 
                if self.noise_estimate is not None:
                    img_np = numpy_img.astype(np.float32) / 255.0
                    metrics['noise_level'] = float(self.noise_estimate(img_np, pch_size=8)) * 255.0
            except Exception as e:
                print(f"Warning: Failed to calculate no-reference metrics for {name}: {e}")
            
            all_metrics[name] = metrics

            for metric_name, value in metrics.items():
                acc_key = f'{name}_{metric_name}'
                if acc_key in self.metrics_accumulator:
                    self.metrics_accumulator[acc_key].append(value)
        
        # resize，
        enhanced_clean = cv2.resize(enhanced_clean, (dark_img.shape[1], dark_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        if linear_clean is not None:
            linear_clean = cv2.resize(linear_clean, (dark_img.shape[1], dark_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        if linear_local_ccm_clean is not None:
            linear_local_ccm_clean = cv2.resize(linear_local_ccm_clean, (dark_img.shape[1], dark_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        
        # GTresize
        dark_img = cv2.resize(dark_img_resized, (dark_img.shape[1], dark_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        normal_img = cv2.resize(normal_img_resized, (dark_img.shape[1], dark_img.shape[0]), interpolation=cv2.INTER_CUBIC)
        
        enhanced_metrics, dark_metrics, normal_metrics = all_metrics['enhanced'], all_metrics['dark'], all_metrics['normal']
        linear_metrics = all_metrics.get('linear', {})
        linear_local_ccm_metrics = all_metrics.get('linear_local_ccm', {})
        
        return {
            # Enhanced Image （）
            'psnr': enhanced_metrics['psnr'],
            'ssim': enhanced_metrics['ssim'],
            'lpips': enhanced_metrics['lpips'],
            'niqe': enhanced_metrics['niqe'],
            'brisque': enhanced_metrics['brisque'],
            'pred_enh_noise_level': enhanced_metrics['noise_level'],
            # 
            'enhanced_metrics': enhanced_metrics,
            'linear_metrics': linear_metrics,
            'linear_local_ccm_metrics': linear_local_ccm_metrics,
            'dark_metrics': dark_metrics,
            'normal_metrics': normal_metrics,
            # 
            'defaultISP_noise_level': normal_metrics['noise_level'],
            'dark_noise_level': dark_metrics['noise_level'],
            'img_id': img_id,
            'enhanced_img_metric_size': enhanced_metric_size,
            'linear_enhanced_img_metric_size': linear_metric_size,
            'linear_local_ccm_img_metric_size': linear_local_ccm_metric_size,
            'enhanced_img': enhanced_clean,
            'linear_enhanced_img': linear_clean,
            'linear_local_ccm_img': linear_local_ccm_clean,
            'normal_img': normal_img,
            'dark_img': dark_img,
        }

    def _compute_image_quality_metrics(self):
        """"""
        num_images = max((len(v) for v in self.metrics_accumulator.values()), default=0)
        if num_images == 0:
            return

        interval = self.metrics_print_interval
        if interval > 0 and (num_images == 1 or num_images % interval == 0):
            self._print_metrics_stats()

    def _print_metrics_stats(self, image_types=None, metric_types=None, stats=('mean', 'std')):
        """"""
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

        num_images = max((len(v) for v in self.metrics_accumulator.values()), default=0)
        if num_images == 0:
            return

        name_w = 20
        col_w = 10

        def _get_vals(prefix, metric):
            vals = self.metrics_accumulator.get(f'{prefix}_{metric}', [])
            return vals if vals else None

        def _fmt(value, width=col_w):
            return f'{value:{width}.4f}' if value is not None else '-'.center(width)

        header = f"{'Image Type':<{name_w}}"
        sep = '-' * name_w
        for metric_name in metric_types:
            header += f" | {metric_name.upper():^{col_w}}"
            sep += '-+-' + '-' * col_w

        msg = f"\n{'=' * len(sep)}\n[Current Image #{num_images}]\n{header}\n{sep}"
        for display_name, prefix in image_types:
            row = f"{display_name:<{name_w}}"
            for metric_name in metric_types:
                vals = _get_vals(prefix, metric_name)
                row += f" | {_fmt(vals[-1] if vals is not None else None)}"
            msg += f"\n{row}"

        stat_funcs = {'mean': np.mean, 'std': np.std, 'min': np.min, 'max': np.max}
        sub_w = col_w
        total_sub_w = sub_w * len(stats) + len(stats) - 1

        header2 = f"\n{'-' * len(sep)}\n[Accumulated Stats - {num_images} images]\n"
        header2 += f"{'Image Type':<{name_w}}"
        sub_header = ' ' * name_w
        for metric_name in metric_types:
            header2 += f" | {metric_name.upper():^{total_sub_w}}"
            sub_header += f" | {' '.join(f'{s:^{sub_w}}' for s in stats)}"

        msg += f"{header2}\n{sub_header}\n{sep}"
        for display_name, prefix in image_types:
            row = f"{display_name:<{name_w}}"
            for metric_name in metric_types:
                vals = _get_vals(prefix, metric_name)
                if vals is not None:
                    parts = ' '.join(f'{stat_funcs[s](vals):{sub_w}.4f}' for s in stats)
                else:
                    parts = ' '.join('-'.center(sub_w) for _ in stats)
                row += f" | {parts}"
            msg += f"\n{row}"

        msg += f"\n{'=' * len(sep)}"
        print(msg)
    
    @staticmethod
    def _try_load_reference_image(img_id, img_path, image_root):
        """Try to load a reference image, handling LOD/NOD/ADE20K path patterns."""
        candidates = []
        if 'LOD' in img_path:
            try:
                candidates.append(os.path.join(image_root, f'{eval(img_id)}.png'))
            except Exception:
                pass
        if 'NOD' in img_path:
            candidates.append(os.path.join(image_root, f'{img_id}.png'))
        # Generic fallback for ADE20K and other datasets
        for ext in ['.png', '.jpg', '.jpeg']:
            candidates.append(os.path.join(image_root, f'{img_id}{ext}'))
        for candidate in candidates:
            if os.path.exists(candidate):
                img = cv2.imread(candidate)
                if img is not None:
                    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return None

    def _tensor_to_numpy(self, tensor, img_shape=None):
        """Convert [C,H,W] float tensor to [H,W,3] uint8 numpy, cropping padding."""
        t = tensor.clone()
        if img_shape is not None:
            h_valid, w_valid = img_shape[:2]
            t = t[:, :h_valid, :w_valid]
        arr = t.permute(1, 2, 0).cpu().numpy()
        arr = (arr * 255).clip(0, 255).astype(np.uint8)
        if arr.shape[2] > 3:
            arr = arr[:, :, :3]
        return arr

    def _store_enhanced_images(self, batch_data_samples, info_dict,
                               linear_enhanced_image=None,
                               nonlinear_enhanced_image=None,
                               linear_local_ccm_image=None,
                               default_enhanced_image=None,
                               ):
        """batch_data_samples，，PSNR/SSIM"""
        for i, data_sample in enumerate(batch_data_samples):
            enhanced_img = nonlinear_enhanced_image[i] # [C, H, W]
            linear_img = linear_enhanced_image[i] if linear_enhanced_image is not None else None
            linear_local_ccm_img = linear_local_ccm_image[i] if linear_local_ccm_image is not None else None

            img_path = data_sample.metainfo.get('img_path', '')
            img_shape = data_sample.metainfo.get('img_shape', None)
            img_id = os.path.splitext(os.path.basename(img_path))[0]

            # ---- 1. numpy（） ----
            enh_np = self._tensor_to_numpy(enhanced_img, img_shape)
            vis_data = {
                'enhanced_img': enh_np,
                'enhanced_img_metric_size': enh_np.copy(),
            }
            h_enh, w_enh = enh_np.shape[:2]

            # ---- 2. ----
            if self.normal_image_root:
                normal_np = self._try_load_reference_image(img_id, img_path, self.normal_image_root)
                if normal_np is not None:
                    vis_data['normal_img'] = cv2.resize(normal_np, (w_enh, h_enh), interpolation=cv2.INTER_AREA)

            if self.dark_image_root:
                dark_np = self._try_load_reference_image(img_id, img_path, self.dark_image_root)
                if dark_np is not None:
                    vis_data['dark_img'] = cv2.resize(dark_np, (w_enh, h_enh), interpolation=cv2.INTER_AREA)

            # dark_img，default ISP
            if 'dark_img' not in vis_data and default_enhanced_image is not None:
                vis_data['dark_img'] = self._tensor_to_numpy(default_enhanced_image[i], img_shape)

            # linear enhanced image
            if linear_img is not None:
                linear_np = self._tensor_to_numpy(linear_img, img_shape)
                vis_data['linear_enhanced_img'] = linear_np
                vis_data['linear_enhanced_img_metric_size'] = linear_np.copy()
            if linear_local_ccm_img is not None:
                linear_local_ccm_np = self._tensor_to_numpy(
                    linear_local_ccm_img, img_shape)
                vis_data['linear_local_ccm_img'] = linear_local_ccm_np
                vis_data['linear_local_ccm_img_metric_size'] = (
                    linear_local_ccm_np.copy())

            # ---- 3. ： ----
            if self.calculate_perceptual_metrics:
                try:
                    metrics = self.calculate_psnr_ssim(
                        enhanced_img, img_path,
                        ori_shape=data_sample.metainfo.get('ori_shape'),
                        img_shape=img_shape,
                        normal_image_root=self.normal_image_root,
                        dark_image_root=self.dark_image_root,
                        linear_enhanced_img=linear_img,
                        linear_local_ccm_img=linear_local_ccm_img)
                    vis_data.update(metrics)
                    self._compute_image_quality_metrics()
                except Exception as e:
                    import traceback
                    print(f'Warning: metrics computation failed for {img_path}: {e}')
                    traceback.print_exc()

            data_sample.set_metainfo(vis_data)
            data_sample.set_metainfo({'info_dict': info_dict})

    def _store_comprehensive_analysis_data(self,
                                           batch_data_samples,
                                           input_image,
                                           nonlinear_enhanced_image,
                                           default_enhanced_image=None,
                                           linear_enhanced_image=None,
                                           default_linear_enhanced_image=None,
                                           linear_local_ccm_image=None,
                                           linear_enhanced_ccm=None,
                                           glo=None,
                                           local=None,
                                           r_list=None,
                                           vis_aux_data=None):
        """Store comprehensive analysis tensors into data samples for vis_detail."""
        if batch_data_samples is None or nonlinear_enhanced_image is None:
            return

        vis_aux_data = vis_aux_data or {}

        def _crop_hw(data_sample):
            img_shape = data_sample.metainfo.get('img_shape', None)
            if img_shape is None:
                return nonlinear_enhanced_image.shape[-2], nonlinear_enhanced_image.shape[-1]
            return img_shape[:2]

        def _slice_tensor(tensor, idx, h, w, permute_chw=True):
            if tensor is None:
                return None
            if isinstance(tensor, np.ndarray):
                if tensor.ndim == 2:
                    return tensor[:h, :w]
                if tensor.ndim == 3:
                    if permute_chw and tensor.shape[0] in [1, 3]:
                        arr = tensor[:, :h, :w]
                        return np.transpose(arr, (1, 2, 0))
                    return tensor[:h, :w]
                if tensor.ndim >= 4:
                    tensor = tensor[idx]
                else:
                    return tensor
            sliced = tensor[idx, ..., :h, :w]
            if permute_chw and sliced.ndim == 3:
                return sliced.permute(1, 2, 0).detach().cpu().numpy()
            return sliced.detach().cpu().numpy()

        for i, data_sample in enumerate(batch_data_samples):
            h, w = _crop_hw(data_sample)
            analysis_data = {'has_comprehensive_analysis': True}

            analysis_data['local_tensor'] = _slice_tensor(local, i, h, w, permute_chw=False)
            analysis_data['glo_tensor'] = _slice_tensor(glo, i, h, w, permute_chw=False)
            analysis_data['linear_enhanced_ccm'] = _slice_tensor(
                linear_enhanced_ccm, i, h, w, permute_chw=False)
            analysis_data['r_list'] = None if r_list is None else [
                r[i, :, :h, :w].detach().cpu().numpy() for r in r_list
            ]

            analysis_data['default_enhanced_image'] = _slice_tensor(
                default_enhanced_image, i, h, w)
            analysis_data['default_linear_enhanced_image'] = _slice_tensor(
                default_linear_enhanced_image, i, h, w)
            analysis_data['linear_enhanced_image'] = _slice_tensor(
                linear_enhanced_image, i, h, w)
            analysis_data['linear_local_ccm_image'] = _slice_tensor(
                linear_local_ccm_image, i, h, w)
            analysis_data['nonlinear_enhanced_image'] = _slice_tensor(
                nonlinear_enhanced_image, i, h, w)

            if linear_enhanced_image is not None and default_linear_enhanced_image is not None:
                linear_residual = linear_enhanced_image - default_linear_enhanced_image
                analysis_data['linear_residual'] = _slice_tensor(linear_residual, i, h, w)
            else:
                analysis_data['linear_residual'] = None

            nonlinear_residual = vis_aux_data.get('nonlinear_residual', None)
            if nonlinear_residual is None and default_enhanced_image is not None:
                nonlinear_residual = nonlinear_enhanced_image - default_enhanced_image
            analysis_data['nonlinear_residual'] = _slice_tensor(
                nonlinear_residual, i, h, w) if nonlinear_residual is not None else None

            gray_img = vis_aux_data.get('gray_img', None)
            analysis_data['gray_img'] = None if gray_img is None else gray_img[i, :h, :w].detach().cpu().numpy()
            analysis_data['img_type_for_loss'] = vis_aux_data.get('img_type_for_loss', None)

            for key in [
                    'default_linear_enhanced_ycbcr',
                    'default_enhanced_ycbcr',
                    'pred_linear_enhanced_ycbcr',
                    'pred_nonlinear_enhanced_ycbcr',
                    'pred_nonlinear_residual_ycbcr',
                    'loss_tv_linear_enh_xdim',
                    'loss_tv_linear_enh_ydim',
                    'loss_tv_default_linear_enh_xdim',
                    'loss_tv_default_linear_enh_ydim',
                    'loss_tv_nonlinear_y_xdim',
                    'loss_tv_nonlinear_y_ydim',
                    'loss_tv_nonlinear_enh_xdim',
                    'loss_tv_nonlinear_enh_ydim',
                    'loss_tv_default_enh_xdim',
                    'loss_tv_default_enh_ydim',
            ]:
                value = vis_aux_data.get(key, None)
                analysis_data[key] = _slice_tensor(value, i, h, w) if value is not None else None

            for key in [
                    'loss_L_spa_map',
                    'loss_contrast_preserve_nonlinear_map',
                    'loss_L_spa_4D_cosine_linear_local_ccm_map',
                    'loss_L_spa_4D_cosine_linear_global_ccm_map',
                    'loss_L_spa_4D_cosine_nonlinear_map',
                    'hessian_glo_ccm_loss_map',
                    'hessian_nonlinear_loss_map',
                    'patch_loss_map',
            ]:
                value = vis_aux_data.get(key, None)
                if value is None:
                    analysis_data[key] = None
                else:
                    arr = value[i].detach().cpu().numpy() if torch.is_tensor(value) else value
                    analysis_data[key] = np.squeeze(arr)

            for key in ['chrom_linear_map', 'chrom_nonlinear_map']:
                value = vis_aux_data.get(key, None)
                if value is None:
                    analysis_data[key] = None
                elif torch.is_tensor(value):
                    analysis_data[key] = value[i, :h, :w].detach().cpu().numpy()
                else:
                    analysis_data[key] = value[:h, :w]

            analysis_data['patch_exposure_map'] = vis_aux_data.get('patch_exposure_map', None)
            analysis_data['default_patch_exposure_map'] = vis_aux_data.get('default_patch_exposure_map', None)

            if input_image.shape[1] == 4:
                dark_rgb = torch.stack([
                    input_image[i, 0],
                    (input_image[i, 1] + input_image[i, 3]) / 2,
                    input_image[i, 2],
                ], dim=0).permute(1, 2, 0)[:h, :w].detach().cpu().numpy()
            else:
                dark_rgb = input_image[i, :, :h, :w].permute(1, 2, 0).detach().cpu().numpy()
            analysis_data['dark_rgb_model_size'] = np.clip(dark_rgb, 0, 1)

            data_sample.set_metainfo(analysis_data)

    def forward(self, x_i, cur_epoch=None, batch_data_samples=None, metainfo=None):
        self._backbone_losses = {}

        _skip = getattr(self, 'skip_isp_loss', False) and self.training
        
        # MessageHub val test： test 
        try:
            from mmengine.logging import MessageHub
            _stage = MessageHub.get_current_instance().get_info('loop_stage', default=None)
        except Exception:
            _stage = None
        self._is_testing = (_stage == 'test')
        need_isp_loss_vis = self._is_testing
        need_isp_loss_store = self.training and not _skip
        need_isp_loss_pass = need_isp_loss_store or need_isp_loss_vis
        
        # 
        default_enhanced_image = None
        default_linear_enhanced_image = None
        linear_enhanced_image = None
        nonlinear_enhanced_image = None
        linear_local_ccm_image = None
        r_list = None

        if self.version == 'v0':
            default_enhanced_image, default_linear_enhanced_image = \
                default_ISP(x_i, metainfo)
            default_enhanced_image = default_enhanced_image.detach()
            default_linear_enhanced_image = \
                default_linear_enhanced_image.detach()
            linear_enhanced_image = default_linear_enhanced_image
            nonlinear_enhanced_image = default_enhanced_image
            x = nonlinear_enhanced_image

        elif self.version == 'v2':
            if x_i.shape[1] == 4:
                x = self._raw_to_rgb(x_i)
            else:
                x = x_i
            x = x.clip(0, 1)
            default_enhanced_image = x
            x_nl, r_list, x_l_res = self.nonlinear(x)
            nonlinear_enhanced_image = x_nl
            if need_isp_loss_pass:
                vis_hook = self._build_isp_loss_vis_hook(batch_data_samples)
                isp_result = self.isp_loss_calc(
                    nonlinear_enhanced_image=x_nl,
                    default_enhanced_image=x,
                    r_list=r_list,
                    vis_hook=vis_hook,
                    return_visualization_data=self._is_testing,
                )
                if self._is_testing:
                    isp_losses, _ = isp_result
                else:
                    isp_losses = isp_result
                if need_isp_loss_store:
                    self._backbone_losses.update(isp_losses)
            x = x_nl

        elif self.version in ['v3_n2s_ccm_global_map_v2']:
            # x_i = x.clip(0, 1)
            default_enhanced_image, default_linear_enhanced_image = default_ISP(x_i, metainfo)
            default_linear_enhanced_image = default_linear_enhanced_image.detach()
            n2s_mask = None
            input_raw = x_i
            input_linear_isp_image = default_linear_enhanced_image
            if self.n2s_input_masking and self.training and self._n2s_any:
                from mmengine.logging import MessageHub
                _cur_iter = MessageHub.get_current_instance().get_info('iter') or 0
                input_raw, n2s_mask = self.masker.mask(x_i, iteration=_cur_iter)
                _, input_linear_isp_image = default_ISP(input_raw, metainfo)
                input_linear_isp_image = input_linear_isp_image.detach()

            wb_ccm_mat = None
            linear_enhanced_ccm, glo, local = None, None, None
            if self.params_predictor is not None:
                wb_ccm_mat = self.whittened_mat(metainfo)
                linear_enhanced_ccm, glo, local = self.params_predictor(
                    input_raw, wb_ccm_mat)
            B, _, H, W = x_i.shape

            linear_enhanced_image = input_linear_isp_image
            local_for_global = input_linear_isp_image

            if self.enable_local_linear and local is not None:
                zero = torch.zeros_like(wb_ccm_mat)
                linear_local_residual, _ = color_transform(
                    input_raw, zero, dmat=local)
                linear_local_ccm_image = (
                    linear_local_residual + input_linear_isp_image)
                linear_local_ccm_image = soft_clamp_min0(linear_local_ccm_image)
                linear_local_ccm_image = F.relu(linear_local_ccm_image)
                linear_enhanced_image = linear_local_ccm_image
                local_for_global = linear_local_ccm_image

            if self.enable_global_linear and glo is not None:
                glo_3x3 = glo.permute(0, 2, 3, 1).reshape(B, H, W, 3, 3)
                linear_enhanced_image = (
                    glo_3x3 @ local_for_global.permute(
                        0, 2, 3, 1).unsqueeze(-1))
                linear_enhanced_image = linear_enhanced_image.squeeze(
                    -1).permute(0, 3, 1, 2)
                linear_enhanced_image = soft_clamp_min0(linear_enhanced_image)
            linear_enhanced_image = torch.clamp(linear_enhanced_image, max=1.0)

            if self.nonlinear is not None:
                x_nl, r_list, x_l_res = self.nonlinear(
                    linear_enhanced_image,
                    use_res_flag=self.nonlinear_use_res_flag)
                nonlinear_enhanced_image = x_nl
            elif self.fixed_nonlinear_gamma is not None:
                nonlinear_enhanced_image = gamma_expansion(
                    linear_enhanced_image, self.fixed_nonlinear_gamma)
                x_l_res = nonlinear_enhanced_image - linear_enhanced_image
            else:
                nonlinear_enhanced_image = linear_enhanced_image
                x_l_res = None
            x = nonlinear_enhanced_image

        else:
            if x_i.shape[1] == 4:
                x_nl = self._raw_to_rgb(x_i)
            else:
                x_nl = x_i
            x_nl = x_nl.clip(0, 1)
            nonlinear_enhanced_image = x_nl
            x = x_nl

        if need_isp_loss_pass and self.version in ['v3_n2s_ccm_global_map_v2']:
            vis_hook = self._build_isp_loss_vis_hook(batch_data_samples)
            isp_kwargs = dict(
                nonlinear_enhanced_image=nonlinear_enhanced_image,
                default_enhanced_image=default_enhanced_image,
                r_list=r_list,
                batch_data_samples=batch_data_samples,
                vis_hook=vis_hook,
            )
            isp_kwargs.update(
                n2s_mask=n2s_mask if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                linear_enhanced_image=linear_enhanced_image,
                default_linear_enhanced_image=default_linear_enhanced_image,
                linear_local_ccm_image=linear_local_ccm_image,
                glo=glo,
                local=local,
                linear_enhanced_ccm=linear_enhanced_ccm,
            )
            isp_kwargs['return_visualization_data'] = self._is_testing
            isp_result = self.isp_loss_calc(**isp_kwargs)
            if self._is_testing:
                isp_losses, isp_vis_data = isp_result
            else:
                isp_losses = isp_result
                isp_vis_data = None
            if need_isp_loss_store:
                self._backbone_losses.update(isp_losses)
        else:
            isp_vis_data = None
        
        # batch_data_samples，
        if batch_data_samples is not None and self._is_testing:
            info_dict = {}
            self._store_enhanced_images(batch_data_samples, info_dict,
                                        linear_enhanced_image=linear_enhanced_image if self.version in ['v0', 'v3_n2s_ccm_global_map_v2'] else None,
                                        nonlinear_enhanced_image=nonlinear_enhanced_image,
                                        linear_local_ccm_image=linear_local_ccm_image if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                                        default_enhanced_image=default_enhanced_image)
            self._store_comprehensive_analysis_data(
                batch_data_samples=batch_data_samples,
                input_image=x_i,
                nonlinear_enhanced_image=nonlinear_enhanced_image,
                default_enhanced_image=default_enhanced_image,
                linear_enhanced_image=linear_enhanced_image if self.version in ['v0', 'v3_n2s_ccm_global_map_v2'] else None,
                default_linear_enhanced_image=default_linear_enhanced_image if self.version in ['v0', 'v3_n2s_ccm_global_map_v2'] else None,
                linear_local_ccm_image=linear_local_ccm_image if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                linear_enhanced_ccm=linear_enhanced_ccm if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                glo=glo if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                local=local if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                r_list=r_list,
                vis_aux_data=isp_vis_data)

        # # ============= =============
        if self.training:
            vis_scale_factor = 10
            save_interval = 50 # 50
            if not hasattr(self, '_train_vis_cnt'):
                self._train_vis_cnt = 0
                # mmengineMMLoggerlog_dir，timestamp
                from mmengine.logging import MMLogger
                logger = MMLogger.get_current_instance()
                if hasattr(logger, 'log_file') and logger.log_file is not None:
                    # log_file: work_dirs/xxx/timestamp/xxx.log
                    # timestamp
                    log_dir = os.path.dirname(logger.log_file)
                    self._train_vis_dir = os.path.join(log_dir, 'training_vis')
                else:
                    # logger，
                    timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                    self._train_vis_dir = f'work_dirs/training_vis_{timestamp}'
                os.makedirs(self._train_vis_dir, exist_ok=True)
            self._train_vis_cnt += 1
            if self._train_vis_cnt % save_interval == 0:
                fig = plt.figure(figsize=(12, 12))
                title=""
                for k, v in self._backbone_losses.items():
                    title += f"{k}: {v.mean().item():.4f}\n"
                fig.suptitle(title, fontsize=12, y=0.995)
                gs = fig.add_gridspec(5, 2)
                ax = fig.add_subplot(gs[0, 0])
                ax.imshow(default_linear_enhanced_image[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1))
                ax.set_title('Default Linear Enhanced')
                ax.axis('off')
                ax = fig.add_subplot(gs[0, 1])
                ax.imshow(default_enhanced_image[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1))
                ax.set_title('Default Enhanced')
                ax.axis('off')
                if linear_local_ccm_image is not None:
                    ax = fig.add_subplot(gs[1, 0])
                    ax.imshow(linear_local_ccm_image[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1))
                    ax.set_title(f'Linear Enhanced local ccm')
                    ax.axis('off')
                    
                    ax = fig.add_subplot(gs[2, 0])
                    ax.imshow((vis_scale_factor*10 * abs(linear_local_ccm_image - default_linear_enhanced_image)[0].permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
                    ax.set_title(f'{vis_scale_factor*10} * abs(Linear Local ccm Enhanced - Default Linear Enhanced)')
                    ax.axis('off')
                    
                else:
                    ax = fig.add_subplot(gs[1, 0])
                    if 'linear_local_residual' in locals():
                        ax.imshow((vis_scale_factor * linear_local_residual[0].permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
                        ax.set_title(f'{vis_scale_factor} * Linear Enhanced Residual')
                    ax.axis('off')
                    
                    ax = fig.add_subplot(gs[2, 0])
                    if 'x_l_res' in locals() and x_l_res is not None:
                        ax.imshow((vis_scale_factor * x_l_res[0].permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
                        ax.set_title(f'{vis_scale_factor} * Nonlinear Enhanced Residual')
                    ax.axis('off')
                    
                ax = fig.add_subplot(gs[1, 1])
                ax.imshow(linear_enhanced_image[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1))
                ax.set_title('Linear Enhanced')
                ax.axis('off')

                ax = fig.add_subplot(gs[2, 1])
                ax.imshow(nonlinear_enhanced_image[0].permute(1, 2, 0).detach().cpu().numpy().clip(0, 1))
                ax.set_title('Nonlinear Enhanced')
                ax.axis('off')
                if linear_local_ccm_image is not None:
                    ax = fig.add_subplot(gs[3, 0])
                    ax.imshow((linear_local_ccm_image[0] ** (1/5.2)).permute(1, 2, 0).detach().cpu().numpy().clip(0, 1))
                    ax.set_title(f'(Linear Enhanced local ccm) ** (1/5.2)')
                    ax.axis('off')
                    
                    ax = fig.add_subplot(gs[3, 1])
                    ax.imshow((vis_scale_factor*10 * (default_linear_enhanced_image - linear_enhanced_image)[0].permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
                    ax.set_title(f'{vis_scale_factor*10} * (Default Linear Enhanced - Linear Enhanced)')
                    ax.axis('off')
                    
                    ax = fig.add_subplot(gs[4, 0])
                    ax.imshow((linear_enhanced_image[0] ** (1/5.2)).permute(1, 2, 0).detach().cpu().numpy().clip(0, 1))
                    ax.set_title(f'(Linear Enhanced) ** (1/5.2)')
                    ax.axis('off')
                else:
                    if default_linear_enhanced_image is not None and linear_enhanced_image is not None:
                        ax = fig.add_subplot(gs[3, 0])
                        ax.imshow((vis_scale_factor*10 * (default_linear_enhanced_image - linear_enhanced_image)[0].permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
                        ax.set_title(f'{vis_scale_factor*10} * (Default Linear Enhanced - Linear Enhanced)')
                        ax.axis('off')
                    
                    if default_enhanced_image is not None and nonlinear_enhanced_image is not None:
                        ax = fig.add_subplot(gs[3, 1])
                        ax.imshow((vis_scale_factor * (nonlinear_enhanced_image - default_enhanced_image)[0].permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
                        ax.set_title(f'{vis_scale_factor} * (Nonlinear Enhanced - Default Enhanced)')
                        ax.axis('off')
                    
                    if linear_enhanced_image is not None and default_linear_enhanced_image is not None:
                        ax = fig.add_subplot(gs[4, 0])
                        ax.imshow((vis_scale_factor*10 * (linear_enhanced_image - default_linear_enhanced_image)[0].permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
                        ax.set_title(f'{vis_scale_factor*10} * (Linear Enhanced - Default Linear Enhanced)')
                        ax.axis('off')
                    
                if default_enhanced_image is not None and nonlinear_enhanced_image is not None:
                    ax = fig.add_subplot(gs[4, 1])
                    ax.imshow((vis_scale_factor * (default_enhanced_image - nonlinear_enhanced_image)[0].permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
                    ax.set_title(f'{vis_scale_factor} * (Default Enhanced - Nonlinear Enhanced)')
                    ax.axis('off')

                plt.tight_layout()
                plt.savefig(f'{self._train_vis_dir}/iter_{self._train_vis_cnt:06d}_rank_{self._rank}.png', dpi=100, bbox_inches='tight')
                plt.close(fig)
                # print(f"save iter_{self._train_vis_cnt:06d}_rank_{self._rank}.png")

        outs = []
        x = self.pre_encoder(x)

        if self.w_lut:
            ada = self.model_adapter([x[0], x[1], x[2], x[3]])
        else:
            ada = self.model_adapter([x[0], x[1], x[2]])

        x = x[-1]

        for i, layer in enumerate(self.layers):
            x, hw_shape = layer[0](x)
            for block in layer[1]:
                x = block(x, hw_shape)
            x = layer[2](x)
            x = nlc_to_nchw(x, hw_shape)

            if i in self.out_indices:
                outs.append(x)

            if i <= 2:
                x, ada = self.merge_blocks[i](x, ada, ratio=self.merge_ratio)

        return outs
