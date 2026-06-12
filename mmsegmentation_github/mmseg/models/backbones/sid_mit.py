# Copyright (c) OpenMMLab. All rights reserved.
import warnings
import os.path as osp
from copy import deepcopy
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.registry import MODELS
from .mit import MixVisionTransformer


class _SIDEncoder(nn.Module):
    def __init__(self, inchannels=4, channels=32):
        super().__init__()
        self.conv1_1 = nn.Conv2d(inchannels, channels, 3, 1, 1)
        self.conv1_2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.pool1 = nn.MaxPool2d(kernel_size=2)
        self.conv2_1 = nn.Conv2d(channels, channels * 2, 3, 1, 1)
        self.conv2_2 = nn.Conv2d(channels * 2, channels * 2, 3, 1, 1)
        self.conv3_1 = nn.Conv2d(channels * 2, channels * 4, 3, 1, 1)
        self.conv3_2 = nn.Conv2d(channels * 4, channels * 4, 3, 1, 1)
        self.conv4_1 = nn.Conv2d(channels * 4, channels * 8, 3, 1, 1)
        self.conv4_2 = nn.Conv2d(channels * 8, channels * 8, 3, 1, 1)
        self.conv5_1 = nn.Conv2d(channels * 8, channels * 16, 3, 1, 1)

    @staticmethod
    def lrelu(x):
        return torch.maximum(0.2 * x, x)

    def forward(self, x):
        conv1 = self.lrelu(self.conv1_1(x))
        conv1 = self.lrelu(self.conv1_2(conv1))
        pool1 = self.pool1(conv1)

        conv2 = self.lrelu(self.conv2_1(pool1))
        conv2 = self.lrelu(self.conv2_2(conv2))
        pool2 = self.pool1(conv2)

        conv3 = self.lrelu(self.conv3_1(pool2))
        conv3 = self.lrelu(self.conv3_2(conv3))
        pool3 = self.pool1(conv3)

        conv4 = self.lrelu(self.conv4_1(pool3))
        conv4 = self.lrelu(self.conv4_2(conv4))
        pool4 = self.pool1(conv4)

        conv5 = self.lrelu(self.conv5_1(pool4))
        return conv5, conv4, conv3, conv2, conv1


class _SIDDecoder(nn.Module):
    def __init__(self, outchannels=3, channels=32):
        super().__init__()
        self.conv5_2 = nn.Conv2d(channels * 16, channels * 16, 3, 1, 1)
        self.upv6 = nn.ConvTranspose2d(channels * 16, channels * 8, 2, 2)
        self.conv6_1 = nn.Conv2d(channels * 16, channels * 8, 3, 1, 1)
        self.conv6_2 = nn.Conv2d(channels * 8, channels * 8, 3, 1, 1)
        self.upv7 = nn.ConvTranspose2d(channels * 8, channels * 4, 2, 2)
        self.conv7_1 = nn.Conv2d(channels * 8, channels * 4, 3, 1, 1)
        self.conv7_2 = nn.Conv2d(channels * 4, channels * 4, 3, 1, 1)
        self.upv8 = nn.ConvTranspose2d(channels * 4, channels * 2, 2, 2)
        self.conv8_1 = nn.Conv2d(channels * 4, channels * 2, 3, 1, 1)
        self.conv8_2 = nn.Conv2d(channels * 2, channels * 2, 3, 1, 1)
        self.upv9 = nn.ConvTranspose2d(channels * 2, channels, 2, 2)
        self.conv9_1 = nn.Conv2d(channels * 2, channels, 3, 1, 1)
        self.conv9_2 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv10_1 = nn.Conv2d(channels, outchannels, 1, 1)

    @staticmethod
    def lrelu(x):
        return torch.maximum(0.2 * x, x)

    def forward(self, conv5, conv4, conv3, conv2, conv1):
        conv5 = self.lrelu(self.conv5_2(conv5))
        up6 = torch.cat([self.upv6(conv5), conv4], 1)
        conv6 = self.lrelu(self.conv6_1(up6))
        conv6 = self.lrelu(self.conv6_2(conv6))
        up7 = torch.cat([self.upv7(conv6), conv3], 1)
        conv7 = self.lrelu(self.conv7_1(up7))
        conv7 = self.lrelu(self.conv7_2(conv7))
        up8 = torch.cat([self.upv8(conv7), conv2], 1)
        conv8 = self.lrelu(self.conv8_1(up8))
        conv8 = self.lrelu(self.conv8_2(conv8))
        up9 = torch.cat([self.upv9(conv8), conv1], 1)
        conv9 = self.lrelu(self.conv9_1(up9))
        conv9 = self.lrelu(self.conv9_2(conv9))
        return self.conv10_1(conv9)


class _SIDUNet(nn.Module):
    def __init__(self, inchannels=4, outchannels=3, channels=32):
        super().__init__()
        self.encoder = _SIDEncoder(inchannels=inchannels, channels=channels)
        self.decoder = _SIDDecoder(outchannels=outchannels, channels=channels)
        self.conv_s = nn.Conv2d(channels, outchannels, 1, 1)
        self.crop_indices = None

    def _check_and_padding(self, x):
        _, _, h, w = x.size()
        stride = 2 ** (5 - 1)
        dh = -h % stride
        dw = -w % stride
        top_pad = dh // 2
        bottom_pad = dh - top_pad
        left_pad = dw // 2
        right_pad = dw - left_pad
        self.crop_indices = (left_pad, w + left_pad, top_pad, h + top_pad)
        return F.pad(
            x, (left_pad, right_pad, top_pad, bottom_pad), mode='reflect')

    def _check_and_crop(self, x):
        left, right, top, bottom = self.crop_indices
        return x[:, :, top:bottom, left:right]

    def forward(self, x):
        x = self._check_and_padding(x)
        conv5, conv4, conv3, conv2, conv1 = self.encoder(x)
        out = self.decoder(conv5, conv4, conv3, conv2, conv1)
        return self._check_and_crop(out).clip(0, 1)


@MODELS.register_module()
class SIDMixVisionTransformer(MixVisionTransformer):
    """Online SID enhancement followed by a SegFormer MiT backbone.

    The input to this backbone must be RAW-like low-light data. The SID U-Net
    converts it to a 3-channel enhanced image, which is both passed to MiT and
    stored in ``SegDataSample.metainfo`` for visualization.
    """

    supports_batch_data_samples = True

    def __init__(self,
                 in_channels=4,
                 sid_pretrained: Optional[str] = None,
                 sid_channels: int = 32,
                 freeze_sid: bool = True,
                 **kwargs):
        self.sid_in_channels = in_channels
        self.sid_pretrained = sid_pretrained
        self.freeze_sid = freeze_sid
        super().__init__(in_channels=3, **kwargs)
        self.sid_enhancer = _SIDUNet(
            inchannels=in_channels, outchannels=3, channels=sid_channels)
        if sid_pretrained is not None:
            self._load_sid_checkpoint(sid_pretrained)
        if freeze_sid:
            self.sid_enhancer.eval()
            for param in self.sid_enhancer.parameters():
                param.requires_grad = False

    def _load_sid_checkpoint(self, path):
        if not osp.exists(path):
            repo_root = osp.abspath(osp.join(osp.dirname(__file__),
                                            '../../../..'))
            root_relative_path = osp.join(repo_root, path)
            if osp.exists(root_relative_path):
                path = root_relative_path
        checkpoint = torch.load(path, map_location='cpu')
        if isinstance(checkpoint, dict):
            for key in ('model', 'state_dict', 'params_deploy', 'params'):
                if key in checkpoint:
                    checkpoint = checkpoint[key]
                    break
        state_dict = {}
        own_state = self.sid_enhancer.state_dict()
        for key, value in deepcopy(checkpoint).items():
            if key.startswith('module.'):
                key = key[7:]
            if key in own_state and own_state[key].shape == value.shape:
                state_dict[key] = value
        missing, unexpected = self.sid_enhancer.load_state_dict(
            state_dict, strict=False)
        missing = [key for key in missing if not key.startswith('conv_s.')]
        if missing:
            warnings.warn(
                f'SID checkpoint loaded with {len(missing)} missing keys.')
        if unexpected:
            warnings.warn(
                f'SID checkpoint loaded with {len(unexpected)} unexpected keys.')

    @staticmethod
    def _tensor_to_vis_uint8(tensor, data_sample=None):
        if tensor is None or tensor.dim() != 3:
            return None
        if data_sample is not None:
            img_shape = data_sample.metainfo.get('img_shape', tensor.shape[-2:])
            h, w = int(img_shape[0]), int(img_shape[1])
        else:
            h, w = tensor.shape[-2:]
        h = min(h, tensor.shape[-2])
        w = min(w, tensor.shape[-1])
        tensor = tensor[:3, :h, :w].detach().float().clamp(0, 1)
        img = tensor.permute(1, 2, 0).cpu().numpy()
        return (img * 255).round().astype(np.uint8)

    def _store_enhanced_images(self, enhanced_tensor, batch_data_samples=None):
        if batch_data_samples is None or enhanced_tensor is None:
            return
        for i, data_sample in enumerate(batch_data_samples):
            enhanced_img = self._tensor_to_vis_uint8(
                enhanced_tensor[i], data_sample)
            if enhanced_img is not None:
                data_sample.set_metainfo({
                    'enhanced_img': enhanced_img,
                    'enhanced_img_metric_size': enhanced_img.copy(),
                })

    def _enhance(self, x, batch_data_samples=None):
        if x.size(1) != self.sid_in_channels:
            raise ValueError(
                'SIDMixVisionTransformer expects '
                f'{self.sid_in_channels}-channel RAW input, but got '
                f'{x.size(1)} channels.')
        if self.freeze_sid:
            self.sid_enhancer.eval()
        enhanced = self.sid_enhancer(x)
        self._store_enhanced_images(enhanced, batch_data_samples)
        return enhanced

    def _forward_enhance_only(self, x, batch_data_samples=None, metainfo=None):
        return self._enhance(x, batch_data_samples=batch_data_samples)

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        own_state = self.state_dict()
        for key in list(state_dict.keys()):
            if not key.startswith(prefix):
                continue
            local_key = key[len(prefix):]
            if local_key in own_state and own_state[
                    local_key].shape != state_dict[key].shape:
                warnings.warn(
                    f'Skip loading {key}: checkpoint shape '
                    f'{tuple(state_dict[key].shape)} does not match model '
                    f'shape {tuple(own_state[local_key].shape)}.')
                state_dict.pop(key)
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys,
            unexpected_keys, error_msgs)

    def forward(self, x, batch_data_samples=None, **kwargs):
        enhanced = self._enhance(x, batch_data_samples=batch_data_samples)
        return super().forward(enhanced)
