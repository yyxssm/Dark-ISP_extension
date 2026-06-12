# Copyright (c) OpenMMLab. All rights reserved.
import importlib
import os
import os.path as osp
import sys
import warnings
from typing import Optional, Sequence

import cv2
import numpy as np
import torch

from mmseg.registry import MODELS
from .mit import MixVisionTransformer


@MODELS.register_module()
class PrecomputedISPMixVisionTransformer(MixVisionTransformer):
    """Use precomputed or online ISP RGB before the SegFormer MiT backbone.

    The original RAW-Adapter comparison configs use offline ISP image
    branches. This module can either map the RAW npz path to a precomputed RGB
    image path, or run a deterministic online RAW-to-RGB ISP. RGB-style
    configs can enable ``simulate_rgb_file_io`` to round the online ISP output
    to uint8 and dequantize it before model normalization, matching the numeric
    effect of saving an RGB image and reading it back.
    """

    supports_batch_data_samples = True

    def __init__(self,
                 in_channels: int = 3,
                 method_name: str = 'precomputed_isp',
                 path_replacements: Optional[Sequence[Sequence[str]]] = None,
                 image_suffixes: Sequence[str] = ('.png', '.jpg', '.jpeg'),
                 image_mean: Sequence[float] = (123.675, 116.28, 103.53),
                 image_std: Sequence[float] = (58.395, 57.12, 57.375),
                 online_mode: Optional[str] = None,
                 prefer_precomputed: bool = True,
                 strict_precomputed: bool = False,
                 simulate_rgb_file_io: bool = False,
                 official_invisp_ckpt: Optional[str] = None,
                 official_invisp_repo: Optional[str] = None,
                 **kwargs):
        self.source_in_channels = in_channels
        self.method_name = method_name
        self.path_replacements = [
            tuple(item) for item in (path_replacements or [])
            if len(item) == 2
        ]
        self.image_suffixes = tuple(image_suffixes)
        self.image_mean = tuple(float(v) for v in image_mean)
        self.image_std = tuple(float(v) for v in image_std)
        self.online_mode = self._normalize_online_mode(
            online_mode or self._infer_online_mode(method_name))
        self.prefer_precomputed = prefer_precomputed
        self.strict_precomputed = strict_precomputed
        self.simulate_rgb_file_io = simulate_rgb_file_io
        self.official_invisp_ckpt = official_invisp_ckpt
        self.official_invisp_repo = official_invisp_repo
        self._official_invisp_net = None
        self._official_invisp_failed = False
        self._warned_missing_external = False
        self._warned_online_invisp = False
        super().__init__(in_channels=3, **kwargs)

    @staticmethod
    def _raw_to_rgb(raw: torch.Tensor) -> torch.Tensor:
        if raw.size(1) < 4:
            raise ValueError(
                'RAW fallback expects at least 4 channels, but got '
                f'{raw.size(1)}.')
        return torch.stack(
            [raw[:, 0], (raw[:, 1] + raw[:, 3]) * 0.5, raw[:, 2]], dim=1)

    @staticmethod
    def _infer_online_mode(method_name: str) -> Optional[str]:
        name = (method_name or '').lower()
        if 'eccv16' in name:
            return 'eccv16'
        if 'inverse' in name or 'invisp' in name:
            return 'inverse_isp'
        return None

    @staticmethod
    def _normalize_online_mode(mode: Optional[str]) -> Optional[str]:
        if mode is None:
            return None
        mode = mode.lower()
        aliases = {
            'eccv16_isp': 'eccv16',
            'eccv16': 'eccv16',
            'inverseisp': 'inverse_isp',
            'inverse_isp': 'inverse_isp',
            'cvpr21_inverse_isp': 'inverse_isp',
            'default': 'default',
            'default_isp': 'default',
        }
        if mode not in aliases:
            raise ValueError(f'Unknown online ISP mode: {mode}')
        return aliases[mode]

    @staticmethod
    def _smoothstep(x: torch.Tensor) -> torch.Tensor:
        x = x.clamp(0, 1)
        return x * x * (3.0 - 2.0 * x)

    @staticmethod
    def _gamma_compression(x: torch.Tensor, gamma: float = 2.2) -> torch.Tensor:
        return torch.clamp(x, min=1e-8).pow(1.0 / gamma).clamp(0, 1)

    @staticmethod
    def _to_batched_tensor(value, x: torch.Tensor, shape, default):
        if value is None:
            tensor = x.new_tensor(default)
        else:
            tensor = torch.as_tensor(value, device=x.device, dtype=x.dtype)
        tensor = tensor.reshape(shape)
        return tensor

    def _batch_raw_metainfo(self, x, batch_data_samples=None):
        batch_size = x.size(0)
        wbs = []
        ccms = []
        for i in range(batch_size):
            meta = {}
            if batch_data_samples is not None and i < len(batch_data_samples):
                meta = batch_data_samples[i].metainfo
            wbs.append(
                self._to_batched_tensor(
                    meta.get('wb', None), x, (4,), [1.0, 1.0, 1.0, 1.0]))
            ccms.append(
                self._to_batched_tensor(
                    meta.get('ccm', None), x, (3, 3),
                    [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
                     [0.0, 0.0, 1.0]]))
        return torch.stack(wbs, dim=0), torch.stack(ccms, dim=0)

    @staticmethod
    def _apply_wb_ccm_half(raw: torch.Tensor, wb: torch.Tensor,
                           ccm: torch.Tensor) -> torch.Tensor:
        raw = (raw * wb.view(raw.size(0), 4, 1, 1)).clamp(0, 1)
        rgb = torch.stack(
            [raw[:, 0], (raw[:, 1] + raw[:, 3]) * 0.5, raw[:, 2]], dim=1)
        rgb_hwc = rgb.permute(0, 2, 3, 1)
        rgb_hwc = torch.sum(rgb_hwc[:, :, :, None, :] *
                            ccm[:, None, None, :, :],
                            dim=-1)
        return rgb_hwc.permute(0, 3, 1, 2).clamp(0, 1)

    @staticmethod
    def _project_root() -> str:
        return osp.abspath(osp.join(osp.dirname(__file__), '../../../..'))

    @classmethod
    def _resolve_local_path(cls, path: Optional[str]) -> Optional[str]:
        if path is None:
            return None
        candidates = [
            path,
            osp.abspath(path),
            osp.join(os.getcwd(), path),
            osp.join(cls._project_root(), path),
        ]
        for candidate in candidates:
            candidate = osp.abspath(candidate)
            if osp.exists(candidate):
                return candidate
        return None

    def _load_official_invisp(self):
        if self._official_invisp_net is not None:
            return self._official_invisp_net
        if self._official_invisp_failed or self.official_invisp_ckpt is None:
            return None

        ckpt_path = self._resolve_local_path(self.official_invisp_ckpt)
        repo_path = self._resolve_local_path(self.official_invisp_repo)
        if repo_path is None and ckpt_path is not None:
            repo_path = osp.abspath(osp.join(osp.dirname(ckpt_path), '..'))
        if ckpt_path is None or repo_path is None:
            warnings.warn(
                f'Official InvISP checkpoint/repo not found: '
                f'{self.official_invisp_ckpt!r}. Falling back to the online '
                'inverse unprocess approximation.')
            self._official_invisp_failed = True
            return None

        try:
            if repo_path not in sys.path:
                sys.path.insert(0, repo_path)
            module = importlib.import_module('model.model')
            net = module.InvISPNet(channel_in=3, channel_out=3, block_num=8)
            state_dict = torch.load(ckpt_path, map_location='cpu')
            net.load_state_dict(state_dict, strict=False)
            net.eval()
            for param in net.parameters():
                param.requires_grad_(False)
            self._official_invisp_net = net
            print(f'[InvISP] Loaded official checkpoint: {ckpt_path}')
            return self._official_invisp_net
        except Exception as exc:
            warnings.warn(
                f'Failed to load official InvISP checkpoint '
                f'{ckpt_path}: {exc}. Falling back to the online inverse '
                'unprocess approximation.')
            self._official_invisp_failed = True
            return None

    def _official_invisp_rgb(self, raw: torch.Tensor) -> Optional[torch.Tensor]:
        net = self._load_official_invisp()
        if net is None:
            return None
        raw_rgb = self._raw_to_rgb(raw).clamp(0, 1)
        net = net.to(device=raw_rgb.device)
        with torch.no_grad():
            return net(raw_rgb.float()).clamp(0, 1).to(dtype=raw.dtype)

    def _online_isp_rgb(self, x, batch_data_samples=None):
        if x.size(1) < 4:
            raise ValueError(
                f'Online ISP expects 4-channel RAW input, got {x.size(1)}.')

        raw = x[:, :4].float().clamp(0, 1)
        if self.online_mode == 'inverse_isp':
            official_rgb = self._official_invisp_rgb(raw)
            if official_rgb is not None:
                return official_rgb
            wb, ccm = self._batch_raw_metainfo(raw, batch_data_samples)
            linear_rgb = self._apply_wb_ccm_half(raw, wb, ccm)
            if not self._warned_online_invisp:
                warnings.warn(
                    'cvpr21_inverse_isp is running as an online inverse of '
                    'the local unprocess pipeline. This does not reproduce '
                    'the official CVPR21 InvISP network without its model '
                    'source and weights.')
                self._warned_online_invisp = True
            rgb = self._smoothstep(self._gamma_compression(linear_rgb))
        elif self.online_mode == 'eccv16':
            wb, ccm = self._batch_raw_metainfo(raw, batch_data_samples)
            linear_rgb = self._apply_wb_ccm_half(raw, wb, ccm)
            rgb = self._gamma_compression(linear_rgb)
        elif self.online_mode == 'default':
            wb, ccm = self._batch_raw_metainfo(raw, batch_data_samples)
            linear_rgb = self._apply_wb_ccm_half(raw, wb, ccm)
            rgb = self._gamma_compression(linear_rgb)
        else:
            raise ValueError('online_mode is not configured for RAW input.')
        return rgb.clamp(0, 1)

    def _warn_missing_external(self, img_path: str) -> None:
        if self._warned_missing_external:
            return
        self._warned_missing_external = True
        warnings.warn(
            f': {self.method_name} precomputed RGB image was '
            f'not found for {img_path}.')

    def _candidate_paths(self, img_path: str):
        replaced_paths = []
        for src, dst in self.path_replacements:
            if src in img_path:
                replaced_paths.append(img_path.replace(src, dst))
        if not replaced_paths:
            replaced_paths.append(img_path)

        candidates = []
        for path in replaced_paths:
            stem, ext = osp.splitext(path)
            if ext.lower() in self.image_suffixes:
                candidates.append(path)
            for suffix in self.image_suffixes:
                candidates.append(stem + suffix)
        seen = set()
        for path in candidates:
            if path in seen:
                continue
            seen.add(path)
            yield path

    def _resolve_external_path(self, img_path: str) -> Optional[str]:
        for candidate in self._candidate_paths(img_path):
            if osp.exists(candidate):
                return candidate
        return None

    @staticmethod
    def _read_rgb(path: str) -> Optional[np.ndarray]:
        image = cv2.imread(path, cv2.IMREAD_COLOR)
        if image is None:
            return None
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _resize_rgb(image: np.ndarray, size_hw) -> np.ndarray:
        h, w = int(size_hw[0]), int(size_hw[1])
        if image.shape[:2] == (h, w):
            return image
        return cv2.resize(image, (w, h), interpolation=cv2.INTER_LINEAR)

    def _align_external_rgb(self, image: np.ndarray, data_sample,
                            target_hw) -> np.ndarray:
        meta = data_sample.metainfo if data_sample is not None else {}
        crop_bbox = meta.get('crop_bbox', None)
        full_img_shape = meta.get('full_img_shape', None)
        if crop_bbox is not None and full_img_shape is not None:
            image = self._resize_rgb(image, full_img_shape)
            y1, x1, y2, x2 = [int(v) for v in crop_bbox]
            image = image[y1:y2, x1:x2]
        return self._resize_rgb(image, target_hw)

    def _rgb_uint8_to_model_tensor(self, image: np.ndarray, ref: torch.Tensor):
        tensor = torch.from_numpy(np.ascontiguousarray(image)).to(
            device=ref.device, dtype=ref.dtype)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        mean = ref.new_tensor(self.image_mean).view(1, 3, 1, 1)
        std = ref.new_tensor(self.image_std).view(1, 3, 1, 1)
        return (tensor - mean) / std

    def _normalized_tensor_to_rgb_uint8(self, tensor: torch.Tensor,
                                        data_sample=None) -> Optional[np.ndarray]:
        if tensor is None or tensor.dim() != 3 or tensor.size(0) < 3:
            return None
        if data_sample is not None:
            img_shape = data_sample.metainfo.get('img_shape',
                                                 tensor.shape[-2:])
            h, w = int(img_shape[0]), int(img_shape[1])
        else:
            h, w = tensor.shape[-2:]
        h = min(h, tensor.shape[-2])
        w = min(w, tensor.shape[-1])
        img = tensor[:3, :h, :w].detach().float()
        mean = img.new_tensor(self.image_mean).view(3, 1, 1)
        std = img.new_tensor(self.image_std).view(3, 1, 1)
        img = (img * std + mean).clamp(0, 255)
        return img.permute(1, 2, 0).cpu().numpy().round().astype(np.uint8)

    @staticmethod
    def _rgb_tensor_to_uint8(tensor: torch.Tensor,
                             data_sample=None) -> Optional[np.ndarray]:
        if tensor is None or tensor.dim() != 3 or tensor.size(0) < 3:
            return None
        if data_sample is not None:
            img_shape = data_sample.metainfo.get('img_shape',
                                                 tensor.shape[-2:])
            h, w = int(img_shape[0]), int(img_shape[1])
        else:
            h, w = tensor.shape[-2:]
        h = min(h, tensor.shape[-2])
        w = min(w, tensor.shape[-1])
        img = tensor[:3, :h, :w].detach().float().clamp(0, 1)
        return (img.permute(1, 2, 0).cpu().numpy() *
                255.0).round().astype(np.uint8)

    def _store_rgb_uint8(self, image: np.ndarray, data_sample) -> None:
        if data_sample is None or image is None:
            return
        data_sample.set_metainfo({
            'enhanced_img': image,
            'enhanced_img_metric_size': image.copy(),
        })

    def _store_rgb_tensor(self, rgb_tensor, batch_data_samples=None):
        if batch_data_samples is None:
            return
        for i, data_sample in enumerate(batch_data_samples):
            rgb = self._rgb_tensor_to_uint8(rgb_tensor[i], data_sample)
            self._store_rgb_uint8(rgb, data_sample)

    def _load_external_batch(self, x, batch_data_samples=None, store=True):
        if batch_data_samples is None:
            return None
        images = []
        for i, data_sample in enumerate(batch_data_samples):
            img_path = data_sample.metainfo.get('img_path', '')
            external_path = self._resolve_external_path(img_path)
            if external_path is None:
                self._warn_missing_external(img_path)
                return None
            rgb = self._read_rgb(external_path)
            if rgb is None:
                self._warn_missing_external(img_path)
                return None
            rgb = self._align_external_rgb(rgb, data_sample, x.shape[-2:])
            if store:
                self._store_rgb_uint8(rgb, data_sample)
            images.append(self._rgb_uint8_to_model_tensor(rgb, x[i:i + 1]))
        return torch.cat(images, dim=0)

    def _model_normalize_rgb_tensor(self, rgb_tensor: torch.Tensor):
        mean = rgb_tensor.new_tensor(self.image_mean).view(1, 3, 1, 1)
        std = rgb_tensor.new_tensor(self.image_std).view(1, 3, 1, 1)
        return (rgb_tensor * 255.0 - mean) / std

    @staticmethod
    def _simulate_rgb_file_io(rgb_tensor: torch.Tensor) -> torch.Tensor:
        return (rgb_tensor.clamp(0, 1) * 255.0).round().clamp(0, 255) / 255.0

    def _prepare_input(self, x, batch_data_samples=None, store=True):
        if x.size(1) == 3:
            if store and batch_data_samples is not None:
                for i, data_sample in enumerate(batch_data_samples):
                    rgb = self._normalized_tensor_to_rgb_uint8(
                        x[i], data_sample)
                    self._store_rgb_uint8(rgb, data_sample)
            return x

        if self.prefer_precomputed:
            external = self._load_external_batch(
                x, batch_data_samples=batch_data_samples, store=store)
            if external is not None:
                return external
            if self.strict_precomputed or self.online_mode is None:
                raise FileNotFoundError(
                    f'{self.method_name} precomputed RGB image was not found '
                    'and no online ISP fallback is enabled.')

        rgb = self._online_isp_rgb(x, batch_data_samples=batch_data_samples)
        if self.simulate_rgb_file_io:
            rgb = self._simulate_rgb_file_io(rgb)
        if store:
            self._store_rgb_tensor(rgb, batch_data_samples)
        return self._model_normalize_rgb_tensor(rgb)

    def _forward_enhance_only(self, x, batch_data_samples=None, metainfo=None):
        return self._prepare_input(
            x, batch_data_samples=batch_data_samples, store=True)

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
        model_input = self._prepare_input(
            x, batch_data_samples=batch_data_samples, store=not self.training)
        return super().forward(model_input)
