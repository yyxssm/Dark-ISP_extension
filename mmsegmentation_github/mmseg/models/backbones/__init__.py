# Copyright (c) OpenMMLab. All rights reserved.
from .beit import BEiT
from .bisenetv1 import BiSeNetV1
from .bisenetv2 import BiSeNetV2
from .cgnet import CGNet
from .ddrnet import DDRNet
from .erfnet import ERFNet
from .fast_scnn import FastSCNN
from .hrnet import HRNet
from .icnet import ICNet
from .mae import MAE
from .mit import MixVisionTransformer
from .sid_mit import SIDMixVisionTransformer
from .isp_mit import PrecomputedISPMixVisionTransformer
from .mobilenet_v2 import MobileNetV2
from .mobilenet_v3 import MobileNetV3
from .mscan import MSCAN
from .pidnet import PIDNet
from .resnest import ResNeSt
from .resnet import ResNet, ResNetV1c, ResNetV1d
from .resnext import ResNeXt
from .stdc import STDCContextPathNet, STDCNet
from .swin import SwinTransformer
from .timm_backbone import TIMMBackbone
from .twins import PCPVT, SVT
from .unet import UNet
from .vit import VisionTransformer
from .vpd import VPD
try:
    from .raw_mit import RAW_MixVisionTransformer   # RAW-Adapter with MIT backbone
except ImportError:
    RAW_MixVisionTransformer = None

try:
    from .darkisp_raw_mit import DarkISP_RAW_MixVisionTransformer
except ImportError:
    DarkISP_RAW_MixVisionTransformer = None

try:
    from .darkisp_raw_dtp_swin import DarkISP_RAW_DTP_SwinTransformer
except ImportError:
    DarkISP_RAW_DTP_SwinTransformer = None

__all__ = [
    'ResNet', 'ResNetV1c', 'ResNetV1d', 'ResNeXt', 'HRNet', 'FastSCNN',
    'ResNeSt', 'MobileNetV2', 'UNet', 'CGNet', 'MobileNetV3',
    'VisionTransformer', 'SwinTransformer', 'MixVisionTransformer',
    'SIDMixVisionTransformer', 'PrecomputedISPMixVisionTransformer',
    'BiSeNetV1', 'BiSeNetV2', 'ICNet', 'TIMMBackbone', 'ERFNet', 'PCPVT',
    'SVT', 'STDCNet', 'STDCContextPathNet', 'BEiT', 'MAE', 'PIDNet', 'MSCAN',
    'DDRNet', 'VPD', 'RAW_MixVisionTransformer',
    'DarkISP_RAW_MixVisionTransformer', 'DarkISP_RAW_DTP_SwinTransformer'
]
