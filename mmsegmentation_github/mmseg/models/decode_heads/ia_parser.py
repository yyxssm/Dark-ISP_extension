import torch
import torch.nn as nn
from mmcv.cnn import ConvModule

from mmseg.models.decode_heads.uper_head import UPerHead
from mmseg.models.decode_heads.fcn_head import FCNHead
from mmseg.models.utils import resize
from mmseg.registry import MODELS
from mmseg.utils import SampleList, add_prefix
from .psp_head import PPM


@MODELS.register_module()
class IAParser(UPerHead):
    def __init__(self, illumination_channels, illumination_features_channels,
                 disable_ill=False, **kwargs):
        super().__init__(**kwargs)
        self.disable_ill = disable_ill
        self.ill_transform = nn.Sequential(
            ConvModule(
                illumination_channels,
                illumination_features_channels,
                kernel_size=3,
                padding=1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg),
            ConvModule(
                illumination_features_channels,
                illumination_features_channels,
                kernel_size=3,
                padding=1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg),
        )
        self.ill_ppm = PPM(
            (1, 2, 3, 6),
            illumination_features_channels,
            illumination_features_channels // 4,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg,
            align_corners=self.align_corners)
        self.ill_bottleneck = ConvModule(
            illumination_features_channels * 2,
            self.channels,
            3,
            padding=1,
            conv_cfg=self.conv_cfg,
            norm_cfg=self.norm_cfg,
            act_cfg=self.act_cfg)
        self.conv_ill_seg = nn.Conv2d(self.channels, self.num_classes, 1, 1)
        self.mask_ill_layer = nn.Sequential(
            ConvModule(
                illumination_features_channels + self.channels,
                illumination_features_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                conv_cfg=self.conv_cfg,
                norm_cfg=self.norm_cfg,
                act_cfg=self.act_cfg),
            nn.Conv2d(
                illumination_features_channels,
                self.channels,
                kernel_size=1,
                stride=1),
            nn.Sigmoid(),
        )
        self.conv_all_seg = nn.Conv2d(self.channels, self.num_classes, 1, 1)

    def forward(self, inputs, use_for_loss=False):
        if isinstance(inputs, tuple):
            ref_feats, ill_feats = inputs
        else:
            ref_feats, ill_feats = inputs, None
        seg_feats_ref = self._forward_feature(ref_feats)
        logits_ref = self.cls_seg(seg_feats_ref)
        if self.disable_ill or ill_feats is None:
            if use_for_loss:
                return (logits_ref,)
            return logits_ref
        ill_feats = resize(
            ill_feats,
            seg_feats_ref.shape[-2:],
            mode='bilinear',
            align_corners=self.align_corners)
        ill_feats = self.ill_transform(ill_feats)
        seg_feats_ill = self.ill_bottleneck(
            torch.cat([ill_feats] + self.ill_ppm(ill_feats), dim=1))
        logits_ill = self.conv_ill_seg(seg_feats_ill)
        mask_ill = self.mask_ill_layer(
            torch.cat([ill_feats, seg_feats_ref], dim=1))
        logits_whole = self.conv_all_seg(seg_feats_ref +
                                         seg_feats_ill * mask_ill)
        if use_for_loss:
            return logits_whole, logits_ref, logits_ill
        return logits_whole

    def loss(self, inputs, batch_data_samples: SampleList, train_cfg) -> dict:
        seg_logits = self.forward(inputs, use_for_loss=True)
        return self.loss_by_feat(seg_logits, batch_data_samples)

    def loss_by_feat(self, seg_logits, batch_data_samples: SampleList) -> dict:
        if len(seg_logits) == 1:
            return add_prefix(
                super().loss_by_feat(seg_logits[0], batch_data_samples),
                'logits_ref')
        logits_whole, logits_ref, logits_ill = seg_logits
        losses = dict()
        losses.update(
            add_prefix(
                super().loss_by_feat(logits_ref, batch_data_samples),
                'logits_ref'))
        losses.update(
            add_prefix(
                super().loss_by_feat(logits_whole, batch_data_samples),
                'logits_whole'))
        losses.update(
            add_prefix(
                super().loss_by_feat(logits_ill, batch_data_samples),
                'logits_ill'))
        return losses


@MODELS.register_module()
class DTPFCNHead(FCNHead):
    def forward(self, inputs):
        if isinstance(inputs, tuple):
            inputs = inputs[0]
        return super().forward(inputs)
