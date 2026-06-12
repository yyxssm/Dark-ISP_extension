import torch
import torch.nn.functional as F

from mmseg.registry import MODELS
from mmseg.utils import add_prefix
from .encoder_decoder import EncoderDecoder


@MODELS.register_module()
class LISEncoderDecoder(EncoderDecoder):
    """EncoderDecoder with LIS DSL training path."""

    def __init__(self,
                 backbone,
                 decode_head,
                 neck=None,
                 auxiliary_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 data_preprocessor=None,
                 pretrained=None,
                 init_cfg=None,
                 dsl_loss_weight=0.01,
                 dsl_loss_clamp=0.1,
                 noisy_seg_loss_weight=1.0):
        super().__init__(
            backbone=backbone,
            decode_head=decode_head,
            neck=neck,
            auxiliary_head=auxiliary_head,
            train_cfg=train_cfg,
            test_cfg=test_cfg,
            data_preprocessor=data_preprocessor,
            pretrained=pretrained,
            init_cfg=init_cfg)
        self.dsl_loss_weight = dsl_loss_weight
        self.dsl_loss_clamp = dsl_loss_clamp
        self.noisy_seg_loss_weight = noisy_seg_loss_weight

    def forward(self,
                inputs,
                data_samples=None,
                noisy_inputs=None,
                mode='tensor',
                **kwargs):
        if mode == 'loss':
            return self.loss(inputs, data_samples, noisy_inputs=noisy_inputs)
        if mode == 'predict':
            return self.predict(inputs, data_samples)
        if mode == 'tensor':
            return self._forward(inputs, data_samples)
        raise RuntimeError(
            f'Invalid mode "{mode}". Only supports loss, predict and tensor')

    def _extract_clean_and_noisy(self, inputs, noisy_inputs=None):
        clean_backbone_feats = self.backbone(inputs)
        clean_feats = self.neck(clean_backbone_feats) if self.with_neck else clean_backbone_feats

        if noisy_inputs is None:
            return clean_backbone_feats, clean_feats, None, None

        noisy_backbone_feats = self.backbone(noisy_inputs)
        noisy_feats = self.neck(noisy_backbone_feats) if self.with_neck else noisy_backbone_feats
        return clean_backbone_feats, clean_feats, noisy_backbone_feats, noisy_feats

    def loss(self, inputs, data_samples, noisy_inputs=None):
        clean_backbone_feats, clean_feats, noisy_backbone_feats, noisy_feats = \
            self._extract_clean_and_noisy(inputs, noisy_inputs=noisy_inputs)

        losses = dict()
        clean_decode_losses = self._decode_head_forward_train(
            clean_feats, data_samples)
        losses.update(add_prefix(clean_decode_losses, 'clean'))

        if self.with_auxiliary_head:
            clean_aux_losses = self._auxiliary_head_forward_train(
                clean_feats, data_samples)
            losses.update(add_prefix(clean_aux_losses, 'clean'))

        if noisy_feats is None:
            return losses

        noisy_decode_losses = self._decode_head_forward_train(
            noisy_feats, data_samples)
        for key, value in add_prefix(noisy_decode_losses, 'noisy').items():
            losses[key] = value * self.noisy_seg_loss_weight

        if self.with_auxiliary_head:
            noisy_aux_losses = self._auxiliary_head_forward_train(
                noisy_feats, data_samples)
            for key, value in add_prefix(noisy_aux_losses, 'noisy').items():
                losses[key] = value * self.noisy_seg_loss_weight

        noise_inv_loss = inputs.new_tensor(0.)
        for noisy_feat, clean_feat in zip(noisy_backbone_feats,
                                          clean_backbone_feats):
            noise_inv_loss = noise_inv_loss + self.dsl_loss_weight * torch.clamp(
                F.mse_loss(
                    input=noisy_feat, target=clean_feat, reduction='none'),
                min=0,
                max=self.dsl_loss_clamp).mean()
        losses['noise_inv_loss'] = noise_inv_loss
        return losses
