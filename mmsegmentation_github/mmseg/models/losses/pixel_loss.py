import torch
import torch.nn as nn

from mmseg.registry import MODELS


@MODELS.register_module()
class PixelLoss(nn.Module):
    def __init__(self, loss_weight=1.0, loss_type='L1',
                 loss_name=None):
        super().__init__()
        criterions = dict(L1=nn.L1Loss, L2=nn.MSELoss)
        self.criterion = criterions[loss_type]()
        self.loss_weight = loss_weight
        self._loss_name = loss_name or f'loss_pixel_{loss_type.lower()}'

    def forward(self,
                generated: torch.Tensor,
                ground_truth: torch.Tensor,
                mask=None) -> torch.Tensor:
        assert generated.shape[-2:] == ground_truth.shape[-2:], (
            f'{generated.shape}!={ground_truth.shape}')
        assert mask is None or generated.shape[-2:] == mask.shape[-2:], (
            f'{generated.shape}!={mask.shape}')
        if mask is not None:
            generated = generated * mask
            ground_truth = ground_truth * mask
        return self.criterion(generated, ground_truth) * self.loss_weight

    @property
    def loss_name(self):
        return self._loss_name
