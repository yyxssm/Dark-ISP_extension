import torch
import torch.nn as nn
import torch.nn.functional as F

from mmseg.registry import MODELS


def gradient_loss(x: torch.Tensor, direction: str):
    kernels = {
        'x': torch.FloatTensor([[0, 0], [-1, 1]]),
        'y': torch.FloatTensor([[0, -1], [0, 1]]),
    }
    kernel = kernels[direction].view(1, 1, 2, 2).to(x.device)
    return torch.abs(F.conv2d(x, kernel, stride=1, padding=1))


def smooth_loss_single(i: torch.Tensor, r: torch.Tensor):
    ix = gradient_loss(i, 'x')
    iy = gradient_loss(i, 'y')
    rx = F.avg_pool2d(gradient_loss(r, 'x'), kernel_size=3, stride=1,
                      padding=1)
    ry = F.avg_pool2d(gradient_loss(r, 'y'), kernel_size=3, stride=1,
                      padding=1)
    return torch.mean(ix * torch.exp(-10 * rx) +
                      iy * torch.exp(-10 * ry))


def smooth_loss(i: torch.Tensor, r: torch.Tensor):
    r = F.interpolate(r, size=i.shape[-2:], mode='bilinear')
    n, c, h, w = i.shape
    if c == 1:
        return smooth_loss_single(i, r.mean(dim=1, keepdim=True))
    return smooth_loss_single(i.view(n * c, 1, h, w), r.view(n * c, 1, h, w))


@MODELS.register_module()
class SmoothLoss(nn.Module):
    def __init__(self, loss_weight=1.0, loss_name='loss_smooth') -> None:
        super().__init__()
        self.loss_weight = loss_weight
        self._loss_name = loss_name

    def forward(self, x, y):
        return smooth_loss(x, y) * self.loss_weight

    @property
    def loss_name(self):
        return self._loss_name
