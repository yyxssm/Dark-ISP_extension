import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import build_conv_layer

from mmseg.registry import MODELS
from .resnet import BasicBlock, Bottleneck, ResNet


class AdaDConv(nn.Module):
    """Adaptive-weighted downsampling copied from LIS."""

    def __init__(self,
                 in_channels,
                 kernel_size=3,
                 stride=2,
                 groups=1,
                 use_channel=True,
                 use_nin=False):
        super().__init__()
        self.kernel_size = kernel_size
        self.pad = (kernel_size - 1) // 2
        self.stride = stride
        self.in_channels = in_channels
        self.groups = groups
        self.use_channel = use_channel

        if use_nin:
            mid_channel = min((kernel_size**2 // 2), 4)
            self.weight_net = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=groups * mid_channel,
                    stride=stride,
                    kernel_size=kernel_size,
                    bias=False,
                    padding=self.pad,
                    groups=groups),
                nn.BatchNorm2d(self.groups * mid_channel),
                nn.ReLU(True),
                nn.Conv2d(
                    in_channels=groups * mid_channel,
                    out_channels=groups * kernel_size**2,
                    stride=1,
                    kernel_size=1,
                    bias=False,
                    padding=0,
                    groups=groups),
                nn.BatchNorm2d(self.groups * kernel_size**2),
            )
        else:
            self.weight_net = nn.Sequential(
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=groups * kernel_size**2,
                    stride=stride,
                    kernel_size=kernel_size,
                    bias=False,
                    padding=self.pad,
                    groups=groups),
                nn.BatchNorm2d(self.groups * kernel_size**2),
            )

        if use_channel:
            self.channel_net = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=in_channels // 4,
                    kernel_size=1,
                    bias=False),
                nn.ReLU(True),
                nn.Conv2d(
                    in_channels=in_channels // 4,
                    out_channels=in_channels,
                    kernel_size=1,
                    bias=False),
            )

    def forward(self, x):
        b, c, h, w = x.shape
        oh = (h - 1) // self.stride + 1
        ow = (w - 1) // self.stride + 1
        weight = self.weight_net(x)
        weight = weight.reshape(b, self.groups, 1, self.kernel_size**2, oh,
                                ow)
        weight = weight.repeat(1, 1, c // self.groups, 1, 1, 1)

        if self.use_channel:
            channel_weight = self.channel_net(x).reshape(
                b, self.groups, c // self.groups, 1, 1, 1)
            weight = weight * channel_weight
        weight = weight.permute(0, 1, 2, 4, 5, 3).softmax(dim=-1)
        weight = weight.reshape(b, self.groups, c // self.groups, oh, ow,
                                self.kernel_size, self.kernel_size)

        pad_x = F.pad(x, pad=[self.pad] * 4, mode='reflect')
        pad_x = pad_x.unfold(2, self.kernel_size, self.stride).unfold(
            3, self.kernel_size, self.stride)
        pad_x = pad_x.reshape(b, self.groups, c // self.groups, oh, ow,
                              self.kernel_size, self.kernel_size)
        res = (weight * pad_x).sum(dim=(-1, -2)).reshape(b, c, oh, ow)
        return res


class LLPFConv(nn.Module):
    """Learnable low-pass filter copied from LIS."""

    def __init__(self, channels=3, stride=2, padding=1):
        super().__init__()
        self.channels = channels
        self.stride = stride
        self.padding = padding
        kernel = [[1 / 16., 1 / 8., 1 / 16.], [1 / 8., 1 / 4., 1 / 8.],
                  [1 / 16., 1 / 8., 1 / 16.]]
        kernel = torch.FloatTensor(kernel).unsqueeze(0).unsqueeze(0)
        kernel = kernel.repeat(self.channels, 1, 1, 1)
        self.weight = nn.Parameter(data=kernel, requires_grad=True)

    def forward(self, x):
        return F.conv2d(
            x,
            self.weight.reshape(self.channels, 1, -1).softmax(-1).reshape(
                self.channels, 1, 3, 3),
            padding=self.padding,
            groups=self.channels,
            stride=self.stride)


class SmoothPriorBottleneck(Bottleneck):
    """SCB block copied from LIS."""

    def __init__(self,
                 filter_priors=['learnable'],
                 train_first_stage=True,
                 **kwargs):
        super().__init__(**kwargs)
        self.train_first_stage = train_first_stage
        if self.planes == 64 and not self.train_first_stage:
            return

        self.filter_priors = filter_priors
        conv_cfg = kwargs['conv_cfg']
        planes = kwargs['planes']
        dilation = kwargs['dilation']

        self.mean = nn.AvgPool2d(
            kernel_size=3, stride=self.conv2_stride, padding=1)
        self.llpf = LLPFConv(
            channels=planes, stride=self.conv2_stride, padding=1)
        self.learnable_conv1 = build_conv_layer(
            conv_cfg,
            planes,
            planes,
            kernel_size=1,
            stride=1,
            padding=0,
            dilation=dilation,
            bias=False)

    def forward(self, x):
        if self.planes == 64 and not self.train_first_stage:
            return super().forward(x)

        def _inner_forward(x):
            identity = x

            out = self.conv1(x)
            out = self.norm1(out)
            out = self.relu(out)

            if self.with_plugins:
                out = self.forward_plugin(out, self.after_conv1_plugin_names)

            direct_out = self.conv2(out)
            if 'learnable' in self.filter_priors:
                direct_out = direct_out + self.learnable_conv1(self.llpf(out))
            if 'only_learnable' in self.filter_priors:
                direct_out = self.learnable_conv1(self.llpf(out))
            out = direct_out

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
            out = torch.utils.checkpoint.checkpoint(_inner_forward, x)
        else:
            out = _inner_forward(x)

        return self.relu(out)


@MODELS.register_module()
class LISResNetAdaDSmoothPrior(ResNet):
    """LIS ResNet backbone with AWD + SCB, ported to MMSeg."""

    arch_settings = {
        18: (BasicBlock, (2, 2, 2, 2)),
        34: (BasicBlock, (3, 4, 6, 3)),
        50: (SmoothPriorBottleneck, (3, 4, 6, 3)),
        101: (SmoothPriorBottleneck, (3, 4, 23, 3)),
        152: (SmoothPriorBottleneck, (3, 8, 36, 3))
    }

    def __init__(self, **kwargs):
        style = kwargs.get('style', 'pytorch')
        if 'strides' not in kwargs:
            kwargs['strides'] = (1, 2, 2, 2) if style == 'pytorch' else (
                1, 1, 1, 1)
        super().__init__(**kwargs)

        if style == 'pytorch':
            self.AdaD = nn.ModuleList([
                nn.Sequential(
                    nn.MaxPool2d(kernel_size=3, stride=2, padding=1)),
                AdaDConv(in_channels=256, kernel_size=3, stride=1, groups=256),
                AdaDConv(in_channels=512, kernel_size=3, stride=1, groups=512),
                AdaDConv(
                    in_channels=1024, kernel_size=3, stride=1, groups=1024),
            ])
        else:
            self.AdaD = nn.ModuleList([
                nn.Sequential(
                    nn.MaxPool2d(kernel_size=3, stride=2, padding=1)),
                AdaDConv(in_channels=256, kernel_size=3, stride=2, groups=256),
                AdaDConv(in_channels=512, kernel_size=3, stride=2, groups=512),
                AdaDConv(
                    in_channels=1024, kernel_size=3, stride=2, groups=1024),
            ])

    def forward(self, x):
        if self.deep_stem:
            x = self.stem(x)
        else:
            x = self.conv1(x)
            x = self.norm1(x)
            x = self.relu(x)

        outs = []
        for i, layer_name in enumerate(self.res_layers):
            x = self.AdaD[i](x)
            x = getattr(self, layer_name)(x)
            if i in self.out_indices:
                outs.append(x)
        return tuple(outs)
