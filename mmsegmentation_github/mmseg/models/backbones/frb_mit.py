import torch
import torch.nn as nn

from mmseg.registry import MODELS

from .mit import MixVisionTransformer


def _fftfreq(size: int, device, dtype):
    # Avoid torch.fft.fftfreq on torch_npu, which can emit noisy arange_out
    # resize warnings for even spatial sizes.
    positive = torch.arange(
        0, (size - 1) // 2 + 1, device=device, dtype=dtype)
    negative = torch.arange(-(size // 2), 0, device=device, dtype=dtype)
    return torch.cat((positive, negative), dim=0) / size


def _rfftfreq(size: int, device, dtype):
    return torch.arange(0, size // 2 + 1, device=device, dtype=dtype) / size


class RadialBasisFilter(nn.Module):
    def __init__(self, n_coeff: int, lamda: float):
        super().__init__()
        self.n_coeff = n_coeff
        self.n_ang_freq = 1
        self.lamda = lamda

        self.coeff_mag = nn.Parameter(torch.zeros(n_coeff))
        self.coeff_phase = nn.Parameter(torch.zeros(n_coeff))
        self.raw_gate_mag = nn.Parameter(torch.ones(n_coeff))
        self.raw_gate_phase = nn.Parameter(torch.ones(n_coeff))

        mu = torch.linspace(0.0, 1.0, steps=n_coeff)
        self.register_buffer('mu', mu)
        self.log_bwh = nn.Parameter(torch.tensor(0.0))

    def forward(self, height: int, width: int, device, dtype):
        fy = _fftfreq(height, device=device, dtype=dtype)[:, None]
        fx = _rfftfreq(width, device=device, dtype=dtype)[None, :]
        r_hat = torch.sqrt(fx**2 + fy**2)
        r_hat = r_hat / r_hat.max().clamp_min(1e-6)

        bwh = torch.exp(self.log_bwh) + 1e-6
        basis = torch.exp(-((r_hat.unsqueeze(0) - self.mu[:, None, None])**2) /
                          (2 * bwh**2))

        gate_mag = torch.sigmoid(self.raw_gate_mag)[:, None, None]
        gate_phase = torch.sigmoid(self.raw_gate_phase)[:, None, None]

        angular_mod = 0
        theta = torch.atan2(fy, fx + 1e-8)
        for n in range(1, self.n_ang_freq + 1):
            angular_mod = angular_mod + torch.cos(n * theta) + torch.sin(n * theta)
        angular_mod = angular_mod / (2 * self.n_ang_freq)
        angular_mod = 1 + 0.1 * angular_mod

        basis = basis * angular_mod.unsqueeze(0)

        diff_mag = (gate_mag * self.coeff_mag[:, None, None] * basis).sum(
            0, keepdim=True)
        diff_phase = (gate_phase * self.coeff_phase[:, None, None] * basis).sum(
            0, keepdim=True)
        return diff_mag, diff_phase


class LearnableFreFilter(nn.Module):
    def __init__(self,
                 number_k: int = 10,
                 lamda: float = 0.1,
                 in_channels: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.init_sigma_ratio = 0.2
        self.log_sigma = nn.Parameter(torch.tensor(0.0))
        self.rad_filter = RadialBasisFilter(number_k, lamda)
        self._sigma_shape = None

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        _, channels, height, width = img.shape
        assert channels == self.in_channels, \
            f'FRBNet expects {self.in_channels}-channel input.'

        orig_dtype = img.dtype
        work_dtype = torch.float32 if img.dtype in (torch.float16, torch.bfloat16) else img.dtype
        img = img.to(work_dtype)
        device = img.device

        if self._sigma_shape != (height, width):
            sigma_px = self.init_sigma_ratio * min(height, width)
            with torch.no_grad():
                self.log_sigma.copy_(
                    torch.log(torch.tensor(sigma_px, dtype=work_dtype, device=device)))
            self._sigma_shape = (height, width)

        diff_mag, diff_phase = self.rad_filter(height, width, device, work_dtype)
        complex_filter = diff_mag * torch.exp(1j * diff_phase)

        x = torch.log(img.clamp(min=1e-6))
        fft_channels = torch.fft.rfft2(x, norm='ortho')
        if channels == 3:
            fft_r, fft_g, fft_b = fft_channels.split(1, dim=1)
            diff_channels = [fft_r - fft_g, fft_g - fft_b, fft_r - fft_b]
        else:
            mean_fft = fft_channels.mean(dim=1, keepdim=True)
            diff_channels = list((fft_channels - mean_fft).split(1, dim=1))

        fy = _fftfreq(height, device=device, dtype=work_dtype)[:, None]
        fx = _rfftfreq(width, device=device, dtype=work_dtype)[None, :]
        r_grid = torch.sqrt(fx**2 + fy**2)
        sigma = torch.exp(self.log_sigma)
        gaussian = torch.exp(-(r_grid / sigma.clamp_min(1e-6))**2)
        gaussian = gaussian.clone()
        gaussian[0, 0] = 0.0

        def _filt(diff_fft: torch.Tensor) -> torch.Tensor:
            diff_fft = diff_fft.squeeze(1)
            out = torch.fft.irfft2((complex_filter * gaussian) * diff_fft,
                                   s=(height, width),
                                   norm='ortho')
            return out.unsqueeze(1)

        out = torch.cat([_filt(diff) for diff in diff_channels], dim=1)
        return out.to(orig_dtype)


class FIINet(nn.Module):
    def __init__(self, number_k: int, lamda: float, in_channels: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.spatial_net = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, 1, 1),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
        )
        self.spectral_net = nn.Sequential(
            nn.Conv2d(in_channels, 24, 3, 1, 1),
            nn.BatchNorm2d(24),
            nn.LeakyReLU(inplace=True),
        )
        self.fuse_net = nn.Sequential(
            nn.Conv2d(48, 32, 3, 1, 1, groups=2),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(inplace=True),
            nn.Conv2d(32, in_channels, 3, 1, 1),
        )
        self.fim = LearnableFreFilter(
            number_k=number_k, lamda=lamda, in_channels=in_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat_f = self.fim(x)
        feat_spatial = self.spatial_net(x)
        feat_spectral = self.spectral_net(feat_f)
        feat_agg = torch.cat((feat_spatial, feat_spectral), dim=1)
        return self.fuse_net(feat_agg)


@MODELS.register_module()
class FRBMixVisionTransformer(MixVisionTransformer):
    """SegFormer backbone with FRBNet inserted before transformer stages."""

    def __init__(self, number_K: int = 10, lamda: float = 0.1, **kwargs):
        in_channels = kwargs.get('in_channels', 3)
        super().__init__(**kwargs)
        self.frb_net = FIINet(
            number_k=number_K, lamda=lamda, in_channels=in_channels)
        self.number_K = number_K
        self.lamda = lamda

    def forward(self, x):
        x = self.frb_net(x)
        return super().forward(x)
