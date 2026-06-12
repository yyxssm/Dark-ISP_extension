import torch
import torchvision
import torch.nn as nn
import torch.nn.functional as F
import os
from torch.utils.checkpoint import checkpoint as grad_checkpoint # [3] gradient checkpointing

from .utils import embed_nonlinear_channel_nores, gaussian_kernel, embed_sensitivity,\
    embed_exposure_time, embed_level, embed_nonlinear_channel, Tayler, Tayler_res, Tayler_res_gamma
from .lut import lut_transform, LUT1DGenerator, LUT3DGenerator
def multi_apply(func, *args, **kwargs):
    pfunc = lambda *x: func(*x, **kwargs) if kwargs else func(*x)
    map_results = map(pfunc, *args)
    return tuple(map(list, zip(*map_results)))

def soft_clamp_min0(x, beta=50.0, eps=1e-6):
    return (F.softplus(beta * x)) / beta + eps

class Params_Predictor(nn.Module):
    def __init__(self, dim=64, num_heads=1, qkv_bias=True, qk_scale=None, down_drop=0.2, attn_drop=0., proj_drop=0., head_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        # Query Adaptive Learning (QAL)
        # self.q = nn.Parameter(torch.rand((1, 4+9, dim)), requires_grad=True)
        self.q = nn.Linear(1, dim)
        self.pooling = nn.AvgPool2d(kernel_size=16, stride=16)

        self.kv_downsample = nn.Sequential(
            GaussianConv2d(4, dim // 8, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim // 8, dim // 8, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim // 8),
            nn.GELU(),
            nn.Dropout(down_drop),
            GaussianConv2d(dim // 8, dim // 4, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim // 4, dim // 4, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim // 4),
            nn.GELU(),
            nn.Dropout(down_drop),
            GaussianConv2d(dim // 4, dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim // 2, dim // 2, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim // 2),
            nn.GELU(),
            nn.Dropout(down_drop),
            GaussianConv2d(dim // 2, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
        )

        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.down = nn.Sequential(nn.Linear(dim, dim), 
                                  nn.ReLU(),
                                  nn.Linear(dim, 1))
        self.softmax = nn.Softmax(dim=2)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.softplus = nn.Softplus()

        kernel_size = 7
        padding = (kernel_size - 1) // 2
        self.wb_head = nn.Sequential(nn.Conv1d(in_channels=2, out_channels=2, kernel_size=kernel_size, padding=padding), 
                                      nn.Tanh(),
                                      nn.Linear(dim, dim), nn.Tanh(),
                                      nn.Dropout(head_drop),
                                      nn.Linear(dim, 1))
        self.ccm_head = nn.Sequential(nn.Conv1d(in_channels=9, out_channels=9, kernel_size=kernel_size, padding=padding), 
                                      nn.Tanh(),
                                      nn.Linear(dim, dim), nn.Tanh(),
                                      nn.Dropout(head_drop),
                                      nn.Linear(dim, 1))

    def forward(self, x, q_input):
        d_x1 = self.kv_downsample(x)
        d_x = self.pooling(d_x1).flatten(2).transpose(1, 2) # (4 988 64)
        B, N, C = d_x.shape
        k = self.k(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # 1 1 988
        v = self.v(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        # 1 4 64 -> 1 1 4 64 
        
        q = self.sigmoid(self.q(q_input.unsqueeze(2)))
        q = q.view(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale # 1 1 4 988
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, 2+9, C)
        out = self.proj(out)
        out = self.proj_drop(out) 
        
        wb = out[:, 0:2, :]
        ccm = out[:, 2:, :] # [4, 9]

        wb = self.wb_head(wb).squeeze(-1)
        r1 = wb[:,0:1]
        b1 = wb[:,1:]
        ccm = self.ccm_head(ccm).squeeze(-1)
        ccm = ccm.view(B, 3, 3)

        return r1, b1, ccm, d_x1


class Matrix_Predictor_v1_5(nn.Module):
    def __init__(self, dim=32, num_heads=1, qkv_bias=True, qk_scale=None, down_drop=0.2, attn_drop=0., proj_drop=0., head_drop=0.):
        super().__init__()

        self.lc_block1 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(3, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block2 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block3 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block4 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block5 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))

        self.gl_block1 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(3, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block2 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block3 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block4 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block5 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
       
        self.feature_atten1 = FA(channels=dim, elements=9)

        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        # Query Adaptive Learning (QAL)
        # self.q = nn.Parameter(torch.rand((1, 9 + 1, dim)), requires_grad=True)
        self.q = nn.Linear(1, dim)
     
        self.pooling = nn.AvgPool2d(kernel_size=16, stride=16)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.conv = nn.Conv2d(dim, 4, kernel_size=1, stride=1, padding=0, bias=True)

        self.down = nn.Linear(dim, 1)
        self.softmax = nn.Softmax(dim=2)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, q_input):
        
        l_x1 = self.lc_block1(x)
        l_x2 = self.lc_block2(l_x1)
        l_x3 = self.lc_block3(l_x2)
        l_x4 = self.lc_block4(l_x3)
        d_x1 = self.lc_block5(l_x4+l_x3+l_x2+l_x1)

        g_x1 = self.gl_block1(x)
        g_x2 = self.gl_block2(g_x1)
        g_x3 = self.gl_block2(g_x2)
        g_x4 = self.gl_block2(g_x3)
        d_x2 = self.gl_block5(g_x4+g_x3+g_x2+g_x1)
        
        local = self.feature_atten1(d_x2, q_input)

        d_x = self.pooling(d_x1).flatten(2).transpose(1, 2) # (4 988 64)
        B, N, C = d_x.shape
        k = self.k(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 988 64)
        v = self.v(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 988 64)

        q_input = q_input.flatten(1).unsqueeze(2) # (4 9 1)
        q = self.sigmoid(self.q(q_input.unsqueeze(2))) # (4 9 1 64)
        q = q.view(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 9 64)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale # (4 1 9 988)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, 9, C) # (4 9 64)
        out = self.proj(out)
        out = self.proj_drop(out) # 4 9 64

        out = self.down(out).squeeze(2)
        # out = out.view(B, 3, 4)
        out = out.unsqueeze(2).unsqueeze(2)
        out = out + local
        
        return out

class Matrix_Predictor_v2(nn.Module):
    def __init__(self, dim=32, num_heads=1, qkv_bias=True, qk_scale=None, down_drop=0.2, attn_drop=0., proj_drop=0., head_drop=0., data='NOD'):
        super().__init__()

        self.lc_block1 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block2 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block3 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block4 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block5 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))

        self.gl_block1 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block2 = nn.Sequential(
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block5 = nn.Sequential(
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))

        self.feature_atten1 = FA(channels=dim)

        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.q = nn.Linear(1, dim)

        self.pooling = nn.AvgPool2d(kernel_size=16, stride=16)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.data = data
        self.down = nn.Linear(dim, 1)
        self.softmax = nn.Softmax(dim=2)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mat):

        l_x1 = self.lc_block1(x)
        l_x2 = self.lc_block2(l_x1)
        l_x3 = self.lc_block3(l_x2)
        l_x4 = self.lc_block4(l_x3)
        d_x1 = self.lc_block5(l_x4+l_x3+l_x2+l_x1) # [bs, 32, H, W]

        g_x1 = self.gl_block1(x)
        g_x2 = self.gl_block2(g_x1)
        g_x3 = self.gl_block2(g_x2)
        g_x4 = self.gl_block2(g_x3)
        d_x2 = self.gl_block5(g_x4+g_x3+g_x2+g_x1) # [bs, 32, H, W]

        local = self.feature_atten1(d_x2, mat) # [bs, 12, H, W]

        d_x = self.pooling(d_x1).flatten(2).transpose(1, 2) # (bs 988 32)

        B, N, C = d_x.shape
        k = self.k(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (bs 1 988 32)
        v = self.v(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (bs 1 988 32)

        q_input = mat.flatten(1).unsqueeze(2) # (bs 12 1)
        q = self.sigmoid(self.q(q_input.unsqueeze(2))) # (bs 12 1 32)
        q = q.view(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (bs 1 12 32)

        attn = (q @ k.transpose(-2, -1)) * self.scale # (bs 1 12 988)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        glo = (attn @ v).transpose(1, 2).reshape(B, 12, C) # (bs 12 32)
        glo = self.proj(glo)
        glo = self.proj_drop(glo) # bs 12 32

        glo = self.down(glo).squeeze(2)

        glo = glo.unsqueeze(2).unsqueeze(2) # [bs, 12, 1, 1]
        out = glo + local # [bs, 12, H, W]

        return out, glo, local


class FA_Legacy(nn.Module):
    """FA variant used by legacy Dark_ResNet v2 checkpoints."""

    def __init__(self, channels, elements=12):
        super().__init__()
        self.mult_scale_heads = 8
        self.elements = elements
        self.q = nn.Conv2d(
            in_channels=channels, out_channels=elements, kernel_size=1,
            stride=1)
        self.proj = nn.Sequential(nn.Linear(1, 32), nn.Linear(32, 1))
        self.sigmoid = nn.Sigmoid()
        self.k = nn.Linear(1, channels)
        self.v = nn.Linear(1, channels)
        self.ada_drop = nn.Dropout(0.1)
        self.lc_drop = nn.Dropout(0.1)

    def forward(self, x, q_input):
        B, C, H, W = x.size()
        q_input = q_input.flatten(1).unsqueeze(2)
        q = self.q(x)
        k = self.k(q_input)
        v = self.v(q_input)

        q_ = q[:, :, :, :, None]
        k_ = k[:, :, None, None, :]
        v_ = v[:, :, None, None, :]

        ada_weights = torch.sum(
            q_ * k_, dim=1, keepdim=True) / (float(self.elements)**0.5)
        ada_weights = ada_weights.softmax(dim=4)
        ada_weights = self.ada_drop(ada_weights)

        local = (v_ * ada_weights).sum(dim=4)
        local = local.unsqueeze(-1)
        local = self.proj(local)
        local = self.lc_drop(local)
        local = local.sum(dim=-1)
        return local


class Matrix_Predictor_v2_Legacy(nn.Module):
    """Legacy v2 predictor matching Dark_ResNet checkpoint key shapes."""

    def __init__(self, dim=32, num_heads=1, qkv_bias=True, qk_scale=None,
                 down_drop=0.2, attn_drop=0., proj_drop=0., head_drop=0.,
                 data='NOD'):
        super().__init__()

        def local_block(in_channels):
            return nn.Sequential(
                nn.Conv2d(
                    in_channels, dim, kernel_size=3, stride=1, padding=1,
                    bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0,
                          bias=False),
                nn.InstanceNorm2d(dim, affine=True),
                nn.GELU(),
                nn.Dropout(down_drop))

        def global_block(in_channels):
            return nn.Sequential(
                GaussianConv2d(
                    in_channels, dim, kernel_size=3, stride=1, padding=1,
                    bias=True),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0,
                          bias=False),
                nn.InstanceNorm2d(dim, affine=True),
                nn.GELU(),
                nn.Dropout(down_drop))

        self.lc_block1 = local_block(4)
        self.lc_block2 = local_block(dim)
        self.lc_block3 = local_block(dim)
        self.lc_block4 = local_block(dim)
        self.lc_block5 = local_block(dim)

        self.gl_block1 = global_block(4)
        self.gl_block2 = global_block(dim)
        self.gl_block3 = global_block(dim)
        self.gl_block4 = global_block(dim)
        self.gl_block5 = global_block(dim)

        self.feature_atten1 = FA_Legacy(channels=dim)

        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.q = nn.Linear(1, dim)
        self.pooling = nn.AvgPool2d(kernel_size=16, stride=16)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.data = data
        self.down = nn.Linear(dim, 1)
        self.softmax = nn.Softmax(dim=2)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mat):
        l_x1 = self.lc_block1(x)
        l_x2 = self.lc_block2(l_x1)
        l_x3 = self.lc_block3(l_x2)
        l_x4 = self.lc_block4(l_x3)
        d_x1 = self.lc_block5(l_x4 + l_x3 + l_x2 + l_x1)

        g_x1 = self.gl_block1(x)
        g_x2 = self.gl_block2(g_x1)
        g_x3 = self.gl_block2(g_x2)
        g_x4 = self.gl_block2(g_x3)
        d_x2 = self.gl_block5(g_x4 + g_x3 + g_x2 + g_x1)

        local = self.feature_atten1(d_x2, mat)
        d_x = self.pooling(d_x1).flatten(2).transpose(1, 2)

        B, N, C = d_x.shape
        k = self.k(d_x).reshape(
            B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        v = self.v(d_x).reshape(
            B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)

        q_input = mat.flatten(1).unsqueeze(2)
        q = self.sigmoid(self.q(q_input.unsqueeze(2)))
        q = q.view(B, -1, self.num_heads,
                   C // self.num_heads).permute(0, 2, 1, 3)

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        glo = (attn @ v).transpose(1, 2).reshape(B, 12, C)
        glo = self.proj(glo)
        glo = self.proj_drop(glo)
        glo = self.down(glo).squeeze(2)
        glo = glo.unsqueeze(2).unsqueeze(2)
        out = glo + local
        return out, glo, local


class YYX_Matrix_Predictor_v2(nn.Module):
    def __init__(self, dim=32, num_heads=1, qkv_bias=True, qk_scale=None, down_drop=0.2,
                 attn_drop=0., proj_drop=0., head_drop=0., data='NOD', group_norm_num=None):
        super().__init__()

        self.lc_block1 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block2 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block3 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block4 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block5 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))

        self.gl_block1 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim) if group_norm_num is None else nn.GroupNorm(group_norm_num, dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block2 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim) if group_norm_num is None else nn.GroupNorm(group_norm_num, dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block5 = nn.Sequential(
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim) if group_norm_num is None else nn.GroupNorm(group_norm_num, dim),
            nn.GELU(),
            nn.Dropout(down_drop))

        self.feature_atten1 = YYX_FA(channels=dim)

        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        self.q = nn.Linear(1, dim)

        self.pooling = nn.AvgPool2d(kernel_size=16, stride=16)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.data = data
        self.down = nn.Linear(dim, 1)
        self.softmax = nn.Softmax(dim=2)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, mat):

        l_x1 = self.lc_block1(x)
        l_x2 = self.lc_block2(l_x1)
        l_x3 = self.lc_block3(l_x2)
        l_x4 = self.lc_block4(l_x3)
        d_x1 = self.lc_block5(l_x4+l_x3+l_x2+l_x1) # [bs, 32, H, W]

        g_x1 = self.gl_block1(x)
        g_x2 = self.gl_block2(g_x1)
        g_x3 = self.gl_block2(g_x2)
        g_x4 = self.gl_block2(g_x3)
        d_x2 = self.gl_block5(g_x4+g_x3+g_x2+g_x1) # [bs, 32, H, W]

        local = self.feature_atten1(d_x1, mat) # [bs, 12, H, W]

        d_x = self.pooling(d_x2).flatten(2).transpose(1, 2) # (bs 988 32)

        B, N, C = d_x.shape
        k = self.k(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (bs 1 988 32)
        v = self.v(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (bs 1 988 32)

        q_input = mat.flatten(1).unsqueeze(2) # (bs 12 1)
        q = self.sigmoid(self.q(q_input.unsqueeze(2))) # (bs 12 1 32)
        q = q.view(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (bs 1 12 32)

        attn = (q @ k.transpose(-2, -1)) * self.scale # (bs 1 12 988)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        glo = (attn @ v).transpose(1, 2).reshape(B, 12, C) # (bs 12 32)
        glo = self.proj(glo)
        glo = self.proj_drop(glo) # bs 12 32

        glo = self.down(glo).squeeze(2)

        glo = glo.unsqueeze(2).unsqueeze(2) # [bs, 12, 1, 1]
        out = glo + local # [bs, 12, H, W]

        return out, glo, local


class YYX_Matrix_Predictor_v2_global_map(nn.Module):
    def __init__(self, dim=32, num_heads=1, qkv_bias=True, qk_scale=None, down_drop=0.2,
                 attn_drop=0., proj_drop=0., head_drop=0., data='NOD', group_norm_num=None,
                 num_elements=9,
                 glo_ccm_initial_biases=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0], # global ccm param
                 use_grad_checkpoint=False, # [3] 
                 constrain_largeEqual_identity=False,
                 enable_local_linear=True,
                 enable_global_linear=True):
        super().__init__()
        self.use_grad_checkpoint = use_grad_checkpoint # [3]
        self.constrain_largeEqual_identity = constrain_largeEqual_identity
        self.enable_local_linear = enable_local_linear
        self.enable_global_linear = enable_global_linear

        if not self.enable_local_linear and not self.enable_global_linear:
            raise ValueError('At least one of enable_local_linear or enable_global_linear must be True.')

        if self.enable_local_linear:
            self.lc_block1 = nn.Sequential(
                # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.InstanceNorm2d(dim),
                nn.GELU(),
                nn.Dropout(down_drop))
            self.lc_block2 = nn.Sequential(
                # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.InstanceNorm2d(dim),
                nn.GELU(),
                nn.Dropout(down_drop))
            self.lc_block3 = nn.Sequential(
                # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.InstanceNorm2d(dim),
                nn.GELU(),
                nn.Dropout(down_drop))
            self.lc_block4 = nn.Sequential(
                # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.InstanceNorm2d(dim),
                nn.GELU(),
                nn.Dropout(down_drop))
            self.lc_block5 = nn.Sequential(
                # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.InstanceNorm2d(dim),
                nn.GELU(),
                nn.Dropout(down_drop))

        if self.enable_global_linear:
            self.gl_block1 = nn.Sequential(
                # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
                GaussianConv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
                # nn.InstanceNorm2d(dim) if group_norm_num is None else nn.GroupNorm(group_norm_num, dim),
                nn.GELU(),
                nn.Dropout(down_drop))
            self.gl_block2 = nn.Sequential(
                GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.GELU(),
                nn.Dropout(down_drop))
            self.gl_block5 = nn.Sequential(
                GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
                nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.GELU(),
                nn.Dropout(down_drop))
       
        if self.enable_local_linear:
            self.feature_atten_local = YYX_FA(channels=dim)
        if self.enable_global_linear:
            self.feature_atten_global = YYX_FA(channels=dim, elements=num_elements, initial_biases=glo_ccm_initial_biases)
        self.num_elements = num_elements

    def _forward_impl(self, x, mat):
        """forward，gradient checkpointing"""
        local = None
        returned_glo = None
        out = None

        if self.enable_local_linear:
            l_x1 = self.lc_block1(x)
            l_x2 = self.lc_block2(l_x1)
            l_x3 = self.lc_block3(l_x2)
            l_x4 = self.lc_block4(l_x3)
            d_x1 = self.lc_block5(l_x4+l_x3+l_x2+l_x1) # [bs, 32, H, W]
            local = self.feature_atten_local(d_x1, mat) # [bs, 12, H, W]

        if self.enable_global_linear:
            g_x1 = self.gl_block1(x)
            g_x2 = self.gl_block2(g_x1)
            g_x3 = self.gl_block2(g_x2)
            g_x4 = self.gl_block2(g_x3)
            d_x2 = self.gl_block5(g_x4+g_x3+g_x2+g_x1) # [bs, 32, H, W]
            glo_ccm_mat = torch.concat((
                mat[..., 0:1],
                (mat[..., 1:2] + mat[..., 3:4])/2,
                mat[..., 2:3],
            ), dim=1)
            glo = self.feature_atten_global(d_x2, glo_ccm_mat) # [bs, self.num_elements, H, W]
            returned_glo = glo

            if self.num_elements == 9:
                B, _, H, W = glo.shape
                glo_3x3 = glo.permute(0, 2, 3, 1).reshape(B, H, W, 3, 3) # [b, h, w, 3, 3]
                if self.constrain_largeEqual_identity:
                    glo_diag = torch.diagonal(glo_3x3, dim1=-2, dim2=-1)
                    glo_offdiag = glo_3x3 - torch.diag_embed(glo_diag)
                    glo_3x3 = torch.diag_embed(1.0 + soft_clamp_min0(glo_diag)) + glo_offdiag
                returned_glo = glo_3x3.reshape(B, H, W, 9).permute(0, 3, 1, 2)
                if local is not None:
                    local_3x4 = local.permute(0, 2, 3, 1).reshape(B, H, W, 3, 4) # [b, h, w, 3, 4]
                    out = glo_3x3 @ local_3x4
                    out = out.reshape(B, H, W, 12).permute(0, 3, 1, 2)
                else:
                    out = returned_glo
            elif self.num_elements == 12:
                out = glo + local if local is not None else glo # [bs, 12, H, W]

        if out is None:
            out = local
        return out, returned_glo, local

    def forward(self, x, mat):
        # # [] forward
        # return self._forward_impl(x, mat)
        
        # [3] gradient checkpointing: ，，
        if (self.use_grad_checkpoint and self.training and
                self.enable_local_linear and self.enable_global_linear):
            return grad_checkpoint(self._forward_impl, x, mat, use_reentrant=False)
        return self._forward_impl(x, mat)


class SFTLayer(nn.Module):
    def __init__(self, dim, drop=0.1):
        super(SFTLayer, self).__init__()
        self.SFT_scale0 = nn.Sequential(nn.Linear(1, dim//2), nn.Dropout(drop))
        self.SFT_scale1 = nn.Sequential(nn.Linear(dim//2, dim), nn.Dropout(drop))
        self.SFT_shift0 = nn.Sequential(nn.Linear(1, dim//2), nn.Dropout(drop))
        self.SFT_shift1 = nn.Sequential(nn.Linear(dim//2, dim), nn.Dropout(drop))

    def forward(self, x, env):
        # x[0]: fea; x[1]: cond
        scale = self.SFT_scale1(F.leaky_relu(self.SFT_scale0(env), 0.1, inplace=True)).unsqueeze(2).unsqueeze(2)
        shift = self.SFT_shift1(F.leaky_relu(self.SFT_shift0(env), 0.1, inplace=True)).unsqueeze(2).unsqueeze(2)
        return x * (scale + 1) + shift
    
class Downsample_SFT(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(Downsample_SFT, self).__init__()
        self.down = nn.Sequential(
                                # nn.Conv2d(in_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False),
                                  GaussianConv2d(in_dim, out_dim, kernel_size=3, stride=1, padding=1, bias=False),
                                  nn.InstanceNorm2d(out_dim),
                                  nn.GELU())
        self.sft0 = SFTLayer(dim=out_dim)
        
    def forward(self, x, env):
        x = self.down(x)
        x = self.sft0(x, env)
        return x # return a tuple containing features and conditions


# ，
class GaussianConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, sigma: float = 1, stride: int = 1, padding: int = 0, bias=False):
        super(GaussianConv2d, self).__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.stride = stride
        self.padding = padding

        # 
        kernel = gaussian_kernel(kernel_size, sigma)

        # （）
        # ，
        self.weight = nn.Parameter(data=kernel.unsqueeze(0).unsqueeze(0).repeat(out_channels, in_channels, 1, 1), requires_grad=True)
        self.bias = nn.Parameter(torch.zeros(out_channels), requires_grad=bias) # 

    def forward(self, x):
        # nn.Conv2d
        return nn.functional.conv2d(x, self.weight, self.bias, stride=self.stride, padding=self.padding)


class Linear(nn.Linear):
    """ Simplified fully-connected layer."""

    def __init__(self, in_features: int, out_features: int, *,
                 bias: bool = True, init_weights = nn.init.xavier_normal_,
                 device=None, dtype=None):
        super().__init__(in_features, out_features, bias=bias, device=device, dtype=dtype)
        init_weights(self.weight)

class Color_Level_Process_v2(nn.Module):
    def __init__(self, num_level=4, c_feats=64, n_colors=3, 
                 pooling_size=16, n_table=17, dim=64, down_drop=0.2):
        super().__init__()
        
        self.num_level = num_level
        self.register_buffer(
            'lum_weights',
            torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1),
            persistent=False)

        self.lut3d_generator = LUT3DGenerator(n_colors, n_table, c_feats, n_ranks=4, return_loss=False)

        self.adaptive_avg_pool = nn.AdaptiveAvgPool1d(output_size=pooling_size)
        
        fc_dim = pooling_size * c_feats
        self.shared_fc = nn.ModuleList([nn.Linear(pooling_size, 1)])
       
        self.relu = nn.ReLU()
        self.means = nn.Sequential(nn.Linear(c_feats, 3), nn.Sigmoid())
        self.alpha = nn.Parameter(torch.FloatTensor([0.3]), requires_grad=True)
        self.gamma_max = nn.Parameter(torch.FloatTensor([2.2]), requires_grad=False)

        self.hyper_channels = 64
        self.embed_expstime = Linear(15, self.hyper_channels) # exposure time
        self.embed_senstvty = Linear(15, self.hyper_channels) # sensitivity
        self.embednet = torch.nn.Sequential(
            nn.ELU(inplace=True), Linear(self.hyper_channels, self.hyper_channels, 
                            init_weights=lambda x: nn.init.xavier_normal_(x, 0.1)),)

    def forward(self, imgs, fea, iso=None, exp_time=None):
        b, c, h, w = imgs.shape
        Lum = (imgs * self.lum_weights).sum(dim=1, keepdim=True)
        intervals = torch.linspace(
            0, 1, steps=(self.num_level + 1), device=imgs.device) # 
        intervals = intervals ** 2
        labels = torch.bucketize(Lum, intervals) - 1
        labels = torch.clamp(labels, min=0, max=self.num_level-1)
        
        img_list, mn_list = multi_apply(
                self._pixel_manipulate_single,
                torch.unbind(imgs, dim=0),
                torch.unbind(fea, dim=0),
                torch.unbind(labels, dim=0),
                torch.unbind(Lum, dim=0),
                )
        
        img = torch.stack([t[0] for t in img_list], dim=0)
        loss_mn = torch.mean(torch.stack(mn_list), dim=0)

        return img, loss_mn
    
    def _pixel_manipulate_single(self, img, f_map, lv_map, Lum):
        """Implement color manipulate to image with different levels
        Args:
            img (Tensor): Input images with shape (3, H, W).
            f_map (Tensor): Downsampling features with shape (C, H', W').
            lv_map (Tensor): Luminance level map with shape (3, H, W)
            lum_in(Tensor): Orignal luminance map with shape (1, H, W)
            lum_out(Tensor): Log luminance map with shape (1, H, W)
            level(Tensor): camera level parameters (1)
        """
        device = img.device
        img = torch.clamp(img, 1e-5, 1-(1e-5))
        # out_map = img.clone()
        for value in range(self.num_level):
            # ， index map `value` 
            mask = (lv_map == value).squeeze(0) # 

            # 
            if mask.any(): # 
                ex_feat = f_map[:, mask] # 
                ex_feat = ex_feat.unsqueeze(0) # 
                # 
                ex_feat = self.adaptive_avg_pool(ex_feat) # (b c pixel)
                for fc in self.shared_fc:
                    ex_feat = fc(ex_feat) # (1, 64, 1)
                ex_feat = ex_feat.squeeze(2) # (1, 64)

                pixels = img[:, mask]
                mask_shape = pixels.shape
                pixels = pixels.unsqueeze(0) # (1, 3, n)
                
                lum_in = Lum
                lum_out = lum_in ** (1/2.2)
                lums_in = lum_in[:, mask]
                lums_out = lum_out[:, mask]
                mean = self.means(ex_feat)
                # gamma = torch.min(self.gamma_max, self.alpha/mean).unsqueeze(2)
                gamma = mean.unsqueeze(2)
                pixels = lums_out * (pixels/lums_in)**gamma # # (1, 3, n)
                pixels = torch.clamp(pixels, 1e-5, 1-(1e-5))

                lut3d, mn = self.lut3d_generator(ex_feat, value) 

                pixels = pixels.unsqueeze(2)
                pixels3d = lut_transform(pixels, lut3d).squeeze(2)
                # pixels = pixels + pixels3d
                pixels = pixels3d # (1, 3, n)
               
                pixels = torch.clamp(pixels, 1e-5, 1-(1e-5))

                # f_map
                img[:, mask] = pixels.view(mask_shape) # 
                # out_map[:, mask] = pixels.view(mask_shape)
        return [img], mn
    
    def get_time_embed(self, t, device, dim=32):
        half_dim = dim/2
        #-9.210340371976184 = -math.log(10000)
        e = torch.arange(half_dim) * -9.210340371976184 / half_dim
        e = e.exp().to(device) * t

        #[160+160] -> [320] -> [1, 320]
        e = torch.cat([e.cos(), e.sin()]).unsqueeze(dim=0)
        return e
    
    def get_embedding(self, fea, iso, exp_time):
        embed: torch.Tensor
        embed = 0
        embed = embed + self.embed_expstime(embed_exposure_time(exp_time))
        embed = embed + self.embed_senstvty(embed_sensitivity(iso))
        embed = self.embednet(embed)
        fea = fea + embed.view(embed.shape + (1, 1)) 
        return fea


class LUT3D(nn.Module):
    r"""The 3DLUT generator module.

    Args:
        n_colors (int): Number of input color channels.
        n_vertices (int): Number of sampling points along each lattice dimension.
        n_feats (int): Dimension of the input image representation vector.
        n_ranks (int): Number of ranks (or the number of basis LUTs).
    """

    def __init__(self, n_colors, n_vertices, n_ranks, n_feats=108) -> None:
        super().__init__()
        self.adaptive_avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.layer = nn.Linear(n_feats, n_feats//2)
        # h0
        self.weights_generator = nn.Linear(n_feats//2, n_ranks)
        # h1
        self.basis_luts_bank = nn.Linear(
            n_ranks, n_colors * (n_vertices ** n_colors), bias=False)
        
        self.relu = torch.nn.ReLU()
        self.n_colors = n_colors
        self.n_vertices = n_vertices
        self.n_feats = n_feats
        self.n_ranks = n_ranks

        dim = n_vertices
        self.register_buffer(
            'weight_r',
            torch.ones(3, dim, dim, dim - 1, dtype=torch.float),
            persistent=False)
        self.weight_r[:,:,:,(0,dim-2)] *= 2.0
        self.register_buffer(
            'weight_g',
            torch.ones(3, dim, dim - 1, dim, dtype=torch.float),
            persistent=False)
        self.weight_g[:,:,(0,dim-2),:] *= 2.0
        self.register_buffer(
            'weight_b',
            torch.ones(3, dim - 1, dim, dim, dtype=torch.float),
            persistent=False)
        self.weight_b[:,(0,dim-2),:,:] *= 2.0

        self.init_weights()

    def init_weights(self):
        r"""Init weights for models.

        For the mapping f (`backbone`) and h (`lut_generator`), we follow the initialization in
            [TPAMI 3D-LUT](https://github.com/HuiZeng/Image-Adaptive-3DLUT).

        """
        nn.init.ones_(self.weights_generator.bias)
        identity_lut = torch.stack([
            torch.stack(
                torch.meshgrid(*[torch.arange(self.n_vertices) for _ in range(self.n_colors)]),
                dim=0).div(self.n_vertices - 1).flip(0),
            *[torch.zeros(
                self.n_colors, *((self.n_vertices,) * self.n_colors)) for _ in range(self.n_ranks - 1)]
            ], dim=0).view(self.n_ranks, -1)
        # identity_lut = torch.stack([
        # *[torch.zeros(
        # self.n_colors, *((self.n_vertices,) * self.n_colors)) for _ in range(self.n_ranks)]
        # ], dim=0).view(self.n_ranks, -1)
        self.basis_luts_bank.weight.data.copy_(identity_lut.t())

    def forward(self, dx):
        # dx = self.adaptive_avg_pool(dx).flatten(2)
        # x = self.layer(dx).squeeze(2)
        x = self.adaptive_avg_pool(dx).flatten(1)
        x = self.layer(x)
        weights = self.weights_generator(x)
        luts = self.basis_luts_bank(weights)
        luts = luts.view(x.shape[0], -1, *((self.n_vertices,) * self.n_colors))
    
        return luts


class Matrix_Predictor_v3(nn.Module):
    def __init__(self, dim=32, num_heads=1, qkv_bias=True, qk_scale=None, down_drop=0.2, attn_drop=0., proj_drop=0., head_drop=0.):
        super().__init__()
        self.fe_block1 = nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.fe_block2 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.fe_block3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.fe_block4 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.fe_block5 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.fe_block6 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.fe_block7 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)

        self.ds1 = nn.Conv2d(in_channels=4, out_channels=4, kernel_size=6, stride=4, padding=1)
        self.ds2 = nn.Conv2d(in_channels=4, out_channels=4, kernel_size=6, stride=4, padding=1)
        
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        # Query Adaptive Learning (QAL)
        # self.q = nn.Parameter(torch.rand((1, 9 + 1, dim)), requires_grad=True)
        self.q = nn.Linear(1, dim)
     
        self.pooling = nn.AvgPool2d(kernel_size=16, stride=16)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.down = nn.Linear(dim, 1)

        self.feature_atten1 = FA(channels=dim)
        self.softmax = nn.Softmax(dim=2)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

        # self.merge = ScaleAwareFeatureAggregation(channels=12)
    
    def forward(self, x, mat):
        ds_x = self.ds1(x)
        ds_x = self.ds2(ds_x)

        m_x1 = self.fe_block1(x)
        m_x2 = self.fe_block2(m_x1)
        m_x3 = self.fe_block3(m_x2)
        m_x4 = self.fe_block4(m_x3)
        m_x5 = self.fe_block5(m_x4)
        m_x6 = self.fe_block6(m_x5)
        d_x1 = self.fe_block7(m_x6+m_x5+m_x4+m_x3+m_x2+m_x1)

        m_ds1 = self.fe_block1(ds_x)
        m_ds2 = self.fe_block2(m_ds1)
        m_ds3 = self.fe_block3(m_ds2)
        m_ds4 = self.fe_block4(m_ds3)
        m_ds5 = self.fe_block5(m_ds4)
        m_ds6 = self.fe_block6(m_ds5)
        d_x2 = self.fe_block7(m_ds6+m_ds5+m_ds4+m_ds3+m_ds2+m_ds1)

        local = self.feature_atten1(d_x1, mat)

        d_x = d_x2.flatten(2).transpose(1, 2) # (4 988 64)
        B, N, C = d_x.shape
        k = self.k(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 988 64)
        v = self.v(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 988 64)

        q_input = mat.flatten(1).unsqueeze(2) # (4 12 1)
        q = self.sigmoid(self.q(q_input.unsqueeze(2))) # (4 12 1 64)
        q = q.view(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 12 64)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale # (4 1 12 988)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        glo = (attn @ v).transpose(1, 2).reshape(B, 12, C) # (4 12 64)
        glo = self.proj(glo)
        glo = self.proj_drop(glo) # 4 12 64

        glo = self.down(glo).squeeze(2)
       
        glo = glo.unsqueeze(2).unsqueeze(2)

        out = glo + local
        return out

    

class ScaleAwareFeatureAggregation(nn.Module):
    """
      ScaleAwareFeatureAggregation happens in five steps

      1 : Downgrade the size of two feature maps.
      2 : Converts the feature maps into query and key representaions.
      3 : Concats the downgraded features and divide it into blocks.
      4 : Performs Multi-Head Attention.
      5 : Aggregates and outputs the enhanced representation

    """
    def __init__(self, channels):
        super().__init__()

        self.mult_scale_heads = 3

        self.query_conv1 = nn.Conv2d(in_channels = channels , out_channels = 96 , kernel_size=5, stride=1, padding=2, groups=3)
        # self.query_conv2 = nn.Conv2d(in_channels=channels, out_channels=96, kernel_size=6, stride=4, padding=1)
        self.key_conv = nn.Conv2d(in_channels = channels , out_channels = 96, kernel_size=1, stride=1, groups=3)
        self.downsample = nn.Conv2d(in_channels = 96, out_channels = channels, kernel_size=1, stride=1, padding=0, groups=3)

    def forward(self, x, quarter_scale_x):
        """ 
        Args : 
            x: a list of, feature map in (C, H, W) format.
            quarter_scale_x: a list of, quarter scale feature map in (C, H/4, W/4) format.

        Returns :
            aggregated_enhanced_representation : enhanced aggregated feature representations of
                                                 two feature maps from different scales.
                                                 a list of, enhanced features in (C, H, W)
        """
        orig_x = x
        # Key Query Generation
        x = self.query_conv1(x)
        # x = self.query_conv2(x)
        quarter_scale_x = self.key_conv(quarter_scale_x)
        batch_size, C, roi_h, roi_w = x.size()
        quarter_scale_x = quarter_scale_x.repeat(1, 1, roi_h, roi_w)
        x = x.view(batch_size, 1, C, roi_h, roi_w)
        quarter_scale_x = quarter_scale_x.view(batch_size, 1, C, roi_h, roi_w)

        x = torch.cat((x, quarter_scale_x), dim=1)
        batch_size, img_n, _, roi_h, roi_w = x.size()

        # Calculating the number of attention blocks
        x_embed = x
        c_embed = x_embed.size(2)

        # Performing multi-head attention
        # (img_n, num_attention_blocks, C / num_attention_blocks, H, W)
        x_embed = x_embed.view(batch_size, img_n, self.mult_scale_heads, -1, roi_h,
                               roi_w)
        # (1, roi_n, num_attention_blocks, C / num_attention_blocks, H, W)
        target_x_embed = x_embed[:, [0]]
        # (batch_size, img_n, num_attention_blocks, 1, H, W)
        ada_weights = torch.sum(
            x_embed * target_x_embed, dim=3, keepdim=True) / (
                float(c_embed / self.mult_scale_heads)**0.5)
        # (batch_size, img_n, num_attention_blocks, C / num_attention_blocks, H, W)
        ada_weights = ada_weights.expand(-1, -1, -1,
                                         int(c_embed / self.mult_scale_heads),
                                         -1, -1).contiguous()
        ada_weights = ada_weights.view(batch_size, img_n, c_embed, roi_h, roi_w)
        ada_weights = ada_weights.softmax(dim=1)

        # Aggregation and generation of enhanced representation
        x = (x * ada_weights).sum(dim=1)
        # upsample = nn.UpsamplingBilinear2d((orig_x.size()[-2], orig_x.size()[-1]))
        # aggregated_feature = upsample(x)
        # aggregated_enhanced_representation = orig_x + aggregated_feature
        aggregated_enhanced_representation = self.downsample(x)
        return aggregated_enhanced_representation


class Color_Level_Process_v3(nn.Module):
    def __init__(self, number_f=32):
        super().__init__()
        self.e_conv1 = nn.Conv2d(3,number_f,3,1,1,bias=True) 
        self.e_conv2 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv3 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv4 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv5 = nn.Conv2d(number_f,24,3,1,1,bias=True) 
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()

        self.drop = nn.Dropout(0.1)
        

    def forward(self, imgs):
        x1 = self.relu(self.e_conv1(imgs))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x_r = self.e_conv5(x1+x2+x3+x4) # [bs, 24, H, W]
        # x_r = self.drop(x_r)
        # x_r = self.tanh(x_r)
        r1, r2, r3 = torch.split(x_r, 8, dim=1)
        r1 = r1.softmax(dim=1) # [bs, 8, H, W]
        r2 = r2.softmax(dim=1) # [bs, 8, H, W]
        r3 = r3.softmax(dim=1) # [bs, 8, H, W]

        # bais = self.bais(x_r)
        # outs = embed_nonlinear_channel(imgs, [r1, r2, r3])
        # imgs = (imgs + outs).clip(0, 1)

        # outs = embed_nonlinear_channel_nores(imgs, [r1, r2, r3])
        # imgs = outs.clip(0, 1)
        # imgs = (imgs + outs).clip(0, 1)
        

        outs = Tayler_res(imgs, [r1, r2, r3])
        imgs = (imgs + outs).clip(0, 1)
        # imgs = (imgs + outs + bais).clip(0, 1)

        return imgs, [r1, r2, r3], outs


class YYXColor_Level_Process_gamma(nn.Module):
    def __init__(self, number_f=32, input_channels=3,
                 weight_func=None, concate_features=None,
                 pred_map_channels=3,
                 continuous_gamma=False,
                 gamma_min=1e-6,
                 gamma_max=5.0,
                 ):
        super().__init__()
        self.continuous_gamma = continuous_gamma # gammamap，gamma
        
        self.e_conv1 = nn.Conv2d(input_channels,number_f,3,1,1,bias=True) 
        self.e_conv2 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv3 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv4 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        if self.continuous_gamma:
            self.e_conv5 = nn.Conv2d(number_f, pred_map_channels, 3,1,1,bias=True) 
            # self.e_conv52.2
            # nn.init.constant_(self.e_conv5.bias, 2.2) # 
            nn.init.constant_(self.e_conv5.bias, -0.225) # 
        else:
            self.e_conv5 = nn.Conv2d(number_f, pred_map_channels*len(weight_func)*8, 3,1,1,bias=True) 
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        self.drop = nn.Dropout(0.1)
        self.len_concate_features = len(concate_features)
        self.weight_func = weight_func
        self.pred_map_channels = pred_map_channels # 3rgb，1rgb
        self.gamma_min = gamma_min
        self.gamma_max = gamma_max


    def forward(self, imgs, use_res_flag=True):
        x1 = self.relu(self.e_conv1(imgs))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x_r = self.e_conv5(x1+x2+x3+x4) # [bs, 24, H, W] / [bs, pred_map_channels, H, W]
        # x_r = self.drop(x_r)
        # x_r = self.tanh(x_r)
        
        rgb_imgs = imgs[:, :3, :, :] # rgb，
        if self.continuous_gamma:
            # === : softplusx_r，**(1 / x_r) ===
            # # loss=nan，
            # beta = 50.0
            # x_r = F.softplus(beta * x_r) / beta + 1e-6
            # =================
            
            # ----- ：sigmoid0～1，scale ----
            x_r = F.sigmoid(x_r) * (self.gamma_max - self.gamma_min) + self.gamma_min
            # --------------------------------------------------------------
            
            outs = rgb_imgs ** (1 / x_r)
            
            if self.pred_map_channels == 1:
                weights = [x_r, x_r, x_r]
            elif self.pred_map_channels == 3:
                weights = [x_r[:, 0:1], x_r[:, 1:2], x_r[:, 2:3]]
        else:
            if self.pred_map_channels == 3:
                r1, r2, r3 = torch.split(x_r, len(self.weight_func)*8, dim=1)
                r1 = r1.softmax(dim=1) # [bs, 8, H, W]
                r2 = r2.softmax(dim=1) # [bs, 8, H, W]
                r3 = r3.softmax(dim=1) # [bs, 8, H, W]
                weights = [r1, r2, r3]
            elif self.pred_map_channels == 1:
                r = x_r.softmax(dim=1) # [bs, 8, H, W]
                weights = [r, r, r]

            outs = Tayler_res_gamma(rgb_imgs, weights, self.weight_func)
        if use_res_flag:
            imgs = (rgb_imgs + outs) #.clip(0, 1)
        else:
            imgs = outs #.clip(0, 1)

        return imgs, weights, outs

# YCbCr，CbCr
class YYX_YChannel_Process_gamma(nn.Module):
    def __init__(self, number_f=32, input_channels=3,
                 weight_func=None, concate_features=None):
        super().__init__()
        self.e_conv1 = nn.Conv2d(input_channels,number_f,3,1,1,bias=True) 
        self.e_conv2 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv3 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv4 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv5 = nn.Conv2d(number_f, 1*len(weight_func)*8, 3,1,1,bias=True) 
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()
        self.drop = nn.Dropout(0.1)
        self.len_concate_features = len(concate_features)
        self.weight_func = weight_func
        

    def forward(self, imgs, use_res_flag=True):
        x1 = self.relu(self.e_conv1(imgs))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x_r = self.e_conv5(x1+x2+x3+x4) # [bs, 24, H, W]
        # x_r = self.drop(x_r)
        # x_r = self.tanh(x_r)
        r1 = x_r.softmax(dim=1) # [bs, 8, H, W]

        y_imgs = imgs[:, 0:1, :, :] # [bs, 1, H, W] y，，CbCr
        outs = Tayler_res_gamma(y_imgs, [r1], self.weight_func) # [bs, 1, H, W]
        outs = outs.clip(0, 1)
        if use_res_flag:
            y_imgs = (y_imgs + outs).clip(0, 1)
        else:
            y_imgs = outs.clip(0, 1)
        imgs = torch.cat([y_imgs, imgs[:, 1:, :, :]], dim=1) # [bs, 3, H, W]
        return imgs, [r1], outs


class YYX_YChannel_Process_polynomial(nn.Module):
    def __init__(self, number_f=32):
        super().__init__()
        self.e_conv1 = nn.Conv2d(3,number_f,3,1,1,bias=True) 
        self.e_conv2 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv3 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv4 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv5 = nn.Conv2d(number_f,8,3,1,1,bias=True) 
        self.relu = nn.ReLU(inplace=True)
        self.tanh = nn.Tanh()

        self.drop = nn.Dropout(0.1)
        

    def forward(self, imgs):
        x1 = self.relu(self.e_conv1(imgs))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        x_r = self.e_conv5(x1+x2+x3+x4) # [bs, 8, H, W]
        # x_r = self.drop(x_r)
        # x_r = self.tanh(x_r)
        r = x_r.softmax(dim=1) # [bs, 8, H, W]

        # bais = self.bais(x_r)
        # outs = embed_nonlinear_channel(imgs, [r1, r2, r3])
        # imgs = (imgs + outs).clip(0, 1)

        # outs = embed_nonlinear_channel_nores(imgs, [r1, r2, r3])
        # imgs = outs.clip(0, 1)
        # imgs = (imgs + outs).clip(0, 1)
        
        y_channel = imgs[:, 0:1, :, :]
        embed = torch.cat([
            torch.zeros_like(y_channel),
            (y_channel - y_channel ** 2),
            (y_channel ** 3) - 3 * (y_channel ** 2) + 2 * y_channel,
            -(y_channel ** 4) + 4 * y_channel**3 - 6*y_channel**2 + 3*y_channel,
            -6*(y_channel ** 5) + 15 * y_channel**4 - 10* y_channel**3 +y_channel,
            -1.2 * (y_channel**6) + 3.0 * y_channel**5 -2.4*y_channel**4 + 0.6* y_channel,
            -1.344*y_channel**7 + 3.36*y_channel**6 - 2.688*y_channel**5 + 0.672*y_channel ,
            -12*y_channel**8+48*y_channel **7-60*y_channel **6+24*y_channel **5 ,
            ], dim=1) # [bs, 8, H, W]
        out = (embed * r).sum(dim=1, keepdim=True)
        out = out.clip(0, 1)

        imgs = torch.cat([out, imgs[:, 1:, :, :]], dim=1).clip(0, 1) # [bs, 3, H, W]
        return imgs, [r], out

class Color_Level_Process_v4(nn.Module):
    def __init__(self, number_f=32):
        super().__init__()
        self.e_conv1 = nn.Conv2d(3,number_f,3,1,1,bias=True) 
        self.e_conv2 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv3 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv4 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv5 = nn.Conv2d(number_f,24,3,1,1,bias=True) 
        self.relu = nn.ReLU(inplace=True)

        self.bais = nn.Conv2d(24,3,3,1,1,bias=True,groups=3)

    def forward(self, imgs):
        x1 = self.relu(self.e_conv1(imgs))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x1+x2))
        x4 = self.relu(self.e_conv4(x1+x2+x3))
        x_r = self.e_conv5(x1+x2+x3+x4)
        r1, r2, r3 = torch.split(x_r, 8, dim=1)
        bais = self.bais(x_r)

        # outs = Tayler_res(imgs, [r1, r2, r3])
        outs = Tayler(imgs, [r1, r2, r3])

        imgs = (imgs + outs+ bais).clip(0, 1)

        # imgs = (imgs + outs).clip(0, 1)

        return imgs
    

class Zero_DCE(nn.Module):
    def __init__(self, number_f=32):
        super().__init__()
        self.e_conv1 = nn.Conv2d(3,number_f,3,1,1,bias=True) 
        self.e_conv2 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv3 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv4 = nn.Conv2d(number_f,number_f,3,1,1,bias=True) 
        self.e_conv5 = nn.Conv2d(number_f*2,number_f,3,1,1,bias=True) 
        self.e_conv6 = nn.Conv2d(number_f*2,number_f,3,1,1,bias=True) 
        self.e_conv7 = nn.Conv2d(number_f*2,24,3,1,1,bias=True) 
        self.relu = nn.ReLU(inplace=True)
        self.bais = nn.Conv2d(24,3,3,1,1,bias=True,groups=3)

    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
		# p1 = self.maxpool(x1)
        x2 = self.relu(self.e_conv2(x1))
		# p2 = self.maxpool(x2)
        x3 = self.relu(self.e_conv3(x2))
		# p3 = self.maxpool(x3)
        x4 = self.relu(self.e_conv4(x3))

        x5 = self.relu(self.e_conv5(torch.cat([x3,x4],1)))
		# x5 = self.upsample(x5)
        x6 = self.relu(self.e_conv6(torch.cat([x2,x5],1)))

        x_r = F.tanh(self.e_conv7(torch.cat([x1,x6],1)))
        r1,r2,r3,r4,r5,r6,r7,r8 = torch.split(x_r, 3, dim=1)


        x = x + r1*(torch.pow(x,2)-x)
        x = x + r2*(torch.pow(x,2)-x)
        x = x + r3*(torch.pow(x,2)-x)
        enhance_image_1 = x + r4*(torch.pow(x,2)-x)		
        x = enhance_image_1 + r5*(torch.pow(enhance_image_1,2)-enhance_image_1)		
        x = x + r6*(torch.pow(x,2)-x)	
        x = x + r7*(torch.pow(x,2)-x)
        enhance_image = x + r8*(torch.pow(x,2)-x)
        return enhance_image

## AAAI 2024 NILUT
class NILUT(nn.Module):
    """
    Simple residual coordinate-based neural network for fitting 3D LUTs
    Official code: https://github.com/mv-lab/nilut
    """
    def __init__(self, in_features=3, hidden_features=64, hidden_layers=3, out_features=3, res=True):
        super().__init__()
        
        self.res = res
        self.net = []
        self.net.append(nn.Linear(in_features, hidden_features))
        self.net.append(nn.ReLU())
        
        for _ in range(hidden_layers):
            self.net.append(nn.Linear(hidden_features, hidden_features))
            self.net.append(nn.Tanh())
        
        self.net.append(nn.Linear(hidden_features, out_features))
        if not self.res:
            self.net.append(torch.nn.Sigmoid())
        
        self.net = nn.Sequential(*self.net)
    
    def forward(self, intensity):
        x = intensity.permute(0,2,3,1)
        output = self.net(x)
        if self.res:
            output = output + x
            output = torch.clamp(output, 0.,1.)
        return output.permute(0,3,1,2)



class Level(nn.Module):
    def __init__(self, dim_lev=32):
        super().__init__()
        # self.level = nn.Sequential(
        # CustomLinear(2, dim_lev, bias=False),
        # CustomLinear(dim_lev, dim_lev, bias=False),
        # CustomLinear(dim_lev, 4, bias=False))
        self.e_conv1 = nn.Conv2d(3,dim_lev,3,1,1,bias=True) 
        self.e_conv2 = nn.Conv2d(dim_lev,dim_lev,3,1,1,bias=True) 
        self.e_conv3 = nn.Conv2d(dim_lev,dim_lev,3,1,1,bias=True)
        self.e_conv4 = nn.Conv2d(dim_lev,3,3,1,1,bias=True) 
        # nn.init.constant_(self.e_conv1.weight, 0) # 0
        # nn.init.constant_(self.e_conv1.bias, 0) # 0
        # nn.init.constant_(self.e_conv2.weight, 0) # 0
        # nn.init.constant_(self.e_conv2.bias, 0) # 0
        # nn.init.constant_(self.e_conv3.weight, 0) # 0
        # nn.init.constant_(self.e_conv3.bias, 0) # 0
        self.relu = nn.ReLU()
        self.tanh = nn.Tanh()

    def forward(self, imgs, level):
        # level = embed_level(level)
        # level = self.level(level)
        # imgs = imgs + imgs * level.unsqueeze(2).unsqueeze(3)
        x1 = self.relu(self.e_conv1(imgs))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.e_conv4(x3)

        return x4

# 
class CustomConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs):
        super(CustomConv2d, self).__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        # ,
        nn.init.uniform_(self.weight, 0, 1)
        self.weight.data = self.weight.data / self.weight.data.sum(dim=1, keepdim=True)

    def forward(self, x):
        return super(CustomConv2d, self).forward(x)


class CustomLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super(CustomLinear, self).__init__(*args, **kwargs)
        self.reset_parameters()

    def reset_parameters(self):
        # 
        nn.init.uniform_(self.weight, 0, 1) # 
        self.weight.data = self.weight.data / self.weight.data.sum(dim=1, keepdim=True) # 
        if self.bias is not None:
            nn.init.zeros_(self.bias) # 

    def forward(self, x):
        return super(CustomLinear, self).forward(x) # forward 

class FA(nn.Module):

    """
      FA happens in five steps

      2 : Converts the feature maps into query and key representaions.
      3 : Concats the downgraded features and divide it into blocks.
      4 : Performs Multi-Head Attention.
      5 : Aggregates and outputs the enhanced representation

    """
    def __init__(self, channels, elements=12):
        super().__init__()
        self.mult_scale_heads = 8
        self.elements = elements
        self.q = nn.Conv2d(in_channels=channels, out_channels=elements , kernel_size=1, stride=1)
        self.proj = nn.Sequential(nn.Linear(1, 32),
                                  nn.Linear(32, 8))
        self.sigmoid = nn.Sigmoid()
        self.k = nn.Linear(1, channels)
        self.v = nn.Linear(1, channels)
        self.ada_drop = nn.Dropout(0.1)
        self.lc_drop = nn.Dropout(0.1)
        # self.qg = nn.Linear(1, channels)
        # self.proj_g = nn.Linear(channels, 1)
        # self.channel = nn.Linear(channels, channels)

    def forward(self, x, q_input):
        """ 
        Args : 
            x: a list of, feature map in (B, C, H, W) format.
            q_input: in (B, 12, 1) format.
        Returns :
            q is x
            k, v is q_input
        """
        B, C, H, W = x.size()
        q_input = q_input.flatten(1).unsqueeze(2) # (4 12 1)
        # Key Query Generation
        q = self.q(x) # (B, 12, H, W)
        k = self.k(q_input) # (batch_size, 12, C)
        v = self.v(q_input) # (B, 12, C)

        # (batch_size, 12, H, W, C)
        q_ = q[:, :, :, :, None] # (B, 12, H, W) --> (B, 12, H, W, 1)
        k_ = k[:, :, None, None, :] # (B, 12, C) --> (B, 12, 1, 1, C)
        v_ = v[:, :, None, None, :] # (B, 12, C) --> (B, 12, 1, 1, C)

        # (batch_size, 1, H, W, C)
        ada_weights = torch.sum(
            q_ * k_, dim=1, keepdim=True) / (float(self.elements)**0.5) # (B, 1, H, W, C)
        ada_weights = ada_weights.softmax(dim=4) # (B, 1, H, W, C)
        ada_weights = self.ada_drop(ada_weights) # (B, 1, H, W, C)
        # (batch_size, 12, H, W)
        local = (v_ * ada_weights).sum(dim=4) # (B, 12, H, W)

        # TODO： 4，dropout？FA
        local = local.unsqueeze(-1) # (B, 12, H, W, 1)
        local = self.proj(local) # (B, 12, H, W, 8)
        local = self.lc_drop(local) # (B, 12, H, W, 8)
        local = local.sum(dim=-1) # (B, 12, H, W)

        return local


class YYX_FA(nn.Module):

    """
      FA happens in five steps

      2 : Converts the feature maps into query and key representaions.
      3 : Concats the downgraded features and divide it into blocks.
      4 : Performs Multi-Head Attention.
      5 : Aggregates and outputs the enhanced representation

    """
    def __init__(self, channels, elements=12, initial_biases=None):
        super().__init__()
        self.mult_scale_heads = 8
        self.elements = elements
        self.q = nn.Conv2d(in_channels=channels, out_channels=elements , kernel_size=1, stride=1)

        self.sigmoid = nn.Sigmoid()
        self.k = nn.Linear(1, channels)
        self.v = nn.Linear(1, channels)
        self.ada_drop = nn.Dropout(0.1)
        
        # bias
        self.use_custom_bias = initial_biases is not None
        
        # # [ proj] v0 Linear(1→32→8)，5D，
        self.proj = nn.Sequential(nn.Linear(1, 32, bias=True),
                                  nn.GELU(),
                                  nn.Linear(32, 8, bias=not self.use_custom_bias))
        self.lc_drop = nn.Dropout(0.1)

        # [2] grouped 1x1 Conv2d Linear，5D，
        # self.proj = nn.Sequential(
        # nn.Conv2d(elements, elements * 4, kernel_size=1, groups=elements, bias=True),
        # nn.GELU(),
        # nn.Conv2d(elements * 4, elements, kernel_size=1, groups=elements, bias=not self.use_custom_bias),
        # nn.Dropout(0.1),
        # )
        
        # Parameter 
        if self.use_custom_bias:
            # bias 0，
            nn.init.constant_(self.proj[0].bias, 0.0)
            # bias elements 
            assert len(initial_biases) == elements, f"initial_biases {elements}"
            bias_tensor = torch.tensor(initial_biases, dtype=torch.float32).view(1, elements, 1, 1)
            self.channel_bias = nn.Parameter(bias_tensor)
        else:
            # ， None， self.channel_bias 
            self.register_parameter('channel_bias', None)

        
        # # v1
        # self.local_proj = nn.Sequential(
        # nn.Conv2d(self.elements, self.elements, kernel_size=1, bias=True),
        # nn.GELU(),
        # nn.Dropout(0.1),
        # nn.Conv2d(self.elements, self.elements, kernel_size=1, bias=True),
        # )

        # hidden = 4
        # v2
        # self.local_proj = nn.Sequential(
        # nn.Conv2d(self.elements, self.elements * hidden, kernel_size=1, groups=self.elements, bias=True),
        # nn.GELU(),
        # nn.Dropout(0.1),
        # nn.Conv2d(self.elements * hidden, self.elements, kernel_size=1, groups=self.elements, bias=True),
        # )

    def forward(self, x, q_input):
        """ 
        Args : 
            x: a list of, feature map in (B, C, H, W) format.
            q_input: in (B, 12, 1) format.
        Returns :
            q is x
            k, v is q_input
        """
        B, C, H, W = x.size()
        q_input = q_input.flatten(1).unsqueeze(2) # (4 12 1)
        # Key Query Generation
        q = self.q(x) # (B, 12, H, W)
        k = self.k(q_input) # (batch_size, 12, C)
        v = self.v(q_input) # (B, 12, C)

        # [ 5D] ：q_*k_ (B,12,H,W,C) 5D
        # q_ = q[:, :, :, :, None] # (B, 12, H, W) --> (B, 12, H, W, 1)
        # k_ = k[:, :, None, None, :] # (B, 12, C) --> (B, 12, 1, 1, C)
        # v_ = v[:, :, None, None, :] # (B, 12, C) --> (B, 12, 1, 1, C)
        # # (batch_size, 1, H, W, C)
        # ada_weights = torch.sum(
        # q_ * k_, dim=1, keepdim=True) / (float(self.elements)**0.5) # (B, 1, H, W, C)
        # ada_weights = ada_weights.softmax(dim=4) # (B, 1, H, W, C)
        # ada_weights = self.ada_drop(ada_weights) # (B, 1, H, W, C)
        # # (batch_size, 12, H, W)
        # local = (v_ * ada_weights).sum(dim=4) # (B, 12, H, W)

        # # [1 v1 - einsum，，]
        # ada_weights = torch.einsum('behw,bec->bhwc', q, k) / (float(self.elements)**0.5)
        # ada_weights = ada_weights.softmax(dim=-1)
        # ada_weights = self.ada_drop(ada_weights)
        # local = torch.einsum('bhwc,bec->behw', ada_weights, v)

        # [1 v2 - bmm] bmm，cuBLAS
        # q: (B,E,H,W) → (B, HW, E); k: (B,E,C) → (B, E, C)
        # 1: (B, HW, E) @ (B, E, C) = (B, HW, C) ada_weights
        q_flat = q.reshape(B, self.elements, H * W).permute(0, 2, 1) # (B, HW, E)
        ada_weights = torch.bmm(q_flat, k) / (float(self.elements)**0.5) # (B, HW, C)
        ada_weights = ada_weights.softmax(dim=-1) # (B, HW, C)
        ada_weights = self.ada_drop(ada_weights)
        # 2: (B, HW, C) @ (B, C, E) = (B, HW, E) → reshape (B, E, H, W)
        local = torch.bmm(ada_weights, v.permute(0, 2, 1)) # (B, HW, E)
        local = local.permute(0, 2, 1).reshape(B, self.elements, H, W) # (B, E, H, W)
        
        local = local.unsqueeze(-1) # (B, 12, H, W, 1)
        local = self.proj(local) # (B, 12, H, W, 8)
        local = self.lc_drop(local) # (B, 12, H, W, 8)
        local = local.sum(dim=-1) # (B, 12, H, W)

        if self.channel_bias is not None:
            local = local + self.channel_bias

        return local

class CA(nn.Module):
    """
      CA happens in five steps

      2 : Converts the feature maps into query and key representaions.
      3 : Concats the downgraded features and divide it into blocks.
      4 : Performs Multi-Head Attention.
      5 : Aggregates and outputs the enhanced representation

    """
    def __init__(self, channels, elements=12):
        super().__init__()
        self.elements = elements
        self.channels = channels
        self.q = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1, stride=1)
        self.sigmoid = nn.Sigmoid()
        self.k = nn.Linear(1, channels)
        self.v = nn.Linear(1, channels)
        self.ada_drop = nn.Dropout(0.1)

    def forward(self, x, q_input):
        """ 
        Args : 
            x: a list of, feature map in (B, C, H, W) format.
            q_input: in (B, 12, 1) format.
        Returns :
            q is x
            k, v is q_input
        """
        B, C, H, W = x.size()
        q_input = q_input.flatten(1).unsqueeze(2) # (4 12 1)
        # Key Query Generation
        q = self.q(x).permute(0, 2, 3, 1) # (B, H, W, C)
        k = self.k(q_input) # (batch_size, 12, C)

        # (batch_size, 12, H, W, C)
        q_ = q[:, None, :, :, :]
        k_ = k[:, :, None, None, :]

        # (batch_size, 1, H, W, C)
        ada_weights = torch.sum(q_ * k_, dim=-1) / (float(self.channels)**0.5)
        ada_weights = self.sigmoid(ada_weights)

        return ada_weights


class PFA(nn.Module):
    """
      FA happens in five steps

      2 : Converts the feature maps into query and key representaions.
      3 : Concats the downgraded features and divide it into blocks.
      4 : Performs Multi-Head Attention.
      5 : Aggregates and outputs the enhanced representation

    """
    def __init__(self, channels, elements=12):
        super().__init__()
        self.heads = 3
        self.channels = channels
        self.q = nn.Conv2d(in_channels=channels, out_channels=channels , kernel_size=1, stride=1, groups=3)
        self.proj = nn.Conv2d(in_channels=channels, out_channels=elements, kernel_size=1, stride=1, groups=3)
        self.sigmoid = nn.Sigmoid()
        self.k = nn.Linear(4, channels//self.heads)
        self.v = nn.Linear(4, channels//self.heads)
        self.ada_drop = nn.Dropout(0.1)
        self.lc_drop = nn.Dropout(0.1)
        # self.qg = nn.Linear(1, channels)
        # self.proj_g = nn.Linear(channels, 1)
        # self.channel = nn.Linear(channels, channels)

    def forward(self, x, q_input):
        """ 
        Args : 
            x: a list of, feature map in (B, C, H, W) format.
            q_input: in (B, 12, 1) format.
        Returns :
            q is x
            k, v is q_input
        """
        B, C, H, W = x.size()
        q_input = q_input # (4 3 4)
        # Key Query Generation
        q = self.q(x)
        k = self.k(q_input) # (batch_size, 3, 32)
        v = self.v(q_input)

        # (batch_size, 3, 32, H, W)
        q_ = q.view(B, self.heads, C//self.heads, H, W) # (B, 3, 32, H, W)
        k_ = k[:, :, :, None, None]
        v_ = v[:, :, :, None, None]

        # (batch_size, 1, H, W, C)
        ada_weights = (q_ * k_) / (float(self.channels)**0.5)
        ada_weights = self.sigmoid(ada_weights) 
        ada_weights = self.ada_drop(ada_weights)
        local = ada_weights * v_
        # (batch_size, 96, H, W)
        local = local.view(B, C, H, W)
        local = self.proj(local)
        local = self.lc_drop(local)

        return local


class CNM(nn.Module):

    """
      FA happens in five steps

      2 : Converts the feature maps into query and key representaions.
      3 : Concats the downgraded features and divide it into blocks.
      4 : Performs Multi-Head Attention.
      5 : Aggregates and outputs the enhanced representation

    """
    def __init__(self, channels, elements=12):
        super().__init__()
        self.mult_scale_heads = 8
        self.c_embed = channels
        self.k = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1, stride=1)
        self.v = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1, stride=1)
        self.proj = nn.Conv2d(in_channels=channels, out_channels=channels, kernel_size=1, stride=1)
        self.sigmoid = nn.Sigmoid()
        self.q = nn.Linear(1, channels)
        self.ada_drop = nn.Dropout(0.1)
        self.att_drop = nn.Dropout(0.1)

    def forward(self, x, q_input):
        """ 
        Args : 
            x: a list of, feature map in (B, C, H, W) format.
            q_input: in (B, 12, 1) format.
        Returns :
            enhanced_representation : enhanced aggregated feature representations 
            from different scales in (B, C, H, W)
        """
        orig_x = x
        B, C, H, W = x.size()
        q_input = q_input.flatten(1).unsqueeze(2) # (4 12 1)
        # Key Query Generation
        k = self.k(x) # (B, C, H, W)
        v = self.v(x)
        q = self.q(q_input) # (B, 12, C)
       
        # Calculating the number of attention blocks
        k = k.permute(0,2,3,1) # (B, H, W, C)
        v = v.permute(0,2,3,1) # (B, H, W, C)

        # (B, 12, H, W, C)
        k_ = k[:, None, :, :, :]
        v_ = v[:, None, :, :, :]
        q_ = q[:, :, None, None, :]

        # (B, 12, H, W, 1)
        ada_weights = torch.sum(
            k_ * q_, dim=-1, keepdim=True) / (float(self.c_embed)**0.5)
        
        ada_weights = ada_weights.softmax(dim=1) 
        ada_weights = self.ada_drop(ada_weights)
        
        # (batch_size, H, W, C)
        att = (v_ * ada_weights).sum(dim=1).permute(0,3,1,2)
        # (batch_size, C, H, W)
        att = self.proj(att)
        att = self.att_drop(att)

        fea = orig_x + att

        return fea


class LearnableGaussianFilter(nn.Module):
    def __init__(self, kernel_size=5, sigma=1.0, n=32, use_debulr=True):
        super(LearnableGaussianFilter, self).__init__()
        self.n_filters = n
        self.kernel_size = kernel_size
        self.sigma = sigma
        self.weights = nn.Parameter(torch.ones(1, self.n_filters, 1, 1) / self.n_filters) # 
        # 
        self.weight = nn.Parameter(self.create_gaussian_kernel(kernel_size, sigma), requires_grad=True)
        self.use_debulr = use_debulr
        if self.use_debulr:
            self.deweight = self.create_deblur_kernel()
            self.conv_deblur = nn.Conv2d(in_channels=1, out_channels=self.n_filters, kernel_size=5, padding=2, bias=False)
            self.conv_deblur.weight.data = self.deweight
            self.deweights = nn.Parameter(torch.ones(1, self.n_filters, 1, 1) / self.n_filters) # 

    def create_gaussian_kernel(self, kernel_size, sigma):
        """"""
        kernel_range = torch.arange(kernel_size).float()
        x, y = torch.meshgrid(kernel_range, kernel_range) # 
        kernel = (1 / (2 * torch.pi * sigma ** 2)) * \
                 torch.exp(-((x - (kernel_size - 1) / 2) ** 2 + (y - (kernel_size - 1) / 2) ** 2) / (2 * sigma ** 2))
        kernel = kernel / kernel.sum() # 
        kernel = kernel.unsqueeze(0).unsqueeze(0)

        return kernel.repeat(self.n_filters, 1, 1, 1) # 

    def create_deblur_kernel(self):
        kernel = torch.tensor([ [0, 0, 1, 0, 0],
                                [0, 1, -4, 1, 0],
                                [1, -4, 8, -4, 1],
                                [0, 1, -4, 1, 0],
                                [0, 0, 1, 0, 0]], dtype=torch.float32).view(1, 1, 5, 5)

        return kernel.repeat(self.n_filters, 1, 1, 1)

    def forward(self, x):
        """"""
        # ，groups=1
        out = F.conv2d(x, self.weight, padding=self.kernel_size // 2, stride=1, groups=1)
        out = (self.weights * out).sum(dim=1, keepdim=True)
        if self.use_debulr:
            edge = self.conv_deblur(out)
            edge = (self.deweights * edge).sum(dim=1, keepdim=True)
            out = out + edge
        return out

class MultiChannelGaussianFilter(nn.Module):
    def __init__(self, kernel_size=5, sigma=1.0, channel=3, weight=0.5, use_debulr=True):
        super(MultiChannelGaussianFilter, self).__init__()
        # 
        self.channel = channel
        self.weight = weight
        self.filters = nn.ModuleList([LearnableGaussianFilter(kernel_size, sigma, use_debulr=use_debulr) for _ in range(self.channel)])

    def forward(self, x):
        """，"""
        ori_x = x
        output = []
        for i in range(self.channel): # 
            output.append(self.filters[i](x[:, i:i+1, :, :])) # 
        output = torch.cat(output, dim=1) # 
        return ori_x * self.weight + output * (1-self.weight)
    

class Weight_Merge(nn.Module):
    """
      ScaleAwareFeatureAggregation happens in five steps

      1 : Downgrade the size of two feature maps.
      2 : Converts the feature maps into query and key representaions.
      3 : Concats the downgraded features and divide it into blocks.
      4 : Performs Multi-Head Attention.
      5 : Aggregates and outputs the enhanced representation

    """
    def __init__(self, channels=36):
        super().__init__()
        self.mult_scale_heads = 3

        self.query_conv1 = nn.Conv2d(in_channels= channels, out_channels=96, kernel_size=6, stride=4, padding=1, groups=3)
        self.query_conv2 = nn.Conv2d(in_channels= channels, out_channels = 96, kernel_size=6, stride=4, padding=1, groups=3)
        self.key_conv = nn.Conv2d(in_channels = channels , out_channels = 96, kernel_size=3, stride=1, padding=1, groups=3)

    def forward(self, x, quarter_scale_x):
        """ 
        Args : 
            x: a list of, feature map in (C, H, W) format.
            quarter_scale_x: a list of, quarter scale feature map in (C, H/4, W/4) format.

        Returns :
            aggregated_enhanced_representation : enhanced aggregated feature representations of
                                                 two feature maps from different scales.
                                                 a list of, enhanced features in (C, H, W)
        """
        orig_x = x
        # Key Query Generation
        x = self.query_conv1(x)
        x = self.query_conv2(x)
        quarter_scale_x = self.key_conv(quarter_scale_x)
        batch_size, C, roi_h, roi_w = x.size()
        
        x = x.view(batch_size, 1, C, roi_h, roi_w)
        quarter_scale_x = quarter_scale_x.view(batch_size, 1, C, roi_h, roi_w)

        x = torch.cat((x, quarter_scale_x), dim=1)
        batch_size, img_n, _, roi_h, roi_w = x.size()

        # Calculating the number of attention blocks
        x_embed = x
        c_embed = x_embed.size(2)

        # Performing multi-head attention
        # (img_n, num_attention_blocks, C / num_attention_blocks, H, W)
        x_embed = x_embed.view(batch_size, img_n, self.mult_scale_heads, -1, roi_h,
                               roi_w)
        # (1, roi_n, num_attention_blocks, C / num_attention_blocks, H, W)
        target_x_embed = x_embed[:, [1]]
        # (batch_size, img_n, num_attention_blocks, 1, H, W)
        ada_weights = torch.sum(
            x_embed * target_x_embed, dim=3, keepdim=True) / (
                float(c_embed / self.mult_scale_heads)**0.5)
        # (batch_size, img_n, num_attention_blocks, C / num_attention_blocks, H, W)
        ada_weights = ada_weights.expand(-1, -1, -1,
                                         int(c_embed / self.mult_scale_heads),
                                         -1, -1).contiguous()
        ada_weights = ada_weights.view(batch_size, img_n, c_embed, roi_h, roi_w)
        ada_weights = ada_weights.softmax(dim=1)

        # Aggregation and generation of enhanced representation
        x = (x * ada_weights).sum(dim=1)
        upsample = nn.UpsamplingBilinear2d((orig_x.size()[-2], orig_x.size()[-1]))
        aggregated_feature = upsample(x)
        aggregated_enhanced_representation = orig_x + aggregated_feature
        return aggregated_enhanced_representation


class Matrix_Predictor_v4(nn.Module):
    def __init__(self, dim=32, num_heads=1, qkv_bias=True, qk_scale=None, down_drop=0.2, attn_drop=0., proj_drop=0., head_drop=0.):
        super().__init__()
        self.fe_block1 = nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.fe_block2 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.fe_block3 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.fe_block4 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.fe_block5 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.fe_block6 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)
        self.fe_block7 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False)

        self.ds1 = nn.Conv2d(in_channels=4, out_channels=4, kernel_size=6, stride=4, padding=1)
        self.ds2 = nn.Conv2d(in_channels=4, out_channels=4, kernel_size=6, stride=4, padding=1)
        
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        # Query Adaptive Learning (QAL)
        # self.q = nn.Parameter(torch.rand((1, 9 + 1, dim)), requires_grad=True)
        self.q = nn.Linear(1, dim)
     
        self.pooling = nn.AvgPool2d(kernel_size=16, stride=16)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.down = nn.Linear(dim, 1)

        self.feature_atten1 = FA(channels=dim)
        self.softmax = nn.Softmax(dim=2)
        self.tanh = nn.Tanh()
        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU(inplace=True)

    
    def forward(self, x, mat):
        ds_x = self.ds1(x)
        ds_x = self.ds2(ds_x)

        m_x1 = self.fe_block1(x)
        m_x2 = self.fe_block2(m_x1)
        m_x3 = self.fe_block3(m_x2)
        m_x4 = self.fe_block4(m_x3)
        m_x5 = self.fe_block5(m_x4)
        m_x6 = self.fe_block6(m_x5)
        d_x1 = self.fe_block7(m_x6+m_x5+m_x4+m_x3+m_x2+m_x1)

        m_ds1 = self.fe_block1(ds_x)
        m_ds2 = self.fe_block2(m_ds1)
        m_ds3 = self.fe_block3(m_ds2)
        m_ds4 = self.fe_block4(m_ds3)
        m_ds5 = self.fe_block5(m_ds4)
        m_ds6 = self.fe_block6(m_ds5)
        d_x2 = self.fe_block7(m_ds6+m_ds5+m_ds4+m_ds3+m_ds2+m_ds1)

        local = self.feature_atten1(d_x1, mat)

        d_x = d_x2.flatten(2).transpose(1, 2) # (4 988 64)
        B, N, C = d_x.shape
        k = self.k(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 988 64)
        v = self.v(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 988 64)

        q_input = mat.flatten(1).unsqueeze(2) # (4 12 1)
        q = self.sigmoid(self.q(q_input.unsqueeze(2))) # (4 12 1 64)
        q = q.view(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 12 64)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale # (4 1 12 988)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        glo = (attn @ v).transpose(1, 2).reshape(B, 12, C) # (4 12 64)
        glo = self.proj(glo)
        glo = self.proj_drop(glo) # 4 12 64

        glo = self.down(glo).squeeze(2)
       
        glo = glo.unsqueeze(2).unsqueeze(2)

        out = glo + local
        return out
    

class Matrix_Predictor_v5(nn.Module):
    def __init__(self, dim=32, num_heads=1, qkv_bias=True, qk_scale=None, down_drop=0.2, attn_drop=0., proj_drop=0., head_drop=0., data='NOD'):
        super().__init__()

        self.lc_block1 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(3, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block2 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block3 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block4 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.lc_block5 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))

        self.gl_block1 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(3, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block2 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block3 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block4 = nn.Sequential(
            # nn.Conv2d(4, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
        self.gl_block5 = nn.Sequential(
            # nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            GaussianConv2d(dim, dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.Conv2d(dim, dim, kernel_size=1, stride=1, padding=0, bias=False),
            nn.InstanceNorm2d(dim),
            nn.GELU(),
            nn.Dropout(down_drop))
       
        self.feature_atten1 = FA(channels=dim)
        self.feature_atten2 = CA(channels=dim)

        self.num_heads = num_heads
        head_dim = dim // num_heads
        # NOTE scale factor was wrong in my original version, can set manually to be compat with prev weights
        self.scale = qk_scale or head_dim ** -0.5
        # Query Adaptive Learning (QAL)
        # self.q = nn.Parameter(torch.rand((1, 9 + 1, dim)), requires_grad=True)
        self.q = nn.Linear(1, dim)
     
        self.pooling = nn.AvgPool2d(kernel_size=16, stride=16)
        self.k = nn.Linear(dim, dim, bias=qkv_bias)
        self.v = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.conv = nn.Conv2d(dim, 4, kernel_size=1, stride=1, padding=0, bias=True)

        self.data = data
        self.down = nn.Linear(dim, 1)
        self.softmax = nn.Softmax(dim=2)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

        self.ds1 = nn.Conv2d(in_channels=4, out_channels=4, kernel_size=6, stride=4, padding=1)
        self.ds2 = nn.Conv2d(in_channels=4, out_channels=4, kernel_size=6, stride=4, padding=1)

    def forward(self, x, mat):
        
        # lx = self.ds1(x)
        # lx = self.ds2(lx)

        l_x1 = self.lc_block1(x)
        l_x2 = self.lc_block2(l_x1)
        l_x3 = self.lc_block3(l_x2)
        l_x4 = self.lc_block4(l_x3)
        d_x1 = self.lc_block5(l_x4+l_x3+l_x2+l_x1)

        g_x1 = self.gl_block1(x)
        g_x2 = self.gl_block2(g_x1)
        g_x3 = self.gl_block2(g_x2)
        g_x4 = self.gl_block2(g_x3)
        d_x2 = self.gl_block5(g_x4+g_x3+g_x2+g_x1)
        
        local = self.feature_atten1(d_x2, mat)

        d_x = self.pooling(d_x1).flatten(2).transpose(1, 2) # (4 988 64)
        # d_x = d_x1.flatten(2).transpose(1, 2) # (4 988 64)
        B, N, C = d_x.shape
        k = self.k(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 988 64)
        v = self.v(d_x).reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 988 64)

        q_input = mat.flatten(1).unsqueeze(2) # (4 12 1)
        q = self.sigmoid(self.q(q_input.unsqueeze(2))) # (4 12 1 64)
        q = q.view(B, -1, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3) # (4 1 12 64)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale # (4 1 12 988)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        glo = (attn @ v).transpose(1, 2).reshape(B, 12, C) # (4 12 64)
        glo = self.proj(glo)
        glo = self.proj_drop(glo) # 4 12 64

        glo = self.down(glo).squeeze(2)
       
        glo = glo.unsqueeze(2).unsqueeze(2)
        out = glo + local

        return out
