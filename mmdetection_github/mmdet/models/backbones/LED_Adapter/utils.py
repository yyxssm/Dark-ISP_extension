# -*- coding: utf-8 -*-
"""
Created on Thu Jan 21 01:14:23 2021

@author: chxy
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import List, Tuple, Union

def unpack_raw_bayer(img): # Rawbayer
    # unpack 4 channels to Bayer image
    img4c = np.transpose(img, (2, 0, 1))
    _, h, w = img4c.shape

    H = int(h * 2)
    W = int(w * 2)

    cfa_img = np.zeros((H, W), dtype=np.float32)


    cfa_img[0:H:2, 0:W:2] = img4c[0, :,:] #0:red 1:green_red 2:blue 3:green_blue 
    cfa_img[0:H:2, 1:W:2] = img4c[1, :,:] # 
    cfa_img[1:H:2, 1:W:2] = img4c[2, :,:] 
    cfa_img[1:H:2, 0:W:2] = img4c[3, :,:] 
    
    return cfa_img
    
def process_4to3(img):
    r = img[0, :,:]
    g1 = img[1, :,:]
    b = img[2, :,:]
    g2 = img[3, :,:]

    g_avg = (g1 + g2)/2
    rgb = cv2.merge([r, g_avg, b])

    return rgb

def process(img, metadata=None, predictdata=None):
    if metadata is not None:
        return cam_process(img, metadata)
    else:
        return cam_process(img, predictdata)

def normlize(images, wl, bl):
    b, c, h, w = images.shape
    scale = wl - bl
    bl = bl.view(b,c,1,1)
    scale = scale.view(b,c,1,1)
    images = (images - bl) / scale
    # images = torch.clamp(images, 0., 1)
    return images

def unnormalize(images, wl, bl):
    scale = wl - bl
    images = images * scale + bl
    return images

def apply_wb(bayer_images, wbs):
    """""Applies white balance to a batch of Bayer images."""""
    N, C, H, W = bayer_images.shape
    bayer_images = bayer_images * wbs.view(N, C, 1, 1)
    # bayer_images = torch.clamp(bayer_images, min=0.0, max=1.0)
    """RGBG -> RGB"""
    images = torch.stack([
        bayer_images[:,0,...],
        torch.mean(bayer_images[:, [1,3], ...], dim=1),
        bayer_images[:,2,...]], dim=1)
    return images

def apply_wb_ccm(bayer_images, wbs, ccms): # 
    """""Applies white balance to a batch of Bayer images."""""
    N, C, _, _ = bayer_images.shape
    bayer_images = bayer_images * wbs.view(N, C, 1, 1)
    bayer_images = torch.clamp(bayer_images, min=0.0, max=1.0)
    """RGBG -> RGB"""
    images = torch.stack([
        bayer_images[:,0,...],
        torch.mean(bayer_images[:, [1,3], ...], dim=1),
        bayer_images[:,2,...]], dim=1)
    """Applies a color correction matrix."""
    images = images.permute(0, 2, 3, 1) # Permute the image tensor to BxHxWxC format from BxCxHxW format
    images = images[:, :, :, None, :]
    ccms = ccms[:, None, None, :, :]
    images = torch.sum(images * ccms, dim=-1)
    # Re-Permute the tensor back to BxCxHxW format

    return images.permute(0,3,1,2)

def color_transform(images, ccms, dmat=None, ccms_flag=True):
    B, C, H, W = images.shape
    images = images.permute(0, 2, 3, 1) 
    images = images[:, :, :, None, :] # [bs, H, W, 1, 4]
    ccms = ccms[:, None, None, :, :] # [bs, 1, 1, 3, 4]
    if dmat is not None:
        # dmat: [B, 12, H, W]
        ccm_h, ccm_w = ccms.shape[-2:]
        dmat = dmat.permute(0, 2, 3, 1) # [bs, H, W, 12]
        dmat = dmat.view(B, H, W, ccm_h, ccm_w) # [bs, H, W, 3, 4]
        if ccms_flag:
            ccms = ccms + dmat
        else:
            ccms = dmat
    images = torch.sum(images * ccms, dim=-1)
    images = images.permute(0,3,1,2)
    # images = torch.clamp(images, 1e-5, 1)
    return images, ccms

def gamma_expansion(images, gamma=2.2): # gamma，linearnon-linear
    """Converts from linear to gamma space."""
    outs = torch.clamp(images, min=1e-8) ** (1 / gamma)
    outs = torch.clamp(outs*255, min=0, max=255).float() / 255
    return outs

def cam_process(image, params):
    image = apply_wb_ccm(image, params['wb'], params['ccm']) # 
    image = torch.clamp(image, min=0.0, max=1.0)
    return image

def default_ISP(image, metainfo):
    image_g = cam_process(image, metainfo)
    
    # from matplotlib import pyplot as plt
    # plt.imshow(image_g[0].permute(1,2,0).cpu().numpy())
    # plt.show()
    
    image = gamma_expansion(image_g)
    return image, image_g

def default_ISP_binning(image, metainfo):
    image_g = cam_process(image, metainfo)
    # image_g = torch.stack([image[:,0,...],
    # torch.mean(image[:, [1,3], ...], dim=1),
    # image[:,2,...]], dim=1)
    # image = image_g
    # from matplotlib import pyplot as plt
    # plt.imshow(image_g[0].permute(1,2,0).cpu().numpy())
    # plt.show()
    image = gamma_expansion(image_g)
    # from matplotlib import pyplot as plt
    # plt.imshow(image[0].permute(1,2,0).cpu().numpy())
    # plt.show()
    return image, image_g

def default_ISP_3c(image, metainfo):
    image_g = cam_process_3c(image, metainfo)
    image = gamma_expansion(image_g)
    return image, image_g

def cam_process_3c(image, params):
    image = apply_wb_ccm_3c(image, params['wb'], params['ccm']) # 
    image = torch.clamp(image, min=0.0, max=1.0)
    return image

def apply_wb_ccm_3c(images, wbs, ccms): # 
    """""Applies white balance to a batch of Bayer images."""""
    N, C, _, _ = images.shape
    wbs = torch.stack([
        wbs[:,0,...],
        torch.mean(wbs[:, [1,3], ...], dim=1),
        wbs[:,2,...]], dim=1)
    images = images * wbs.view(N, C, 1, 1)
    images = torch.clamp(images, min=0.0, max=1.0)
    """Applies a color correction matrix."""
    images = images.permute(0, 2, 3, 1) # Permute the image tensor to BxHxWxC format from BxCxHxW format
    images = images[:, :, :, None, :]
    ccms = ccms[:, None, None, :, :]
    images = torch.sum(images * ccms, dim=-1)
    # Re-Permute the tensor back to BxCxHxW format

    return images.permute(0,3,1,2)


def raw2rgb_linear(raw):
    """
    Convert RAW Bayer RGGB format to RGB using bilinear interpolation
    Input: raw tensor with shape [b,4,h,w]
    Output: rgb tensor with shape [b,3,h,w]
    """
    b, _, h, w = raw.shape
    
    # ，
    # R,G,B
    ch_r = raw[:, 0:1] # R channel
    ch_g1 = raw[:, 1:2] # G1 channel
    ch_g2 = raw[:, 2:3] # G2 channel
    ch_b = raw[:, 3:4] # B channel

    # G
    ch_g = (ch_g1 + ch_g2) / 2.0

    # 
    kernel = torch.tensor([[0, 1, 0],
                          [1, 4, 1],
                          [0, 1, 0]], dtype=torch.float32).to(raw.device)
    kernel = kernel.view(1, 1, 3, 3)

    # 
    ch_r = F.conv2d(ch_r, kernel, padding=1) / 4.0
    ch_g = F.conv2d(ch_g, kernel, padding=1) / 4.0
    ch_b = F.conv2d(ch_b, kernel, padding=1) / 4.0

    # 
    rgb = torch.cat([ch_r, ch_g, ch_b], dim=1)
    
    return rgb

def create_grid(h, w):
    # 
    y_coords, x_coords = torch.meshgrid(torch.arange(h), torch.arange(w), indexing='ij')
    # 
    coordinate_map = torch.zeros(2, h, w)
    coordinate_map[0,:,:] = x_coords.float() # x 
    coordinate_map[1,:,:] = y_coords.float() # y 

    return coordinate_map

# 
def bilateral_filter(input_tensor, d, sigma_color, sigma_space):

    # NumPy 
    image = input_tensor.squeeze().cpu().numpy()
    # 
    filtered_image = cv2.bilateralFilter(image.astype(np.float32), d, sigma_color, sigma_space)
    # 
    filtered_image = torch.tensor(filtered_image).unsqueeze(0)

    return filtered_image


# 
def gaussian_kernel(size: int, sigma: float):
    """"""
    kernel = np.fromfunction(
        lambda x, y: (1/ (2 * np.pi * sigma ** 2)) * 
                     np.exp(-((x - (size - 1) / 2) ** 2 + (y - (size - 1) / 2) ** 2) / (2 * sigma ** 2)),
        (size, size),
    )
    kernel = torch.Tensor(kernel)
    kernel /= torch.sum(kernel)
    return kernel
def embed_exposure_time(exposure_time: torch.Tensor) -> torch.Tensor:
    """ Embed exposure time into batch. 

    Args:
        exposure_time: Exposure time, with shape (N,).

    Returns:
        Exposure time embedding, with shape (N, 15).
    """
    exposure_time = exposure_time.clip(min=1e-12)
    return torch.cat([
        (exposure_time / 30.),
        (exposure_time / 30.).sqrt(),
        (exposure_time / 30.) ** .25,
        1. / (exposure_time * 28800.),
        1. / (exposure_time * 28800.).sqrt(),
        1. / (exposure_time * 28800.) ** .25,
        (exposure_time.log2() + 15.) / 20.,
        (exposure_time.log2()).sin(),
        (exposure_time.log2()).cos(),
        (exposure_time / 11.).sin(),
        (exposure_time / 11.).cos(),
        (exposure_time / 5.).sin(),
        (exposure_time / 5.).cos(),
        (exposure_time / 2.).sin(),
        (exposure_time / 2.).cos(),
    ], dim=-1)


def embed_sensitivity(sensitivity: torch.Tensor) -> torch.Tensor:
    """ Embed sensitivity into batch. 

    Args:
        sensitivity: Sensitivity, with shape (N,).

    Returns:
        Sensitivity embedding, with shape (N, 15).
    """
    sensitivity = sensitivity.clip(min=1e-12)
    return torch.cat([
        (sensitivity / 8000.),
        (sensitivity / 8000.).sqrt(),
        (sensitivity / 8000.) ** .25,
        1. / (sensitivity / 64.),
        1. / (sensitivity / 64.).sqrt(),
        1. / (sensitivity / 64.) ** .25,
        (sensitivity.log2() - 6.) / 7.,
        (sensitivity.log2()).sin(),
        (sensitivity.log2()).cos(),
        (sensitivity / 3100.).sin(),
        (sensitivity / 3100.).cos(),
        (sensitivity / 1300.).sin(),
        (sensitivity / 1300.).cos(),
        (sensitivity / 500.).sin(),
        (sensitivity / 500.).cos(),
    ], dim=-1)


def embed_level(x: torch.Tensor) -> torch.Tensor:
    """ Embed level into batch. 

    Args:
        level: level, with shape (N,).

    Returns:
        level embedding, with shape (N, 15).
    """
    x = x.clip(min=1e-12)
    return torch.cat([
        4 - 3/(x + 3), # 
        4 - 3 * torch.exp(-x),
        # 3 / (x + 1) + 1, # 
        # 3 * torch.exp(-x) +1,
        # 2 * torch.sin(2 * torch.pi * x / 512) + 3, # 

    ], dim=-1)


def Tayler(img: torch.Tensor, weights: List) -> torch.Tensor:
    """ Embed image into batch. 

    Args:
        x: image with shape (B, C, H, W).

    Returns:
        Exposure time embedding, with shape (B, C*5, H, W).
    """
    img = img.clip(0, 1)
    outs = []
    for i in range(3):
        x = img[:, [i], :, :]
        embed = torch.cat([
            x,
            (x - x ** 2 + x),
            (x ** 3) - 3 * (x ** 2) + 3 * x,
            -(x ** 4) + 4 * x**3 - 6*x**2 + 3*x +x,
            -6*(x ** 5) + 15 * x**4 - 10* x**3 +2*x,
            -1.2 * (x**6) + 3.0 * x**5 -2.4*x**4 + 1.6* x,
            -1.344*x**7 + 3.36*x**6 - 2.688*x**5 + 0.672*x + x,
            -12*x**8+48*x **7-60*x **6+24*x **5 +x,
            ], dim=1)
        out = (embed * weights[i]).sum(dim=1, keepdim=True)
        outs.append(out)
    outs = torch.cat(outs, dim=1)
    # img = (img + outs).clip(0,1)
    img = outs
    return img


def Tayler_res(img: torch.Tensor, weights: List) -> torch.Tensor:
    """ Embed image into batch. 

    Args:
        x: image with shape (B, C, H, W).

    Returns:
        Exposure time embedding, with shape (B, C*5, H, W).
    """
    img = img.clip(0, 1)
    outs = []
    for i in range(3):
        x = img[:, [i], :, :]
        embed = torch.cat([
            torch.zeros_like(x),
            (x - x ** 2),
            (x ** 3) - 3 * (x ** 2) + 2 * x,
            -(x ** 4) + 4 * x**3 - 6*x**2 + 3*x,
            -6*(x ** 5) + 15 * x**4 - 10* x**3 +x,
            -1.2 * (x**6) + 3.0 * x**5 -2.4*x**4 + 0.6* x,
            -1.344*x**7 + 3.36*x**6 - 2.688*x**5 + 0.672*x ,
            -12*x**8+48*x **7-60*x **6+24*x **5 ,
            ], dim=1)
        out = (embed * weights[i]).sum(dim=1, keepdim=True)
        outs.append(out)
    outs = torch.cat(outs, dim=1)
    # img = (img + outs).clip(0,1)
    img = outs
    return img

def Tayler_res_gamma(img: torch.Tensor, weights: List[torch.Tensor], weight_func: List) -> torch.Tensor:
    """ Embed image into batch with pixel-wise adaptive weights.
    
    Args:
        img: image with shape (B, 3, H, W)
        weights: List of 3 tensors, each with shape (B, 8, H, W)
    
    Returns:
        Processed image with shape (B, 3, H, W)
    """
    # img = img.clip(1e-6, 1.0)
    embed = []
    if "power" in weight_func:
        # gamma: (B, 3, 8, H, W)
        # power_embed = torch.stack([
        # torch.zeros_like(img),
        # img ** (1 / 1.5),
        # img ** (1 / 2.0),
        # img ** (1 / 2.5),
        # img ** (1 / 3.0),
        # img ** (1 / 3.5),
        # img ** (1 / 4.0),
        # img ** (1 / 4.5),
        # ], dim=2)
        # embed.append(power_embed)
    
        power_embed = torch.stack([
            torch.zeros_like(img),
            img ** (1 / 0.25),
            img ** (1 / 0.5),
            img ** (1 / 2.0),
            img ** (1 / 2.2),
            img ** (1 / 2.5),
            img ** (1 / 3.0),
            img ** (1 / 3.5),
        ], dim=2)
        embed.append(power_embed)
    
    if "log" in weight_func:
        log_embed = torch.stack([
            torch.zeros_like(img),
            torch.log(1 + 0.5 * img),
            torch.log(1 + 1 * img),
            torch.log(1 + 1.5 * img),
            torch.log(1 + 2 * img),
            torch.log(1 + 2.5 * img),
            torch.log(1 + 3 * img),
            torch.log(1 + 3.5 * img),
        ], dim=2)
        embed.append(log_embed)

    if "exp" in weight_func:
        exp_embed = torch.stack([
            torch.zeros_like(img),
            1 / (1 + torch.exp(-0.5 * (img - 0.5))),
            1 / (1 + torch.exp(-1 * (img - 1))),
            1 / (1 + torch.exp(-1 * (img - 1.5))),
            1 / (1 + torch.exp(-1.5 * (img - 2))),
            1 / (1 + torch.exp(-2.5 * (img - 2.5))),
            1 / (1 + torch.exp(-3 * (img - 1.5))),
            1 / (1 + torch.exp(-3.5 * (img - 1.5))),
        ], dim=2)
        embed.append(exp_embed)
    
    embed = torch.cat(embed, dim=2)
    
    # weights listtensor: (B, 3, 8, H, W)
    weights_tensor = torch.stack(weights, dim=1) # (B, 3, 8, H, W)
    
    # 
    out = (embed * weights_tensor).sum(dim=2) # (B, 3, H, W)
    
    return out


def embed_nonlinear_channel_nores(img: torch.Tensor, weights: List) -> torch.Tensor:
    """ Embed image into batch. 

    Args:
        x: image with shape (B, C, H, W).

    Returns:
        Exposure time embedding, with shape (B, C*5, H, W).
    """
    img = img.clip(0, 1)
    outs = []
    for i in range(3):
        x = img[:, [i], :, :]
        embed = torch.cat([
            (x - x ** 2 + x),
            (x ** 3) - 3 * (x ** 2) + 3 * x,
            # (x ** 3),
            # (x ** 4) - 2 * (x ** 2) + 2 * x,
            # (x ** 3) - (x ** 2) + x, 
            torch.sin(torch.pi * x) + x,
            # torch.sin(2 * torch.pi * x) + x,
            # 1 / (1 + torch.exp(-10 * (x - 0.5))),
            ], dim=1)
        out = (embed * weights[i]).sum(dim=1, keepdim=True)
        outs.append(out)
    outs = torch.cat(outs, dim=1)
    # img = (img + outs).clip(0,1)
    img = outs
    return img


def embed_nonlinear_channel(img: torch.Tensor, weights: List) -> torch.Tensor:
    """ Embed image into batch. 

    Args:
        x: image with shape (B, C, H, W).

    Returns:
        Exposure time embedding, with shape (B, C*5, H, W).
    """
    img = img.clip(0, 1)
    outs = []
    for i in range(3):
        x = img[:, [i], :, :]
        embed = torch.cat([
            (x - x ** 2),
            (x ** 3) - 3 * (x ** 2) + 2 * x,
            (x ** 3) - (x),
            (x ** 4) - 2 * (x ** 2) + x,
            (x ** 3) - (x ** 2), 
            torch.sin(torch.pi * x),
            torch.sin(2 * torch.pi * x),
            1 / (1 + torch.exp(-10 * (x - 0.5))) - x,
            ], dim=1)
        out = (embed * weights[i]).sum(dim=1, keepdim=True)
        outs.append(out)
    outs = torch.cat(outs, dim=1)
    # img = (img + outs).clip(0,1)
    img = outs
    return img

def cosine_similarity(tensorA, tensorB):
    # tensorA tensorB 
    # tensorA: [4, h, w, 3, 4] 
    # tensorB: [4, h, w, 3, 4]
    B, H, W, mh, mw = tensorA.shape 
    # 
    dot_product = (tensorA * tensorB).sum(dim=4) # [4, h, w, 3]

    # 
    norm1 = torch.norm(tensorB, dim=-1) + 1e-5 # [4, h, w, 3]
    norm2 = torch.norm(tensorA, dim=-1) + 1e-5 # [4, h, w, 3]

    # 
    similarity = dot_product / (norm1 * norm2)
    loss_mat = (1 - similarity).sum(dim=3).mean()

    return loss_mat


# ============================================================
# PyTorch 
# ============================================================

class ImageFilter:
    """
     PyTorch ，，
    
    :
        - 'none': 
        - 'gaussian': ()
        - 'box': ()
        - 'bilateral': ()
        - 'guided': ()
        - 'median': (，)
        - 'soft_median': ()
    
    :
        filter = ImageFilter(filter_type='bilateral', kernel_size=5, sigma_color=0.1, sigma_space=1.5)
        filtered_img = filter(img) # img: [B, C, H, W]
    """
    
    def __init__(self, 
                 filter_type: str = 'gaussian',
                 kernel_size: int = 5,
                 sigma: float = 1.0, # sigma
                 sigma_color: float = 0.1, # sigma
                 sigma_space: float = 1.5, # sigma
                 guided_eps: float = 1e-3, # eps
                 soft_median_temp: float = 0.01): # 
        """
        Args:
            filter_type: ， 'none', 'gaussian', 'box', 'bilateral', 'guided', 'median', 'soft_median'
            kernel_size: ()
            sigma: 
            sigma_color: ()
            sigma_space: 
            guided_eps: 
            soft_median_temp: ()
        """
        self.filter_type = filter_type.lower()
        self.kernel_size = kernel_size if kernel_size % 2 == 1 else kernel_size + 1
        self.sigma = sigma
        self.sigma_color = sigma_color
        self.sigma_space = sigma_space
        self.guided_eps = guided_eps
        self.soft_median_temp = soft_median_temp
        self.padding = self.kernel_size // 2
        
        # ()
        self._gaussian_kernel = None
        self._spatial_kernel = None
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        
        Args:
            x: [B, C, H, W]
        Returns:
             [B, C, H, W]
        """
        if self.filter_type == 'none':
            return x
        elif self.filter_type == 'gaussian':
            return self.gaussian_filter(x)
        elif self.filter_type == 'box':
            return self.box_filter(x)
        elif self.filter_type == 'bilateral':
            return self.bilateral_filter(x)
        elif self.filter_type == 'guided':
            return self.guided_filter(x)
        elif self.filter_type == 'median':
            return self.median_filter(x)
        elif self.filter_type == 'soft_median':
            return self.soft_median_filter(x)
        else:
            raise ValueError(f"Unknown filter type: {self.filter_type}. "
                           f"Supported: 'none', 'gaussian', 'box', 'bilateral', 'guided', 'median', 'soft_median'")
    
    def _get_gaussian_kernel_1d(self, size: int, sigma: float, device: torch.device) -> torch.Tensor:
        """1D"""
        coords = torch.arange(size, dtype=torch.float32, device=device) - size // 2
        kernel = torch.exp(-coords**2 / (2 * sigma**2))
        return kernel / kernel.sum()
    
    def _get_gaussian_kernel_2d(self, size: int, sigma: float, device: torch.device) -> torch.Tensor:
        """2D"""
        kernel_1d = self._get_gaussian_kernel_1d(size, sigma, device)
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :]
        return kernel_2d
    
    def gaussian_filter(self, x: torch.Tensor) -> torch.Tensor:
        """
         ()
        
        """
        B, C, H, W = x.shape
        device = x.device
        
        # 1D
        kernel_1d = self._get_gaussian_kernel_1d(self.kernel_size, self.sigma, device)
        
        # 
        kernel_h = kernel_1d.view(1, 1, 1, -1).expand(C, 1, 1, -1)
        x = F.conv2d(x, kernel_h, padding=(0, self.padding), groups=C)
        
        # 
        kernel_v = kernel_1d.view(1, 1, -1, 1).expand(C, 1, -1, 1)
        x = F.conv2d(x, kernel_v, padding=(self.padding, 0), groups=C)
        
        return x
    
    def box_filter(self, x: torch.Tensor) -> torch.Tensor:
        """
         ()
        """
        return F.avg_pool2d(x, self.kernel_size, stride=1, padding=self.padding)
    
    def bilateral_filter(self, x: torch.Tensor) -> torch.Tensor:
        """
         ()
        
        """
        B, C, H, W = x.shape
        device = x.device
        
        # 
        spatial_kernel = self._get_gaussian_kernel_2d(self.kernel_size, self.sigma_space, device)
        
        # unfold 
        x_unfold = F.unfold(x, self.kernel_size, padding=self.padding) # [B, C*k*k, H*W]
        x_unfold = x_unfold.view(B, C, self.kernel_size**2, H, W) # [B, C, k*k, H, W]
        
        # 
        x_center = x.unsqueeze(2) # [B, C, 1, H, W]
        color_diff = x_unfold - x_center # [B, C, k*k, H, W]
        
        # ()
        color_dist_sq = (color_diff ** 2).sum(dim=1, keepdim=True) # [B, 1, k*k, H, W]
        color_weight = torch.exp(-color_dist_sq / (2 * self.sigma_color**2)) # [B, 1, k*k, H, W]
        
        # 
        spatial_weight = spatial_kernel.view(1, 1, -1, 1, 1).to(device) # [1, 1, k*k, 1, 1]
        
        # 
        weight = color_weight * spatial_weight # [B, 1, k*k, H, W]
        weight = weight / (weight.sum(dim=2, keepdim=True) + 1e-8) # 
        
        # 
        output = (x_unfold * weight).sum(dim=2) # [B, C, H, W]
        
        return output
    
    def guided_filter(self, x: torch.Tensor, guide: torch.Tensor = None) -> torch.Tensor:
        """
         ()
         guide None， (self-guided)
        """
        if guide is None:
            guide = x
        
        B, C, H, W = x.shape
        r = self.kernel_size // 2
        eps = self.guided_eps
        
        # 
        outputs = []
        for c in range(C):
            I = guide[:, c:c+1, :, :] # 
            p = x[:, c:c+1, :, :] # 
            
            mean_I = F.avg_pool2d(I, self.kernel_size, 1, r)
            mean_p = F.avg_pool2d(p, self.kernel_size, 1, r)
            mean_Ip = F.avg_pool2d(I * p, self.kernel_size, 1, r)
            mean_II = F.avg_pool2d(I * I, self.kernel_size, 1, r)
            
            cov_Ip = mean_Ip - mean_I * mean_p
            var_I = mean_II - mean_I * mean_I
            var_I = torch.clamp(var_I, min=1e-6)
            
            a = cov_Ip / (var_I + eps)
            b = mean_p - a * mean_I
            
            mean_a = F.avg_pool2d(a, self.kernel_size, 1, r)
            mean_b = F.avg_pool2d(b, self.kernel_size, 1, r)
            
            q = mean_a * I + mean_b
            outputs.append(q)
        
        return torch.cat(outputs, dim=1)
    
    def median_filter(self, x: torch.Tensor) -> torch.Tensor:
        """
         (，)
        """
        B, C, H, W = x.shape
        
        # unfold 
        x_unfold = F.unfold(x, self.kernel_size, padding=self.padding) # [B, C*k*k, H*W]
        x_unfold = x_unfold.view(B, C, self.kernel_size**2, H * W) # [B, C, k*k, H*W]
        
        # 
        output = x_unfold.median(dim=2)[0] # [B, C, H*W]
        output = output.view(B, C, H, W)
        
        return output
    
    def soft_median_filter(self, x: torch.Tensor) -> torch.Tensor:
        """
         ()
         softmax 
        """
        B, C, H, W = x.shape
        temp = self.soft_median_temp
        
        # unfold 
        x_unfold = F.unfold(x, self.kernel_size, padding=self.padding) # [B, C*k*k, H*W]
        x_unfold = x_unfold.view(B, C, self.kernel_size**2, H * W) # [B, C, k*k, H*W]
        
        # 
        x_sorted, indices = torch.sort(x_unfold, dim=2) # [B, C, k*k, H*W]
        
        # ()
        k = self.kernel_size ** 2
        center_idx = k // 2
        position_weights = torch.arange(k, dtype=torch.float32, device=x.device)
        position_weights = -((position_weights - center_idx) ** 2) / temp
        position_weights = F.softmax(position_weights, dim=0)
        position_weights = position_weights.view(1, 1, k, 1)
        
        # 
        output = (x_sorted * position_weights).sum(dim=2) # [B, C, H*W]
        output = output.view(B, C, H, W)
        
        return output


def create_filter(filter_type: str = 'gaussian', **kwargs) -> ImageFilter:
    """
    
    
    Args:
        filter_type: 
        **kwargs: ImageFilter 
    
    Returns:
        ImageFilter 
    
    :
        # 
        f = create_filter('gaussian', kernel_size=5, sigma=1.0)
        
        # 
        f = create_filter('bilateral', kernel_size=5, sigma_color=0.1, sigma_space=1.5)
        
        # 
        f = create_filter('guided', kernel_size=7, guided_eps=1e-3)
    """
    return ImageFilter(filter_type=filter_type, **kwargs)







