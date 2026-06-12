"""
Noise2Self Masker
noise2self/mask.py

mask
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def pixel_grid_mask(shape, grid_size, phase_x, phase_y, device='cpu'):
    """
    mask
    
    Args:
        shape: (H, W) 
        grid_size: 
        phase_x: x (0 grid_size-1)
        phase_y: y (0 grid_size-1)
        device: 
    
    Returns:
        mask: [H, W] mask
    """
    H, W = shape[-2:]
    mask = torch.zeros(H, W, device=device)
    
    # 
    y_coords = torch.arange(H, device=device)
    x_coords = torch.arange(W, device=device)
    yy, xx = torch.meshgrid(y_coords, x_coords, indexing='ij')
    
    # 
    mask_condition = (yy % grid_size == phase_y) & (xx % grid_size == phase_x)
    mask[mask_condition] = 1.0
    
    return mask


def interpolate_mask(tensor, mask, mask_inv):
    """
    mask
    
    Args:
        tensor: [B, C, H, W] 
        mask: [H, W] mask1
        mask_inv: [H, W] mask1
    
    Returns:
        interpolated: [B, C, H, W]
    """
    device = tensor.device
    
    # （8）
    kernel = torch.tensor([
        [0.5, 1.0, 0.5],
        [1.0, 0.0, 1.0],
        [0.5, 1.0, 0.5]
    ], device=device, dtype=tensor.dtype)
    kernel = kernel / kernel.sum()
    kernel = kernel.view(1, 1, 3, 3)
    
    # 
    B, C, H, W = tensor.shape
    
    # kernel
    kernel_expanded = kernel.expand(C, 1, 3, 3)
    
    # groups
    filtered = F.conv2d(tensor, kernel_expanded, padding=1, groups=C)
    
    # ：mask，
    mask = mask.view(1, 1, H, W)
    mask_inv = mask_inv.view(1, 1, H, W)
    
    return filtered * mask + tensor * mask_inv


class Masker:
    """
    Noise2SelfMasker
    
    mask
    
    ：
        - （mask）
        - mask
        - mask
    
    ：
        - mask，
    """
    
    def __init__(self, width=3, mode='interpolate', infer_single_pass=False,
                 include_mask_as_input=False):
        """
        Args:
            width: ，mask
            mode: mask
                - 'zero': mask0
                - 'interpolate': mask
            infer_single_pass: 
            include_mask_as_input: mask
        """
        self.grid_size = width
        self.n_masks = width ** 2 # mask
        self.mode = mode
        self.infer_single_pass = infer_single_pass
        self.include_mask_as_input = include_mask_as_input
    
    def mask(self, X, iteration):
        """
        mask
        
        Args:
            X: [B, C, H, W] 
            iteration: ，mask
        
        Returns:
            masked_input: 
            mask: mask
        """
        # 
        phase_x = iteration % self.grid_size
        phase_y = (iteration // self.grid_size) % self.grid_size
        
        # mask
        mask = pixel_grid_mask(X.shape, self.grid_size, phase_x, phase_y, X.device)
        mask_inv = 1.0 - mask
        
        # 
        if self.mode == 'interpolate':
            masked = interpolate_mask(X, mask, mask_inv)
        elif self.mode == 'zero':
            masked = X * mask_inv.view(1, 1, *mask.shape)
        else:
            raise NotImplementedError(f"Unknown mode: {self.mode}")
        
        # mask
        if self.include_mask_as_input:
            mask_channel = mask.view(1, 1, *mask.shape).expand(X.shape[0], 1, -1, -1)
            net_input = torch.cat([masked, mask_channel], dim=1)
        else:
            net_input = masked
        
        return net_input, mask
    
    def __len__(self):
        """mask"""
        return self.n_masks
    
    def infer_full_image(self, X, model):
        """
        
        
        Args:
            X: [B, C, H, W] 
            model: 
        
        Returns:
            output: [B, C, H, W] 
        """
        if self.infer_single_pass:
            # （mask）
            if self.include_mask_as_input:
                # mask
                mask_channel = torch.zeros(X.shape[0], 1, X.shape[2], X.shape[3], 
                                          device=X.device)
                net_input = torch.cat([X, mask_channel], dim=1)
            else:
                net_input = X
            return model(net_input)
        
        else:
            # 
            acc_tensor = torch.zeros_like(X)
            
            for i in range(self.n_masks):
                net_input, mask = self.mask(X, i)
                net_output = model(net_input)
                
                # mask
                mask = mask.view(1, 1, *mask.shape)
                acc_tensor = acc_tensor + net_output * mask
            
            return acc_tensor


class MultiScaleMasker:
    """
    Masker
    
    mask，
    """
    
    def __init__(self, widths=[2, 3, 4], mode='interpolate'):
        """
        Args:
            widths: 
            mode: mask
        """
        self.maskers = [Masker(w, mode) for w in widths]
        self.widths = widths
    
    def mask(self, X, iteration):
        """
        iterationmasker
        
        Args:
            X: [B, C, H, W]
            iteration: 
        
        Returns:
            masked_input, mask
        """
        # scalemasker
        masker_idx = iteration % len(self.maskers)
        local_iter = iteration // len(self.maskers)
        
        return self.maskers[masker_idx].mask(X, local_iter)
    
    def __len__(self):
        return sum(len(m) for m in self.maskers)


class BlindSpotMasker:
    """
    Blind-spot Masker
    
    N2V(Noise2Void)，
    ，
    """
    
    def __init__(self, ratio=0.02, blind_spot_size=1):
        """
        Args:
            ratio: mask
            blind_spot_size: blind spot
        """
        self.ratio = ratio
        self.blind_spot_size = blind_spot_size
    
    def mask(self, X, iteration=None):
        """
        Args:
            X: [B, C, H, W]
            iteration: ，
        
        Returns:
            masked_input, mask
        """
        B, C, H, W = X.shape
        device = X.device
        
        # mask
        num_pixels = int(H * W * self.ratio)
        mask = torch.zeros(B, 1, H, W, device=device)
        
        for b in range(B):
            # 
            indices = torch.randperm(H * W, device=device)[:num_pixels]
            y_indices = indices // W
            x_indices = indices % W
            mask[b, 0, y_indices, x_indices] = 1.0
        
        mask_inv = 1.0 - mask
        
        # 
        kernel = torch.tensor([
            [0.5, 1.0, 0.5],
            [1.0, 0.0, 1.0],
            [0.5, 1.0, 0.5]
        ], device=device, dtype=X.dtype)
        kernel = kernel / kernel.sum()
        kernel = kernel.view(1, 1, 3, 3).expand(C, 1, 3, 3)
        
        filtered = F.conv2d(X, kernel, padding=1, groups=C)
        masked = filtered * mask + X * mask_inv
        
        return masked, mask.squeeze(1)


def compute_self_supervised_loss(noisy_images, denoised_images, n2s_mask, valid_mask,
                                 scale_factor=10):
    """
    
    
    Args:
        noisy_images: [B, C, H, W] 
        denoised_images: [B, C, H, W] 
        n2s_mask: [H, W] n2smask
        valid_mask: [B, 1, H, W] mask
    
    Returns:
        loss: 
    """
    # mask
    # mask [H, W]， [1, 1, H, W] 
    n2s_mask = n2s_mask.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
    valid_mask = valid_mask.unsqueeze(1) # [bs, 1, H, W]
    n2s_mask = n2s_mask * valid_mask
    
    loss = (((denoised_images - noisy_images) * n2s_mask * scale_factor) ** 2).sum() / n2s_mask.sum().clamp_min(1.0)
    return loss


def compute_self_supervised_loss_v2(noisy_images, denoised_images, n2s_mask, valid_mask,
                                    eps=1e-3, use_logvar=False,
):
    """
    N2S ： masked 
    ： (x - mu)^2 / (detach(mu) + eps)
    """

    B, C, H, W = noisy_images.shape
    # mask
    # mask [H, W]， [1, 1, H, W] 
    n2s_mask = n2s_mask.unsqueeze(0).unsqueeze(0) # [1, 1, H, W]
    valid_mask = valid_mask.unsqueeze(1) # [bs, 1, H, W]
    n2s_mask = n2s_mask * valid_mask

    # ：
    diff2 = (denoised_images - noisy_images) ** 2

    # ：（）
    # clamp_min （ <0）
    var = denoised_images.detach().clamp_min(0.0) + eps # [B,C,H,W]

    loss_map = diff2 / var # MSE

    if use_logvar:
        loss_map = loss_map + torch.log(var)

    # mask [B,1,H,W]， [B,C,H,W]
    loss = (loss_map * n2s_mask).sum() / n2s_mask.sum().clamp_min(1.0)

    return loss