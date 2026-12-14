import os
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib import pyplot as plt
import kornia


def log_chroma(x, eps=1e-8):
    x = x.clamp_min(eps)
    R, G, B = x[:, 0], x[:, 1], x[:, 2]
    r = torch.log(R) - torch.log(G)
    b = torch.log(B) - torch.log(G)
    return torch.stack([r, b], dim=1) # [B,2,H,W]

def log_chroma_centered(x, eps=1e-6):
    x = x.clamp_min(eps)
    l = torch.log(x) # [B,3,H,W]
    l_mean = l.mean(dim=1, keepdim=True) # [B,1,H,W]
    return l, l_mean # [B,3,H,W] 

def chromaticity_loss(enh: torch.Tensor,
                      orig: torch.Tensor,
                      eps: float = 1e-6,
                      reduction: str = 'mean',
                      ignore_dark_pixels: bool = False,
                      valid_mask: torch.Tensor = None,
                      batch_data_samples = None,
                      loss_type: str = 'cosine',
                      thres: float = 0.02,
                      dark_mask: torch.Tensor = None,
                      n2s_mask: torch.Tensor = None,
                      weight: torch.Tensor = None,
                      training: bool = False
                      ) -> torch.Tensor:
    """
    Chromaticity consistency loss:
     RGB ，

    Args:
        enh: , shape [B, 3, H, W]
        orig: , shape [B, 3, H, W]
        eps: 
        reduction: 'mean' | 'sum' | 'none'
        weight_dark_pixels: （ loss ）
        valid_mask: mask, shape [B, H, W], 1 ，0 padding
        batch_data_samples: mmdet ， valid_mask（）
        loss_type: 'cosine' | 'l1' L1
        dark_mask: mask, shape [B, H, W], 1 ，，0 ，
        n2s_mask: N2S mask, shape [H, W], 1 N2S，0 N2S
        weight: weight，defaultISP，lossshape [B, H, W]
    Returns:
         loss（ reduction != 'none'）
    """
    assert enh.shape == orig.shape, "enhanced and original must have same shape"
    assert enh.size(1) == 3, "expect 3-channel RGB images"
    lc_centered_orig_mean = lc_centered_enh_mean = None

    # float，
    enh = enh.float()
    orig = orig.float()

    B, C, H, W = enh.shape
    loss_desat = torch.zeros((B, H, W), device=enh.device, dtype=enh.dtype)

    # batch_data_samples valid_mask（）
    if batch_data_samples is not None and valid_mask is None:
        valid_mask = torch.zeros((B, H, W), device=enh.device, dtype=enh.dtype)
        for i, data_sample in enumerate(batch_data_samples):
            img_shape = data_sample.metainfo.get('img_shape', (H, W))
            H_img, W_img = img_shape[:2]
            valid_mask[i, :H_img, :W_img] = 1.0

    if n2s_mask is not None:
        n2s_mask = n2s_mask.unsqueeze(0)
        valid_mask = valid_mask * n2s_mask

    # # valid_mask padding mask，lossvalid_mask
    # orig = orig * valid_mask.unsqueeze(1)
    # enh = enh * valid_mask.unsqueeze(1)
    
    # chromaticity = , 
    c_orig = F.normalize(orig, p=2, dim=1, eps=eps) # [B, 3, H, W]
    c_enh = F.normalize(enh, p=2, dim=1, eps=eps) # [B, 3, H, W]
    num_valid = valid_mask.sum(dim=[1,2]).clamp_min(1) # [B]

    if loss_type == 'cosine':
        sim = (c_enh * c_orig).sum(dim=1) # [B, H, W] cosine_similarity
        loss_map = abs(1 - sim) * valid_mask # [B, H, W]

    elif loss_type == 'L1':
        loss_map = torch.abs(c_enh - c_orig).sum(dim=1) * valid_mask # [B, H, W]

    elif loss_type == 'L2':
        loss_map = ((c_enh - c_orig) ** 2).sum(dim=1) * valid_mask # [B, H, W]

    elif loss_type == 'L1_n2s':
        loss_map = torch.abs(enh - orig).sum(dim=1) * valid_mask # [B, H, W]

    elif loss_type == 'L2_n2s':
        loss_map = ((enh - orig) ** 2).sum(dim=1) * valid_mask # [B, H, W]

    elif loss_type == 'softplus':
        # loss0.30103,，，
        sim = (c_enh * c_orig).sum(dim=1).clamp(-1+1e-4, 1-1e-4)
        gap = (1 - sim).clamp_min(0)
        loss_map = (F.softplus(20 * gap) - math.log(2.0)) * valid_mask # 20,

    elif loss_type == 'log_chroma_l1':
        lc_orig = log_chroma(orig, eps)
        lc_enh = log_chroma(enh, eps)
        loss_map = torch.abs(lc_enh - lc_orig).sum(dim=1) * valid_mask # [B,H,W]

    elif loss_type == 'log_chroma_l2':
        lc_orig = log_chroma(orig, eps)
        lc_enh = log_chroma(enh, eps)
        loss_map = ((lc_enh - lc_orig) ** 2).sum(dim=1) * valid_mask

    elif loss_type == 'log_chroma_centered_cosine':
        log_orig, lc_centered_orig_mean = log_chroma_centered(orig) # [B,3,H,W]
        log_enh, lc_centered_enh_mean = log_chroma_centered(enh)
        lc_centered_orig = log_orig - lc_centered_orig_mean
        lc_centered_enh = log_enh - lc_centered_enh_mean
        lc_centered_orig_norm = F.normalize(lc_centered_orig, dim=1, eps=1e-6)
        lc_centered_enh_norm = F.normalize(lc_centered_enh, dim=1, eps=1e-6)
        sim = (lc_centered_orig_norm * lc_centered_enh_norm).sum(dim=1) # [B,H,W]
        loss_map = (1 - sim) * valid_mask

        # ，，，
        mag_a = torch.sqrt((lc_centered_orig*lc_centered_orig).sum(dim=1) + 1e-6) # orig chroma magnitude
        mag_b = torch.sqrt((lc_centered_enh*lc_centered_enh).sum(dim=1) + 1e-6) # enh chroma magnitude
        tau = 0.95 # ，1.0,
        # smooth hinge ( ReLU )
        beta = 20.0
        
        # TODO：loss_desatwarmup
        # ：
        gap = torch.log(tau * mag_a + 1e-6) - torch.log(mag_b + 1e-6) # >0 
        loss_desat = (F.softplus(beta * gap) - math.log(2.0)) / beta # relu，
        loss_desat = F.relu(loss_desat)
        # # ： desat ，（）
        k_size = 9
        pad = k_size // 2
        mag_a_ds = F.avg_pool2d(mag_a.unsqueeze(1), kernel_size=k_size, stride=1, padding=pad, count_include_pad=False).squeeze(1)
        mag_b_ds = F.avg_pool2d(mag_b.unsqueeze(1), kernel_size=k_size, stride=1, padding=pad, count_include_pad=False).squeeze(1)
        gap_ds = torch.log(tau*mag_a_ds+1e-6) - torch.log(mag_b_ds+1e-6)
        loss_desat = F.softplus(beta*gap_ds)/beta
        
        loss_desat = loss_desat * valid_mask

    if weight is not None:
        loss_map = loss_map * weight
        loss_desat = loss_desat * weight

    if ignore_dark_pixels:
        # ，
        # weight，，
        if dark_mask is None:
            intensity = torch.linalg.norm(orig, dim=1) # [B, H, W]
            dark_mask = (intensity > thres).to(orig.dtype) * valid_mask
        loss_map = loss_map * dark_mask
        num_valid = (valid_mask * dark_mask).sum(dim=[1,2]).clamp_min(1) # [B]

    loss_map_sum = loss_map.sum(dim=[1,2]) # [B]
    loss_desat_sum = loss_desat.sum(dim=[1,2]) # [B]

    vis_map = None if training else loss_map[0].detach().cpu().numpy()

    if reduction == 'mean':
        return (loss_map_sum / num_valid).mean(), (loss_desat_sum / num_valid).mean(), vis_map, \
            lc_centered_orig_mean, lc_centered_enh_mean
    elif reduction == 'sum':
        return (loss_map_sum / num_valid).sum(), (loss_desat_sum / num_valid).sum(), vis_map, \
            lc_centered_orig_mean, lc_centered_enh_mean
    elif reduction == 'none':
        return loss_map_sum / num_valid, loss_desat_sum / num_valid, vis_map, \
            lc_centered_orig_mean, lc_centered_enh_mean
    else:
        raise ValueError(f"Unsupported reduction: {reduction}")
    
    
def chroma_loss_ycbcr(origin_ycbcr: torch.Tensor, 
                      enhanced_ycbcr: torch.Tensor,
                      valid_mask: torch.Tensor = None,
                      eps: float = 1e-6,
                      reduction: str = 'mean',
                      ) -> torch.Tensor:
    """
    CbCr 
    """
    B, C, H, W = origin_ycbcr.shape
    assert origin_ycbcr.shape == enhanced_ycbcr.shape, "origin_ycbcr and enhanced_ycbcr must have same shape"
    
    loss = torch.abs(origin_ycbcr[:, 1:] - enhanced_ycbcr[:, 1:]).sum(dim=1) * valid_mask
    
    if use_soft_gating:
        if ignore_dark_pixels:
            raise ValueError("Choose either ignore_dark_pixels (hard) or use_soft_gating (soft), not both.")
        luma = Y_o[:, 0] # [B,H,W] use orig luma for reliability
        ramp = ((luma - t0) / max(t1 - t0, 1e-6)).clamp(0.0, 1.0)
        w = (w_min + (1.0 - w_min) * ramp) * vm
        weight = weight * w
    
    # Reduce
    denom = weight.sum(dim=[1, 2]).clamp_min(1.0) # [B]
    loss_per_img = (loss_map * weight).sum(dim=[1, 2]) / denom # [B]
    
    return loss_per_img.mean()
    

# loss
def exposure_loss(enhanced_gray_image: torch.Tensor,
                  target_exposure: float = 0.2,
                  reduction: str = 'mean',
                  valid_mask: torch.Tensor = None,
                  patch_size: int = 4,
                  adaptive_lift_ratio: float = 1.0,
                  training: bool = True,
                  exposure_loss_weight: torch.Tensor = None,
                  exposure_loss_type: str = ['L2', 'L1'],
                  ignore_dark_pixels: bool = False,
                  dark_mask: torch.Tensor = None,
                  reference_gray_image: torch.Tensor = None,
                  ) -> torch.Tensor:
    """
    Patch-wise exposure loss with sliding window:
    valid，padding
    
    Args:
        enhanced_gray_image: [B, H, W] （）
        target_exposure: 
        reduction: 'mean' | 'sum' | 'none'
        valid_mask: [B, H, W] mask，1 ，0 padding
        patch_size: （16）
        exposure_loss_weight: [global loss weight, local loss weight] Loss 
        ignore_dark_pixels: losspatch loss
        dark_mask: mask, shape [B, H, W], 1 ，，0 ，
            patch loss
        reference_gray_image: [B, H, W] （DefaultISP），loss
            patchreference>=target，reference
    Returns:
        (loss, mean_exposure) tuple
    """
    B, H, W = enhanced_gray_image.shape
    patch_exposure_map = patch_loss_map = patch_dark_weight = None
    
    # channel : [B, 1, H, W]
    img = enhanced_gray_image.unsqueeze(1)
    mask = valid_mask.unsqueeze(1)

    # patch_size None 
    if exposure_loss_weight[0] > 0:
        global_mean_exposure = (enhanced_gray_image * valid_mask).sum(dim=[1,2]) / valid_mask.sum(dim=[1,2]).clamp_min(1e-6) # [B]
        if exposure_loss_type[0] == 'L2':
            global_loss = F.relu(target_exposure - global_mean_exposure) ** 2 # , ，
        elif exposure_loss_type[0] == 'L1':
            global_loss = F.relu(target_exposure - global_mean_exposure) # L1 loss, 
        # ，patch_exposure_map，
        if not training:
            patch_sum = F.avg_pool2d(img * mask, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2) # [B, 1, H', W']
            patch_valid_count = F.avg_pool2d(mask, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2) # [B, 1, H', W']
            # patch
            patch_mean = patch_sum / patch_valid_count.clamp_min(1e-6) # [B, 1, H', W']
            patch_exposure_map = patch_mean[0, 0].detach().cpu().numpy()
    else:
        global_loss = torch.zeros((B,), device=enhanced_gray_image.device, dtype=enhanced_gray_image.dtype)
        global_mean_exposure = torch.zeros((B,), device=enhanced_gray_image.device, dtype=enhanced_gray_image.dtype)

    # exposure_loss_weight[1] > 0 patch loss
    if exposure_loss_weight[1] > 0:
        # mask，patch
        # avg_pool2d ， patch_size^2 
        patch_img = img * mask
        patch_mask = mask
        if ignore_dark_pixels:
            patch_img = patch_img * dark_mask.unsqueeze(1)
            patch_mask = patch_mask * dark_mask.unsqueeze(1)
        patch_sum = F.avg_pool2d(patch_img, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2) # [B, 1, H', W']
        patch_valid_count = F.avg_pool2d(patch_mask, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2) # [B, 1, H', W']
        
        # patch
        patch_mean = patch_sum / patch_valid_count.clamp_min(1) # [B, 1, H', W']
        
        # patch（，1）
        valid_patches = (patch_valid_count > 0).float() # [B, 1, H', W']
        
        # reference，loss
        if reference_gray_image is not None:
            # referencepatch mean
            ref_img = reference_gray_image.unsqueeze(1)
            ref_patch_img = ref_img * mask
            if ignore_dark_pixels:
                ref_patch_img = ref_patch_img * dark_mask.unsqueeze(1)
            ref_patch_sum = F.avg_pool2d(ref_patch_img, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2)
            ref_patch_mean = ref_patch_sum / patch_valid_count.clamp_min(1) # [B, 1, H', W']
            
            # ===== ：loss，patch mean，ref img =====
            # # ：referencepatch
            # # - ref < target: = target（）
            # # - ref >= target: = ref（，）
            # # - sigmoidsoft transition，hard boundary
            
            # # sigmoid soft blending， target_exposure 
            # temperature = 50.0 # ，hard threshold
            # blend_weight = torch.sigmoid(temperature * (ref_patch_mean - target_exposure))
            # # blend_weight: ref << target 0，ref >> target 1
            
            # # ： target ref
            # adaptive_target = target_exposure * (1 - blend_weight) + ref_patch_mean * blend_weight
            # if exposure_loss_type[1] == 'L2':
            # # L2 loss: patch_mean adaptive_target
            # patch_loss_map = ((patch_mean - adaptive_target) ** 2) * valid_patches
            # elif exposure_loss_type[1] == 'L1':
            # patch_loss_map = torch.abs(patch_mean - adaptive_target) * valid_patches
            # ================================================================================
            
            
            # ----- : ，L_spaglobal exposure loss -----
            # temperature = 50.0
            # bright_weight = torch.sigmoid(temperature * (ref_patch_mean - target_exposure))
            # # ref img，loss
            # over = patch_mean - ref_patch_mean

            # beta = 50.0 # ReLU
            # smooth_hinge = F.softplus(beta * over) / beta # ~ relu(over)
            # if exposure_loss_type[1] == 'L2':
            # patch_loss_map = (smooth_hinge ** 2) * valid_patches * bright_weight
            # elif exposure_loss_type[1] == 'L1':
            # patch_loss_map = abs(smooth_hinge) * valid_patches * bright_weight
            # -------------------------------------------------------------------------
            
            # === ：，， =====
            # t(r)=r + max(E−r,0)*clip(r/E,0,1)
            
            # r 0 ，clip(r/E) 0， t(r) r
            # ，

            # 0 < r < E ，t(r) r E 
            # ，，，

            # r >= E ，t(r)=r
            # ， reference 
            
            E = target_exposure
            r = ref_patch_mean

            # no extra threshold / no temperature
            lift_ratio = (adaptive_lift_ratio * r / (E + 1e-6)).clamp(0.0, 1.0)
            adaptive_target = r + F.relu(E - r) * lift_ratio

            err = patch_mean - adaptive_target

            if exposure_loss_type[1] == 'L2':
                patch_loss_map = (err ** 2) * valid_patches
            elif exposure_loss_type[1] == 'L1':
                patch_loss_map = torch.abs(err) * valid_patches

            # # ：patch_mean target reference 
            
            # margin（ if-else，）
            # r <= 0.6: 0.1
            # 0.6 < r <= 0.8: 0.05
            # r > 0.8: 0.0 ()
            # margin = torch.where(r <= 0.5, 0.1, torch.where(r <= 0.55, 0.05, 0.0))
            # overexposure_amount = F.relu(patch_mean - torch.max(E * torch.ones_like(r), r + margin))
            
            overexposure_amount = F.relu(patch_mean - torch.max(0.6 * torch.ones_like(r), r))
            try:
                weight = exposure_loss_weight[2]
            except:
                weight = 5.0
            overexposure_penalty = weight * overexposure_amount * valid_patches
            patch_loss_map = patch_loss_map + overexposure_penalty
            # =========================================================
            
            
            # ---- ：exposure loss， ------
            # E_low = target_exposure - 0.05
            # E_high = target_exposure + 0.05
            # beta = 20.0
            # lambda_over = 2.0

            # r = ref_patch_mean
            # p = patch_mean

            # w = (r / (E_high + 1e-6)).clamp(0.0, 1.0)

            # lower = r + F.relu(E_low - r) * w
            # upper = r + F.relu(E_high - r) * w

            # low_mask = ((E_low - r) / (E_low + 1e-6)).clamp(0.0, 1.0)

            # under = low_mask * (F.softplus(beta * (lower - p)) / beta)
            # over = F.softplus(beta * (p - upper)) / beta

            # patch_loss_map = (under**2 + lambda_over * over**2) * valid_patches
            # ------------------------------------------------------------------
            
        else:
            # reference，
            patch_loss_map = ((patch_mean - target_exposure) ** 2) * valid_patches # [B, 1, H', W']
        
        # ，patchloss
        num_valid_patches = valid_patches.sum(dim=[1,2,3]).clamp_min(1) # [B]
        patch_loss = patch_loss_map.sum(dim=[1,2,3]) / num_valid_patches # [B]
        patch_mean_exposure = (patch_mean * valid_patches).sum(dim=[1,2,3]) / num_valid_patches # [B]
        
        if not training:
            patch_exposure_map = patch_mean[0, 0].detach().cpu().numpy()
        
        # tensorpatch_meanvalid_patches，TV loss
        patch_mean_tensor = patch_mean # [B, 1, H', W'] 
        valid_patches_tensor = valid_patches # [B, 1, H', W']
    else:
        patch_loss = torch.zeros((B,), device=enhanced_gray_image.device, dtype=enhanced_gray_image.dtype)
        patch_mean_exposure = torch.zeros((B,), device=enhanced_gray_image.device, dtype=enhanced_gray_image.dtype)
        
        # patch loss，patch_meanTV loss
        # mask（dark_mask）patch_mean
        patch_sum = F.avg_pool2d(img * mask, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2)
        patch_valid_count = F.avg_pool2d(mask, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2)
        patch_mean_tensor = patch_sum / patch_valid_count.clamp_min(1) # [B, 1, H', W']
        valid_patches_tensor = (patch_valid_count > 0).float() # [B, 1, H', W']
    
    # ：
    # - global_loss, patch_loss: loss
    # - global_mean_exposure, patch_mean_exposure: 
    # - patch_exposure_map: numpy
    # - patch_mean_tensor, valid_patches_tensor: tensor，TV loss（）
    return global_loss.mean(), patch_loss.mean(), global_mean_exposure.mean(), \
        patch_mean_exposure.mean(), patch_exposure_map, patch_mean_tensor, valid_patches_tensor, \
        None if training else patch_loss_map


def compute_patch_exposure_map(gray_image: torch.Tensor,
                                valid_mask: torch.Tensor = None,
                                patch_size: int = 16) -> "np.ndarray":
    """
     patch-wise map（， loss）
    
    Args:
        gray_image: [B, H, W] 
        valid_mask: [B, H, W] mask，1 ，0 padding
        patch_size: （16）
    
    Returns:
        patch_exposure_map: numpy array [H', W']，patch
    """
    import numpy as np
    B, H, W = gray_image.shape
    
    if valid_mask is None:
        valid_mask = torch.ones_like(gray_image)
    
    img = gray_image.unsqueeze(1) # [B, 1, H, W]
    mask = valid_mask.unsqueeze(1) # [B, 1, H, W]
    
    patch_sum = F.avg_pool2d(img * mask, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2)
    patch_valid_count = F.avg_pool2d(mask, kernel_size=patch_size, stride=patch_size) * (patch_size ** 2)
    patch_mean = patch_sum / patch_valid_count.clamp_min(1e-6) # [B, 1, H', W']
    
    return patch_mean[0, 0].detach().cpu().numpy()


def L_color(x, valid_mask=None, loss_type: str = 'L2'):
    B, C, H, W = x.shape
    
    valid_mask = valid_mask.unsqueeze(1)
    x = x * valid_mask

    mean_rgb = torch.sum(x,[2,3],keepdim=True) / valid_mask.sum(dim=[2,3], keepdim=True).clamp_min(1e-6) # [B, 3, 1, 1]
    mr,mg, mb = torch.split(mean_rgb, 1, dim=1)
    Drg = torch.pow(mr-mg,2)
    Drb = torch.pow(mr-mb,2)
    Dgb = torch.pow(mb-mg,2)

    if loss_type == 'L1':
        k = torch.abs(Drg) + torch.abs(Drb) + torch.abs(Dgb)
    elif loss_type == 'L2':
        k = torch.pow(torch.pow(Drg,2) + torch.pow(Drb,2) + torch.pow(Dgb,2), 0.5)
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")

    return k.mean()

def relaxed_L_color(x, valid_mask=None, loss_type: str = 'L2', margin: float = 0.05):
    """
     (Relaxed Color Constancy Loss)
    
    Args:
        x: Tensor, shape [B, 3, H, W]
        valid_mask: Tensor, shape [B, H, W]
        loss_type: 'L1' 'L2'
        margin: 0.05 0.05 ， Loss
    """
    B, C, H, W = x.shape
    
    # 1. RGB ( Mask)
    if valid_mask is not None:
        valid_mask = valid_mask.unsqueeze(1)
        x = x * valid_mask
        mean_rgb = torch.sum(x, [2, 3]) / valid_mask.sum(dim=[2, 3]).clamp_min(1.0) # [B, 3, 1, 1]
    else:
        # mask， mean 
        mean_rgb = torch.mean(x, dim=[2, 3])
        
    mr, mg, mb = torch.split(mean_rgb, 1, dim=1)
    
    # 2. (Absolute Differences)
    diff_rg = torch.abs(mr - mg)
    diff_rb = torch.abs(mr - mb)
    diff_gb = torch.abs(mb - mg)
    
    # 3. Margin (Relaxation )
    # F.relu (Dead Zone)：
    # margin，(diff - margin) ，ReLU 0， Loss
    # margin， Loss
    relaxed_rg = F.relu(diff_rg - margin)
    relaxed_rb = F.relu(diff_rb - margin)
    relaxed_gb = F.relu(diff_gb - margin)
    
    # 4. Loss
    if loss_type == 'L1':
        # L1 
        k = relaxed_rg + relaxed_rb + relaxed_gb
    elif loss_type == 'L2':
        # L2 (MSE) 
        k = torch.pow(relaxed_rg, 2) + torch.pow(relaxed_rb, 2) + torch.pow(relaxed_gb, 2)
    else:
        raise ValueError(f"Unsupported loss type: {loss_type}")

    return k.mean()

def tv_loss_weighted_channelwise(x: torch.Tensor,
                     valid_mask: torch.Tensor = None,
                     weight_map: torch.Tensor = None,
                     eps: float = 1e-3,
                     training: bool = False) -> torch.Tensor:
    """
    Weighted Charbonnier TV loss.

    Args:
        x: [B, C, H, W]
        valid_mask: [B, H, W] in {0,1} or bool. If None, all valid.
        weight_map: [B, H, W] in [0,1] (or any nonneg). If None, uniform weight.
                    This is a *pixel weight*, internally converted to *edge weight*
                    by averaging adjacent pixels for dx/dy.
        eps: Charbonnier epsilon.

    Returns:
        scalar loss
    """
    B, C, H, W = x.shape
    device = x.device
    dtype = x.dtype

    if valid_mask is None:
        valid_mask = torch.ones((B, 1, H, W), device=device, dtype=dtype)
    else:
        valid_mask = valid_mask.unsqueeze(1).to(dtype)

    if weight_map is None:
        weight_map = torch.ones((B, 1, H, W), device=device, dtype=dtype)
    else:
        if weight_map.dim() == 3:
            weight_map = weight_map.unsqueeze(1).to(dtype)
        elif weight_map.dim() == 4:
            weight_map = weight_map.to(dtype)
        else:
            raise ValueError(f"Unsupported weight_map dimension: {weight_map.dim()}")

    # forward differences
    dx = x[..., :, 1:] - x[..., :, :-1] # [B,C,H,W-1]
    dy = x[..., 1:, :] - x[..., :-1, :] # [B,C,H-1,W]

    # valid edge masks
    mx = valid_mask[..., :, 1:] * valid_mask[..., :, :-1] # [B,1,H,W-1]
    my = valid_mask[..., 1:, :] * valid_mask[..., :-1, :] # [B,1,H-1,W]

    # edge weights (average of two pixels forming an edge)
    wx = 0.5 * (weight_map[..., :, 1:] + weight_map[..., :, :-1]) # [B,1,H,W-1]
    wy = 0.5 * (weight_map[..., 1:, :] + weight_map[..., :-1, :]) # [B,1,H-1,W]

    # Charbonnier
    loss_x = torch.sqrt(dx * dx + eps * eps) * mx * wx
    loss_y = torch.sqrt(dy * dy + eps * eps) * my * wy

    denom = mx.sum() + my.sum()
    denom = denom.clamp_min(1.0)
    
    return (loss_x.sum() + loss_y.sum()) / (denom * C), (None if training else loss_x), (None if training else loss_y)


def tv_loss_relative_isotropic_edge_aware(x: torch.Tensor,
                                          valid_mask: torch.Tensor = None,
                                          weight_map: torch.Tensor = None,
                                          tau: float = 0.3,
                                          eps: float = 1e-6,
                                          training: bool = False) -> tuple:
    """ TV loss：TV（scale-invariant），TV

    ： max(|x_i|, tau) per-element 
      - |x_i| >> tau（）: loss |dx|/|x_i| → 
      - |x_i| << tau（off-diagonal）: loss |dx|/tau → TV/tau

    tau ： tau scale-invariant，
     tau TV， loss 
    """
    B, C, H, W = x.shape
    device = x.device
    dtype = x.dtype

    if valid_mask is None:
        valid_mask = torch.ones((B, 1, H, W), device=device, dtype=dtype)
    else:
        valid_mask = valid_mask.unsqueeze(1).to(dtype)

    if weight_map is None:
        weight_map = torch.ones((B, 1, H, W), device=device, dtype=dtype)
    else:
        if weight_map.dim() == 3:
            weight_map = weight_map.unsqueeze(1).to(dtype)
        elif weight_map.dim() == 4:
            weight_map = weight_map.to(dtype)

    dx = x[..., :-1, 1:] - x[..., :-1, :-1]
    dy = x[..., 1:, :-1] - x[..., :-1, :-1]

    # per-element ：clamp tau 
    # （TV）， tau （TV）
    local_mag = torch.abs(x[..., :-1, :-1]).clamp_min(tau) # [B, C, H-1, W-1]
    dx_adaptive = torch.abs(dx) / local_mag
    dy_adaptive = torch.abs(dy) / local_mag

    m_top_left = valid_mask[..., :-1, :-1]
    m_top_right = valid_mask[..., :-1, 1:]
    m_bottom_left = valid_mask[..., 1:, :-1]
    m = m_top_left * m_top_right * m_bottom_left

    w = weight_map[..., :-1, :-1]

    grad_mag = (dx_adaptive + dy_adaptive) * m * w

    denom = m.sum(dim=[1, 2, 3]).clamp_min(1.0)
    loss_per_img = grad_mag.sum(dim=[1, 2, 3]) / (denom * C)

    return loss_per_img.mean(), (None if training else dx_adaptive), (None if training else dy_adaptive)


def tv_loss_isotropic_edge_aware(x: torch.Tensor,
                                 valid_mask: torch.Tensor = None,
                                 weight_map: torch.Tensor = None,
                                 training: bool = False,
                                 eps: float = 1e-6) -> torch.Tensor:
    B, C, H, W = x.shape
    device = x.device
    dtype = x.dtype

    if valid_mask is None:
        valid_mask = torch.ones((B, 1, H, W), device=device, dtype=dtype)
    else:
        valid_mask = valid_mask.unsqueeze(1).to(dtype)

    if weight_map is None:
        weight_map = torch.ones((B, 1, H, W), device=device, dtype=dtype)
    else:
        if weight_map.dim() == 3:
            weight_map = weight_map.unsqueeze(1).to(dtype)
        elif weight_map.dim() == 4:
            weight_map = weight_map.to(dtype)
        else:
            raise ValueError(f"Unsupported weight_map dimension: {weight_map.dim()}")

    # 1. dx dy ( [B, C, H-1, W-1])
    # dx dy 
    dx = x[..., :-1, 1:] - x[..., :-1, :-1]
    dy = x[..., 1:, :-1] - x[..., :-1, :-1]

    # 2. Mask Weight
    # [:-1, :-1]， Mask Weight ， Mean/Min
    # mask ， loss
    m_top_left = valid_mask[..., :-1, :-1]
    m_top_right = valid_mask[..., :-1, 1:]
    m_bottom_left = valid_mask[..., 1:, :-1]
    
    # （ AND ）
    m = m_top_left * m_top_right * m_bottom_left
    
    w = weight_map[..., :-1, :-1]
    
    # # Weight (：)
    # # ，
    # w_base = weight_map[..., :-1, :-1]
    # w_right = weight_map[..., :-1, 1:]
    # w_down = weight_map[..., 1:, :-1]
    # w = torch.min(torch.min(w_base, w_right), w_down)

    # 3. (Isotropic Magnitude)
    # xy ， L2 
    # dx, dy = dx **2, dy **2
    # grad_mag = torch.sqrt(dx + dy + eps)
    
    dx, dy = torch.abs(dx), torch.abs(dy)
    grad_mag = dx + dy

    # 4. Mask
    loss = grad_mag * m * w

    # ：，
    # denom = m.sum(dim=[1,2,3]).clamp_min(1.0)
    # ：，valid maskweight，edge
    denom = (w * m > 0.0).sum(dim=[1,2,3]).clamp_min(1.0)
    loss_per_img = loss.sum(dim=[1,2,3]) / (denom * C)
    
    # C ，Loss 
    return loss_per_img.mean(), (None if training else dx), (None if training else dy)


def tv_loss_weighted_vector(
    x: torch.Tensor,
    valid_mask: torch.Tensor = None,
    weight_map: torch.Tensor = None,
    eps: float = 1e-3,
    denom_eps: float = 1e-6,
    training: bool = False,
) -> torch.Tensor:
    """
    TV loss，，

    Weighted vectorial (group) TV loss (Charbonnier on channel-L2 magnitude).

    x: [B,C,H,W] (C can be 8 for your multi-parameter field)
    valid_mask: [B,H,W] or [B,1,H,W]
    weight_map: [B,H,W] or [B,1,H,W] pixel-wise nonneg weights (precomputed)
                Internally converted to edge weights.
    eps: Charbonnier epsilon.
    """
    B, C, H, W = x.shape
    device, dtype = x.device, x.dtype

    if valid_mask is None:
        valid_mask = torch.ones((B, 1, H, W), device=device, dtype=dtype)
    else:
        valid_mask = valid_mask.unsqueeze(1).to(dtype)

    if weight_map is None:
        weight_map = torch.ones((B, 1, H, W), device=device, dtype=dtype)
    else:
        if weight_map.dim() == 3:
            weight_map = weight_map.unsqueeze(1).to(dtype)
        elif weight_map.dim() == 4:
            weight_map = weight_map.to(dtype)
        else:
            raise ValueError(f"Unsupported weight_map dimension: {weight_map.dim()}")

    # forward differences
    dx = x[:, :, :, 1:] - x[:, :, :, :-1] # [B,C,H,W-1]
    dy = x[:, :, 1:, :] - x[:, :, :-1, :] # [B,C,H-1,W]

    # valid edge masks
    mx = valid_mask[:, :, :, 1:] * valid_mask[:, :, :, :-1] # [B,1,H,W-1]
    my = valid_mask[:, :, 1:, :] * valid_mask[:, :, :-1, :] # [B,1,H-1,W]

    # edge weights (average of two pixels)
    wx = 0.5 * (weight_map[:, :, :, 1:] + weight_map[:, :, :, :-1]) # [B,1,H,W-1]
    wy = 0.5 * (weight_map[:, :, 1:, :] + weight_map[:, :, :-1, :]) # [B,1,H-1,W]

    # vector magnitude across channels (channel-coupled)
    # mag_x: [B,1,H,W-1], mag_y: [B,1,H-1,W]
    mag_x = torch.sqrt((dx * dx).sum(dim=1, keepdim=True) + eps * eps)
    mag_y = torch.sqrt((dy * dy).sum(dim=1, keepdim=True) + eps * eps)

    loss_x = mag_x * mx * wx
    loss_y = mag_y * my * wy

    denom = mx.sum() + my.sum()
    denom = denom.clamp_min(denom_eps)
    return (loss_x.sum() + loss_y.sum()) / (denom * C), (None if training else loss_x), (None if training else loss_y)

def dark_weight_smoothstep(y_orig: torch.Tensor,
                           valid_mask: torch.Tensor,
                           tau: float = 0.10) -> torch.Tensor:
    t = (y_orig / max(tau, 1e-6)).clamp(0.0, 1.0) # [B,1,H,W]
    smooth = 3 * t**2 - 2 * t**3
    w = (1.0 - smooth) * valid_mask.float() # [B,H,W]
    return w


def saturation_loss_ycbcr(
    ycbcr_enh: torch.Tensor,
    ycbcr_orig: torch.Tensor,
    valid_mask: torch.Tensor,
    eps: float = 1e-3,
    mode: str = "relative",
    margin: float = 0.0,
    training: bool = False,
    dark_weight: torch.Tensor = None,
) -> torch.Tensor:
    """
    Saturation-like penalty based on Y and chroma magnitude.

    Define:
        chroma_mag = sqrt(Cb^2 + Cr^2)
        sat = chroma_mag / (Y + eps)

    Modes:
        - 'absolute': penalize sat_enh (usually with a dark-region weight_map outside)
        - 'relative': penalize ReLU(sat_enh - sat_orig - margin)

    Args:
        y_enh: [B,1,H,W]
        cbcr_enh: [B,2,H,W]
        valid_mask: [B,H,W]
        y_orig/cbcr_orig: required if mode='relative'
        training: ，True, ，
    """
    ycbcr_enh = ycbcr_enh.float()
    ycbcr_orig = ycbcr_orig.float()
    valid_mask = valid_mask.unsqueeze(1) # [B,1,H,W]
    sat_orig, chroma_orig = None, None
    vis_info = {}

    # Cb Cr0.5bias，lossbias
    # inplace，
    ycbcr_enh_new = ycbcr_enh.clone()
    ycbcr_orig_new = ycbcr_orig.clone()
    ycbcr_enh_new[:, 1:] = ycbcr_enh_new[:, 1:] - 0.5
    ycbcr_orig_new[:, 1:] = ycbcr_orig_new[:, 1:] - 0.5

    chroma_enh = torch.sqrt((ycbcr_enh_new[:, 1:] ** 2).sum(dim=1, keepdim=True) + eps ** 2) # [B,1,H,W]
    # detach，()
    sat_enh = chroma_enh / (ycbcr_enh_new[:, 0:1].detach() + eps)
 
    if mode.lower() == "absolute":
        loss_map = sat_enh * valid_mask
    elif mode.lower() == "relative":
        chroma_orig = torch.sqrt((ycbcr_orig_new[:, 1:] ** 2).sum(dim=1, keepdim=True) + eps ** 2)
        sat_orig = chroma_orig / (ycbcr_orig_new[:, 0:1] + eps)

        # 
        inc = F.relu(sat_enh - sat_orig - margin)
        loss_map = inc * valid_mask
    else:
        raise ValueError(f"mode must be 'absolute' or 'relative', got {mode}")

    if dark_weight is not None:
        loss_map = loss_map * dark_weight.unsqueeze(1)

    per_img = loss_map.sum(dim=[2, 3]) / valid_mask.sum(dim=[2, 3]).clamp_min(1.0) # [B, 1]

    if not training:
        vis_info['sat_enh'] = sat_enh
        vis_info['sat_orig'] = sat_orig
        vis_info['loss_map'] = loss_map
        vis_info['chroma_enh'] = chroma_enh
        vis_info['chroma_orig'] = chroma_orig

    return per_img.mean(), vis_info



def chroma_patch_var_loss_dark_weighted(
    cbcr: torch.Tensor, # [B,2,H,W]
    w_dark: torch.Tensor, # [B,H,W]
    valid_mask: torch.Tensor, # [B,H,W]
    patch: int = 8,
    stride: int = 8,
    eps: float = 1e-6,
) -> torch.Tensor:
    """
    Patch-wise masked variance penalty on chroma channels.

    For each patch P:
      var = E[x^2] - (E[x])^2 over valid pixels
    Weighted by mean dark weight over valid pixels in that patch.
    """
    assert cbcr.dim() == 4 and cbcr.size(1) == 2
    B, C, H, W = cbcr.shape

    vm = valid_mask.unsqueeze(1).float() # [B,1,H,W]
    wd = w_dark.unsqueeze(1).float() # [B,1,H,W]

    # unfold: [B, C*patch*patch, L]
    x = F.unfold(cbcr, kernel_size=patch, stride=stride) # [B, 2*P*P, L]
    m = F.unfold(vm, kernel_size=patch, stride=stride) # [B, 1*P*P, L]
    w = F.unfold(wd, kernel_size=patch, stride=stride) # [B, 1*P*P, L]

    P2 = patch * patch
    L = x.size(-1)

    x = x.view(B, 2, P2, L) # [B,2,P2,L]
    m = m.view(B, 1, P2, L) # [B,1,P2,L]
    w = w.view(B, 1, P2, L) # [B,1,P2,L]

    # masked counts per patch
    cnt = m.sum(dim=2, keepdim=True).clamp_min(1.0) # [B,1,1,L]

    # mean dark weight per patch (only over valid pixels)
    w_patch = (w * m).sum(dim=2, keepdim=False) / cnt.squeeze(2) # [B,1,L]
    # optionally sharpen: w_patch = w_patch ** gamma

    # masked mean and second moment
    mean = (x * m).sum(dim=2, keepdim=True) / cnt # [B,2,1,L]
    mean2 = ((x * x) * m).sum(dim=2, keepdim=True) / cnt
    var = (mean2 - mean * mean).clamp_min(0.0) # [B,2,1,L]

    # weight patches: expand w_patch to [B,2,1,L]
    w_patch = w_patch.unsqueeze(1) # [B,1,1,L]
    loss = (var * w_patch).sum() / (w_patch.sum() * 2.0 + eps) # normalize by weights & channels
    return loss


class L_spa(nn.Module):

    def __init__(self, pool_size=4):
        super(L_spa, self).__init__()
        kernel_left = torch.FloatTensor( [[0,0,0], [-1,1,0], [0,0,0]]).unsqueeze(0).unsqueeze(0)
        kernel_right = torch.FloatTensor( [[0,0,0], [0,1,-1], [0,0,0]]).unsqueeze(0).unsqueeze(0)
        kernel_up = torch.FloatTensor( [[0,-1,0], [0,1,0], [0,0,0]]).unsqueeze(0).unsqueeze(0)
        kernel_down = torch.FloatTensor( [[0,0,0], [0,1,0], [0,-1,0]]).unsqueeze(0).unsqueeze(0)
        self.weight_left = nn.Parameter(data=kernel_left, requires_grad=False)
        self.weight_right = nn.Parameter(data=kernel_right, requires_grad=False)
        self.weight_up = nn.Parameter(data=kernel_up, requires_grad=False)
        self.weight_down = nn.Parameter(data=kernel_down, requires_grad=False)
        self.pool_size = pool_size
        self.pool = nn.AvgPool2d(pool_size)

        # ()
        # 3x3， 1 
        self.erode_margin = 1 
        self.erode_ksize = 2 * self.erode_margin + 1 # kernel size = 3

    def erode_mask(self, mask: torch.Tensor) -> torch.Tensor:
        """
         mask ， margin
         padding 
        """
        if self.erode_margin <= 0:
            return mask
            
        
        # 1. ：0，1
        inv_mask = 1.0 - mask
        
        # 2. ：1（），1，
        dilated_inv = F.max_pool2d(
            inv_mask, 
            kernel_size=self.erode_ksize, 
            stride=1, 
            padding=self.erode_margin
        )
        
        # 3. ：，
        eroded_mask = 1.0 - dilated_inv
        
        return eroded_mask

    def forward(self, org, enhance, valid_mask: torch.Tensor = None,
                training: bool = False,
                ):
        if valid_mask is not None:
            # mask [B, 1, H, W]
            if valid_mask.dim() == 3:
                valid_mask = valid_mask.unsqueeze(1)
            # mask 
            if valid_mask.shape[1] == 1 and org.shape[1] > 1:
                valid_mask = valid_mask.expand(-1, org.shape[1], -1, -1)
            
            # mask ， patch 
            org_masked = org * valid_mask
            enhance_masked = enhance * valid_mask
            
            org_sum = self.pool(org_masked) * (self.pool_size ** 2)
            enhance_sum = self.pool(enhance_masked) * (self.pool_size ** 2)
            valid_count = self.pool(valid_mask) * (self.pool_size ** 2)
            
            # patch 
            org_pool = org_sum / valid_count.clamp_min(1)
            enhance_pool = enhance_sum / valid_count.clamp_min(1)
            
            # patch（）
            valid_patches = (valid_count > 0).float()
            
            # patch mask 
            valid_patches = self.erode_mask(valid_patches)
        else:
            org_pool = self.pool(org)
            enhance_pool = self.pool(enhance)
            valid_patches = None

        D_org_left = F.conv2d(org_pool, self.weight_left, padding=1)
        D_org_right = F.conv2d(org_pool, self.weight_right, padding=1)
        D_org_up = F.conv2d(org_pool, self.weight_up, padding=1)
        D_org_down = F.conv2d(org_pool, self.weight_down, padding=1)

        D_enhance_left = F.conv2d(enhance_pool, self.weight_left, padding=1)
        D_enhance_right = F.conv2d(enhance_pool, self.weight_right, padding=1)
        D_enhance_up = F.conv2d(enhance_pool, self.weight_up, padding=1)
        D_enhance_down = F.conv2d(enhance_pool, self.weight_down, padding=1)

        D_left = torch.pow(D_org_left - D_enhance_left, 2)
        D_right = torch.pow(D_org_right - D_enhance_right, 2)
        D_up = torch.pow(D_org_up - D_enhance_up, 2)
        D_down = torch.pow(D_org_down - D_enhance_down, 2)
        E = (D_left + D_right + D_up + D_down)
        
        # valid_patches patch loss
        if valid_patches is not None:
            E = E * valid_patches
            final_loss = E.sum(dim=[1,2]) / valid_patches.sum(dim=[1,2]).clamp_min(1.0)
        else:
            final_loss = E.mean()

        return final_loss.mean(), (None if training else E)


class L_spa_4D_cosine(nn.Module):
    def __init__(self, pool_size=4):
        super().__init__()
        # Kernel 
        kernel_left = torch.FloatTensor([[0,0,0], [-1,1,0], [0,0,0]]).unsqueeze(0).unsqueeze(0)
        kernel_right = torch.FloatTensor([[0,0,0], [0,1,-1], [0,0,0]]).unsqueeze(0).unsqueeze(0)
        kernel_up = torch.FloatTensor([[0,-1,0], [0,1,0], [0,0,0]]).unsqueeze(0).unsqueeze(0)
        kernel_down = torch.FloatTensor([[0,0,0], [0,1,0], [0,-1,0]]).unsqueeze(0).unsqueeze(0)
        
        self.weight_left = nn.Parameter(data=kernel_left, requires_grad=False)
        self.weight_right = nn.Parameter(data=kernel_right, requires_grad=False)
        self.weight_up = nn.Parameter(data=kernel_up, requires_grad=False)
        self.weight_down = nn.Parameter(data=kernel_down, requires_grad=False)
        
        self.pool_size = pool_size
        self.pool = nn.AvgPool2d(pool_size)
        
        # ()
        # 3x3， 1 
        self.erode_margin = 1 
        self.erode_ksize = 2 * self.erode_margin + 1 # ksize = 3

    def erode_mask(self, mask):
        """
         mask ，
        """
        if self.erode_margin <= 0:
            return mask
        
        # 1. ：01，10 ( invalid )
        inv_mask = 1.0 - mask
        
        # 2. Max Pool ( invalid )
        # 1 ()， 1
        dilated_inv = F.max_pool2d(
            inv_mask, 
            kernel_size=self.erode_ksize, 
            stride=1, 
            padding=self.erode_margin # padding=1 
        )
        
        # 3. ： mask， 1 
        eroded_mask = 1.0 - dilated_inv
        return eroded_mask
    
    def forward(self, org, enhance, valid_mask: torch.Tensor = None,
                training: bool = False,
                ):
        # 1. Pooling 
        if valid_mask is not None:
            if valid_mask.dim() == 3:
                valid_mask = valid_mask.unsqueeze(1)
            if valid_mask.shape[1] == 1 and org.shape[1] > 1:
                valid_mask = valid_mask.expand(-1, org.shape[1], -1, -1)
            
            org_masked = org * valid_mask
            enhance_masked = enhance * valid_mask
            
            org_sum = self.pool(org_masked) * (self.pool_size ** 2)
            enhance_sum = self.pool(enhance_masked) * (self.pool_size ** 2)
            valid_count = self.pool(valid_mask) * (self.pool_size ** 2)
            
            org_pool = org_sum / valid_count.clamp_min(1)
            enhance_pool = enhance_sum / valid_count.clamp_min(1)
            valid_patches = (valid_count > 0).float()
        else:
            org_pool = self.pool(org)
            enhance_pool = self.pool(enhance)
            valid_patches = None

        # 
        b, c, h, w = org_pool.shape
        
        # weight [1, 1, 3, 3]
        # [C, 1, 3, 3] groups=C
        # [0,0,0; -1,1,0; 0,0,0] 
        
        w_left = self.weight_left.expand(c, 1, 3, 3)
        w_right = self.weight_right.expand(c, 1, 3, 3)
        w_up = self.weight_up.expand(c, 1, 3, 3)
        w_down = self.weight_down.expand(c, 1, 3, 3)

        # 2. 
        # ：， pow(2)
        D_org_left = F.conv2d(org_pool, w_left, padding=1, groups=c)
        D_org_right = F.conv2d(org_pool, w_right, padding=1, groups=c)
        D_org_up = F.conv2d(org_pool, w_up, padding=1, groups=c)
        D_org_down = F.conv2d(org_pool, w_down, padding=1, groups=c)

        D_enhance_left = F.conv2d(enhance_pool, w_left, padding=1, groups=c)
        D_enhance_right = F.conv2d(enhance_pool, w_right, padding=1, groups=c)
        D_enhance_up = F.conv2d(enhance_pool, w_up, padding=1, groups=c)
        D_enhance_down = F.conv2d(enhance_pool, w_down, padding=1, groups=c)

        # 3. [B, 4*C, H, W]
        # ，
        grad_org_vec = torch.cat([D_org_left, D_org_right, D_org_up, D_org_down], dim=1)
        grad_enhance_vec = torch.cat([D_enhance_left, D_enhance_right, D_enhance_up, D_enhance_down], dim=1)

        # 4. Loss
        # Cosine Similarity [-1, 1]1，-1
        # 1， Loss = 1 - cos_sim
        # dim=1 （4）
        similarity = F.cosine_similarity(grad_org_vec, grad_enhance_vec, dim=1, eps=1e-8)
        
        # Loss Map: [B, H, W]
        loss_map = 1.0 - similarity

        # 5. Mask 
        if valid_patches is not None:
            # Mask ()
            mask_final = self.erode_mask(valid_patches)
            
            # [B, 1, H, W] -> [B, H, W] loss_map
            if mask_final.shape[1] == 1:
                mask_final = mask_final.squeeze(1)

            loss_map = loss_map * mask_final
            final_loss = loss_map.sum(dim=[1,2]) / mask_final.sum(dim=[1,2]).clamp_min(1.0)
        else:
            final_loss = loss_map.mean()

        return final_loss.mean(), (None if training else loss_map)


def sat_proxy(img, eps=1e-6):
    img = img.clamp_min(0.)
    r,g,b = img[:,0], img[:,1], img[:,2]
    dist = torch.sqrt(((r-g)**2 + (g-b)**2 + (b-r)**2)/3.0 + eps)
    maxc = img.amax(dim=1)
    return dist / (maxc + eps)

def hsv_s(img, eps=1e-6):
    img = img.clamp_min(0.)
    maxc = img.amax(dim=1)
    minc = img.amin(dim=1)
    return (maxc - minc) / (maxc + eps)

def sat_preserve_loss(orig, enh, valid_mask, eps=1e-6, pool=8):
    s0 = sat_proxy(orig, eps=eps)
    s1 = sat_proxy(enh, eps=eps)

    # ，
    if pool > 1:
        s0 = F.avg_pool2d(s0.unsqueeze(1), pool, pool).squeeze(1)
        s1 = F.avg_pool2d(s1.unsqueeze(1), pool, pool).squeeze(1)
        vm = F.avg_pool2d(valid_mask.unsqueeze(1), pool, pool).squeeze(1)
        vm = (vm > 0.5).float()
    else:
        vm = valid_mask

    # log ：
    loss = (torch.log(s1 + eps) - torch.log(s0 + eps)) ** 2
    loss = loss * vm
    
    
    return loss.sum() / vm.sum().clamp_min(1.0)


# geminilosssat_preserve_loss，
def log_chromaticity_loss(x, eps=1e-6):
    # x [0, 1] [0, 255] 
    x = x.clamp_min(eps)
    log_x = torch.log(x)
    
    r, g, b = log_x[:,0], log_x[:,1], log_x[:,2]
    
    # Log ，（/）
    dist = torch.abs(r - g) + torch.abs(g - b) + torch.abs(b - r)
    
    return dist.mean()




def sat_preserve_hinge(orig, enh, valid_mask, eps=1e-6, pool=8, tau=0.95, beta=50.0,
                       dark_weight: torch.Tensor = None,
                       vis=False, save_path=None,
                       ):
    s0 = sat_proxy(orig, eps=eps)
    s1 = sat_proxy(enh, eps=eps)

    if pool > 1:
        s0 = F.avg_pool2d(s0.unsqueeze(1), pool, pool).squeeze(1)
        s1 = F.avg_pool2d(s1.unsqueeze(1), pool, pool).squeeze(1)
        vm = F.avg_pool2d(valid_mask.unsqueeze(1), pool, pool).squeeze(1)
        vm = (vm > 0.5).float()
        if dark_weight is not None:
            dark_weight = F.avg_pool2d(dark_weight.unsqueeze(1), pool, pool).squeeze(1)
    else:
        vm = valid_mask

    # ：s1 < tau*s0
    gap = torch.log(tau*s0 + eps) - torch.log(s1 + eps) # >0 
    loss = F.softplus(beta*gap) - math.log(2.0) / beta # softplus，beta
    loss = torch.relu(loss)

    if dark_weight is not None:
        loss = loss * dark_weight

    if vis:
        fig = plt.figure()
        gs = plt.GridSpec(3, 2)
        tmp_max = max(s0[0, :50, :74].max(), s1[0, :50, :74].max())
        tmp_min = min(s0[0, :50, :74].min(), s1[0, :50, :74].min())
        ax = fig.add_subplot(gs[0, 0])
        im = ax.imshow(orig[0, :, :400, :600].permute(1,2,0).detach().cpu().numpy())
        ax.set_title('orig')
        ax = fig.add_subplot(gs[0, 1])
        im = ax.imshow(enh[0, :, :400, :600].permute(1,2,0).detach().cpu().numpy())
        ax.set_title('enh')
        ax = fig.add_subplot(gs[1, 0])
        im = ax.imshow(s0[0, :50, :74].detach().cpu().numpy(), vmin=tmp_min, vmax=tmp_max)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title('orig saturation')
        ax = fig.add_subplot(gs[1, 1])
        im = ax.imshow(s1[0, :50, :74].detach().cpu().numpy(), vmin=tmp_min, vmax=tmp_max)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title('enh saturation')
        ax = fig.add_subplot(gs[2, 0])
        im = ax.imshow(loss[0, :50, :74].detach().cpu().numpy())
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title('loss')
        ax = fig.add_subplot(gs[2, 1])
        im = ax.imshow(dark_weight[0, :50, :74].detach().cpu().numpy())
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title('dark_weight')
        plt.savefig(save_path)
        plt.close()

    loss = loss * vm
    loss = loss.sum(dim=[1,2]) / vm.sum(dim=[1,2]).clamp_min(1.0)
    return loss.mean()


def get_chroma_and_luma(img, eps=1e-6):
    """
     (Chroma) (Luma)，
    """
    img = img.clamp_min(0.)
    r, g, b = img[:,0], img[:,1], img[:,2]
    
    # (，)
    # eps sqrt(0) NaN，1e-6 
    chroma = torch.sqrt(((r-g)**2 + (g-b)**2 + (b-r)**2) / 3.0 + eps)
    
    # ()
    luma = (r + g + b) / 3.0 
    
    return chroma, luma

def sat_preserve_hinge_nodiv(orig, enh, valid_mask, pool=8, tau=1.0, beta=50.0):
    """
     Loss
    """
    # 1. 
    c0, l0 = get_chroma_and_luma(orig)
    c1, l1 = get_chroma_and_luma(enh)

    # 2. (，，)
    if pool > 1:
        c0 = F.avg_pool2d(c0.unsqueeze(1), pool, pool).squeeze(1)
        l0 = F.avg_pool2d(l0.unsqueeze(1), pool, pool).squeeze(1)
        c1 = F.avg_pool2d(c1.unsqueeze(1), pool, pool).squeeze(1)
        l1 = F.avg_pool2d(l1.unsqueeze(1), pool, pool).squeeze(1)
        
        vm = F.avg_pool2d(valid_mask.unsqueeze(1), pool, pool).squeeze(1)
        vm = (vm > 0.5).float()
    else:
        vm = valid_mask

    # 3. ： Gap (!)
    # ：C1/L1 < tau * (C0/L0) => 
    # ：tau * C0 * L1 - C1 * L0 > 0 => 
    gap = (tau * c0 * l1) - (c1 * l0)
    
    # 4. Loss
    # ， log ， ReLU
    # softplus ，， beta 
    loss = F.relu(beta * gap) 
    
    loss = loss * vm
    loss = loss.sum(dim=[1,2]) / vm.sum(dim=[1,2]).clamp_min(1.0)
    return loss.mean()


def local_std(y, k=9, eps=1e-6):
    # y: [B,H,W]
    mu = F.avg_pool2d(y.unsqueeze(1), k, 1, k//2).squeeze(1)
    mu2 = F.avg_pool2d((y*y).unsqueeze(1), k, 1, k//2).squeeze(1)
    var = (mu2 - mu*mu).clamp_min(0.)
    return torch.sqrt(var + eps)

def contrast_preserve_hinge(orig, enh, valid_mask,
                            k=9, pool=8, tau=0.95, beta=20.0,
                            eps=1e-6,
                            dark_weight: torch.Tensor = None,
                            training: bool = False,
                            ):

    c0 = local_std(orig, k=k, eps=eps)
    c1 = local_std(enh, k=k, eps=eps)

    # 
    if pool > 1:
        c0 = F.avg_pool2d(c0.unsqueeze(1), pool, pool).squeeze(1)
        c1 = F.avg_pool2d(c1.unsqueeze(1), pool, pool).squeeze(1)
        vm = F.avg_pool2d(valid_mask.unsqueeze(1), pool, pool).squeeze(1)
        vm = (vm > 0.5).float()
        if dark_weight is not None:
            dark_weight = F.avg_pool2d(dark_weight.unsqueeze(1), pool, pool).squeeze(1)
    else:
        vm = valid_mask

    # ：c1 < tau*c0
    gap = torch.log(tau*c0 + eps) - torch.log(c1 + eps)
    loss = (F.softplus(beta * gap) - math.log(2.0)) / beta
    loss = torch.relu(loss) # relu，beta

    if dark_weight is not None:
        loss = loss * dark_weight

    loss = loss * vm
    return loss.sum() / vm.sum().clamp_min(1.0), (None if training else loss)


def range_loss(x, k=20.0):
    # x<0 x>1，
    neg = F.softplus(k * (-x)) / k
    pos = F.softplus(k * (x - 1.0)) / k
    return (neg + pos).mean()


class FidelityRankingLoss(nn.Module):
    def __init__(self, vis=False, pool=4,
                 min_diff=0.00,
                 lower_bound_alpha=1.0,
                 upper_bound_alpha=2.0,
                 bright_threshold=0.1):
        super(FidelityRankingLoss, self).__init__()
        self.vis = vis
        self.pool = pool
        self.min_diff = min_diff
        self.lower_bound_alpha = lower_bound_alpha
        self.upper_bound_alpha = upper_bound_alpha
        self.bright_threshold = bright_threshold

    def forward(self, org, enhance,
                valid_mask=None,
                save_dir=None,
                img_id=None,
                max_pairs=5000,
                ):
        b, c, h, w = enhance.shape
        
        # ，，avgpool2dpatch
        if self.pool > 1:
            enhance = F.avg_pool2d(enhance, self.pool, self.pool)
            org = F.avg_pool2d(org, self.pool, self.pool)
            if valid_mask is not None:
                # valid_mask (b, h, w) (b, 1, h, w)
                if valid_mask.dim() == 3:
                    valid_mask = F.avg_pool2d(valid_mask.unsqueeze(1), self.pool, self.pool).squeeze(1)
                else:
                    valid_mask = F.avg_pool2d(valid_mask, self.pool, self.pool)
                valid_mask = (valid_mask > 0.4).float()
        
        preds = enhance.view(b, -1)
        labels = org.view(b, -1)
        
        if valid_mask is not None:
            valid_mask = valid_mask.view(b, -1)
        else:
            valid_mask = torch.ones_like(labels, dtype=torch.bool)

        zero_loss = enhance.sum() * 0.0
        total_lower_bound_loss = zero_loss
        total_upper_bound_loss = zero_loss
        total_pairs = enhance.new_zeros(())

        for i in range(b):
            pred = preds[i]
            label = labels[i]
            vm = valid_mask[i]
            
            valid_pred = pred[vm.bool()]
            valid_label = label[vm.bool()]
            
            # valid_pred 
            if valid_pred.shape[0] > max_pairs: # ， 3000-5000
                perm = torch.randperm(valid_pred.shape[0], device=valid_pred.device)[:max_pairs]
                valid_pred = valid_pred[perm]
                valid_label = valid_label[perm]
            elif valid_pred.shape[0] < 2:
                continue

            # 1. 
            # P_diff: 
            pred_diff = valid_pred.unsqueeze(1) - valid_pred.unsqueeze(0)
            # L_diff: 
            label_diff = valid_label.unsqueeze(1) - valid_label.unsqueeze(0)
            
            # --- + ---
            # ：
            diff_large_enough = (torch.abs(label_diff) > self.min_diff)
            # patch bright_threshold ，
            # ，
            both_bright = (valid_label.unsqueeze(1) > self.bright_threshold) & \
                          (valid_label.unsqueeze(0) > self.bright_threshold)
            valid_pair_mask = diff_large_enough | both_bright

            # 2. 
            sign = torch.sign(label_diff)
            
            # 3. ：
            # ： pred_diff label_diff
            # ：
            # - pred_diff (，) -> (Loss )
            # - pred_diff () -> ()
            
            # error ： - 
            # result < 0，（）
            # result > 0，（）
            # alpha，
            lower_bound = label_diff * self.lower_bound_alpha
            upper_bound = label_diff * self.upper_bound_alpha
            loss_lower_bound = -(pred_diff - lower_bound) * sign # 
            loss_upper_bound = (pred_diff - upper_bound) * sign # 
            
            # Loss
            # ()， exp 
            # ()，，
            
            # A: Soft RankNet with Fidelity
            # ： (pred_diff - label_diff) * sign >= 0 >= 
            # ，logits ，softplus 
            loss_lower_bound = F.softplus(loss_lower_bound)
            
            # ： (pred_diff - label_diff) * sign <= 0， <= 1.2
            # ，logits ，softplus 
            loss_upper_bound = F.softplus(loss_upper_bound)
            
            # 4. (Optional but recommended)
            # ，，
            # L1 ，
            # "" "" loss
            # --- lossL_spa loss ----
            # consistency_loss = F.l1_loss(pred_diff, label_diff, reduction='none')
            
            # Loss mean bool indexing NPU->CPU 
            pair_weight = valid_pair_mask.to(loss_lower_bound.dtype)
            valid_pair_count = pair_weight.sum()
            has_pairs = (valid_pair_count > 0).to(loss_lower_bound.dtype)
            denom = valid_pair_count.clamp_min(1.0)
            total_lower_bound_loss = total_lower_bound_loss + (
                (loss_lower_bound * pair_weight).sum() / denom) * has_pairs
            total_upper_bound_loss = total_upper_bound_loss + (
                (loss_upper_bound * pair_weight).sum() / denom) * has_pairs
            total_pairs = total_pairs + has_pairs
            
            # 
            if i == 0 and save_dir is not None:
                self.visualize(pred_diff, label_diff, loss_lower_bound, loss_upper_bound, save_dir, img_id)

        total_pairs = total_pairs.clamp_min(1.0)
        return total_lower_bound_loss / total_pairs, total_upper_bound_loss / total_pairs

    def visualize(self, pred_diff, label_diff, loss_lower_bound, loss_upper_bound,
                  save_dir=None, img_id=None):
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        p_d = pred_diff.detach().cpu().numpy().flatten()
        l_d = label_diff.detach().cpu().numpy().flatten()
        
        # ： y=x ， y=x （）
        axes[0].scatter(l_d[::100], p_d[::100], alpha=0.1, s=1, c='blue')
        axes[0].plot([-1, 1], [-1, 1], 'r--', label='Identity (Original Contrast)')
        axes[0].plot([-1, 1], [-self.lower_bound_alpha, self.lower_bound_alpha], 'g--', label=f'Lower Bound (x{self.lower_bound_alpha})')
        axes[0].plot([-1, 1], [-self.upper_bound_alpha, self.upper_bound_alpha], 'b--', label=f'Upper Bound (x{self.upper_bound_alpha})')
        axes[0].set_title('Label Diff vs Pred Diff')
        axes[0].set_xlabel('Original Diff')
        axes[0].set_ylabel('Enhanced Diff')
        axes[0].legend()
        
        # Loss 
        loss_lower_np = loss_lower_bound.detach().cpu().numpy().flatten()
        loss_upper_np = loss_upper_bound.detach().cpu().numpy().flatten()
        bin_edges_loss = np.linspace(min(loss_lower_np.min(), loss_upper_np.min()), 
                                     max(loss_lower_np.max(), loss_upper_np.max()), 51)
        axes[1].hist(loss_lower_np, bins=bin_edges_loss, log=True, alpha=0.7, label='Lower Bound', color='blue')
        axes[1].hist(loss_upper_np, bins=bin_edges_loss, log=True, alpha=0.7, label='Upper Bound', color='red')
        axes[1].set_title('Loss Distribution')
        axes[1].legend()
        
        # 
        axes[2].hist(l_d, bins=50, alpha=0.5, label='Org', density=True)
        axes[2].hist(p_d, bins=50, alpha=0.5, label='Enhance', density=True)
        axes[2].set_title('Diff Histogram Comparison')
        axes[2].legend()
        
        plt.tight_layout()
        
        # 
        if save_dir is not None:
            os.makedirs(save_dir, exist_ok=True)
            filename = f'{img_id}.png' if img_id is not None else 'ranking_loss_vis.png'
            save_path = os.path.join(save_dir, filename)
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            plt.close(fig)
        else:
            plt.show()
            

class HessianSmoothnessLoss(nn.Module):
    """
    Hessian Loss (Second-Order Smoothness Loss).
    
     Loss ()， ()
     (Linear Ramps)，
    
    Math:
        L = \sqrt{I_{xx}^2 + I_{yy}^2 + 2 \cdot I_{xy}^2 + \epsilon^2}
    
Hessian Loss with Safety Margin (Erosion).
    
     2 ， Mask ，
     valid=1 valid=0 
    """
    def __init__(self, eps=1e-6, margin=5):
        """
        Args:
            margin: 3~10
                     5， valid=0 5 ， Loss
        """
        super().__init__()
        self.eps = eps
        self.margin = margin
        
        # buffer（ device/dtype），
        self.register_buffer('kernel_xx',
            torch.tensor([[1., -2., 1.]]).view(1, 1, 1, 3)) # 1×3
        self.register_buffer('kernel_yy',
            torch.tensor([[1.], [-2.], [1.]]).view(1, 1, 3, 1)) # 3×1
        # 3×3 ， (i, j)
        # dxy = (x[i-1,j-1] - x[i-1,j+1] - x[i+1,j-1] + x[i+1,j+1]) / 4
        self.register_buffer('kernel_xy',
            torch.tensor([[ 0.25, 0., -0.25],
                          [ 0., 0., 0. ],
                          [-0.25, 0., 0.25]]).view(1, 1, 3, 3)) # 3×3

    def erode_mask(self, mask, margin):
        """
         mask (Erosion)
        ： max_pool2d (1-mask) ，
         mask=1 margin 
        """
        if margin <= 0:
            return mask
        
        # kernel size = 2 * margin + 1 margin
        k_size = 2 * margin + 1
        
        # 1. ：01，10
        inv_mask = 1.0 - mask
        
        # 2. Max Pool ()： 1 ( 0)， 1
        # 
        dilated_inv = F.max_pool2d(
            inv_mask, 
            kernel_size=k_size, 
            stride=1, 
            padding=margin # 
        )
        
        # 3. ： mask，
        eroded_mask = 1.0 - dilated_inv
        return eroded_mask

    def forward(self, x: torch.Tensor, valid_mask: torch.Tensor = None,
                edge_weight: torch.Tensor = None,
                training: bool = False,
                ):
        """
        Args:
            x: [B, C, H, W]
            valid_mask: [B, H, W] or [B, 1, H, W]，
            edge_weight: [B, 1, H, W] ， [1:-1, 1:-1] 
        """
        B, C, H, W = x.shape
        
        if valid_mask is None:
            valid_mask = torch.ones((B, 1, H, W), device=x.device, dtype=x.dtype)
        else:
            if valid_mask.ndim == 3:
                valid_mask = valid_mask.unsqueeze(1)
            valid_mask = valid_mask.to(x.dtype)

        # ----------------------------------------------------------------
        # []： Mask ，
        # ----------------------------------------------------------------
        safe_mask = self.erode_mask(valid_mask, self.margin)

        # ----------------------------------------------------------------
        # ( padding，)
        # ----------------------------------------------------------------
        x_flat = x.reshape(B * C, 1, H, W)
        
        # dxx: 1×3 → [BC, 1, H, W-2], output[i,j] (i, j+1)
        dxx = F.conv2d(x_flat, self.kernel_xx.to(x.dtype))
        # dyy: 3×1 → [BC, 1, H-2, W], output[i,j] (i+1, j)
        dyy = F.conv2d(x_flat, self.kernel_yy.to(x.dtype))
        # dxy: 3×3 → [BC, 1, H-2, W-2], output[i,j] (i+1, j+1)
        dxy = F.conv2d(x_flat, self.kernel_xy.to(x.dtype))
        
        # [H-2, W-2]， (1..H-2, 1..W-2)
        dxx = dxx[..., 1:-1, :] # [H,W-2] → [H-2,W-2] 1..H-2, 1..W-2
        dyy = dyy[..., :, 1:-1] # [H-2,W] → [H-2,W-2] 1..H-2, 1..W-2
        # dxy 3×3 [H-2,W-2]， (i+1,j+1), i∈[0..H-3] → 
        
        dxx = dxx.reshape(B, C, H - 2, W - 2)
        dyy = dyy.reshape(B, C, H - 2, W - 2)
        dxy = dxy.reshape(B, C, H - 2, W - 2)

        # ----------------------------------------------------------------
        # Mask: safe_mask [B,1,H,W] → [B,1,H-2,W-2]，
        # ----------------------------------------------------------------
        mask_final = safe_mask[..., 1:-1, 1:-1]

        # ----------------------------------------------------------------
        # Loss
        # ----------------------------------------------------------------
        hessian_energy = torch.sqrt(dxx**2 + dyy**2 + 2 * (dxy**2) + self.eps**2)
        hessian_energy = hessian_energy * mask_final
        
        if edge_weight is not None:
            # edge_weight [B,1,H,W] → [B,1,H-2,W-2]，
            ew = edge_weight[..., 1:-1, 1:-1]
            hessian_energy = hessian_energy * ew

        denom = mask_final.sum().clamp_min(1e-6)
        loss = hessian_energy.sum() / denom / C
        
        return loss, (None if training else hessian_energy)
    

class RobustEdgeWeightCalculator(nn.Module):
    def __init__(self, sensitivity=5.0, blur_sigma=1.0, use_sobel=True, dilate_radius=2,
                 canny_low_threshold=0.02, canny_high_threshold=0.05,
                 use_adaptive_grad=False, use_canny_edge=True):
        """
        Args:
            sensitivity: (alpha)
            blur_sigma: 
                        0.5~1.0: ()
                        > 2.0: ()
            use_sobel: Sobel ()
            dilate_radius: 
                            edge_weight ， Hessian 
                           0 2~5
        """
        super().__init__()
        self.sensitivity = sensitivity
        self.blur_sigma = blur_sigma
        self.use_sobel = use_sobel
        self.dilate_radius = dilate_radius
        self.use_adaptive_grad = use_adaptive_grad
        self.use_canny_edge = use_canny_edge
        self.canny_low_threshold = canny_low_threshold
        self.canny_high_threshold = canny_high_threshold
        
        # 
        if blur_sigma > 0:
            self.gaussian_kernel = self._get_gaussian_kernel(blur_sigma)
        
        # Sobel 
        if use_sobel:
            self.sobel_x = torch.tensor([[-1, 0, 1], 
                                         [-2, 0, 2], 
                                         [-1, 0, 1]], dtype=torch.float32).view(1, 1, 3, 3)
            self.sobel_y = torch.tensor([[-1, -2, -1], 
                                         [ 0, 0, 0], 
                                         [ 1, 2, 1]], dtype=torch.float32).view(1, 1, 3, 3)

    def _get_gaussian_kernel(self, sigma):
        """ 5x5 """
        ksize = int(2 * round(4 * sigma) + 1)
        ksize = max(3, ksize) # 3x3
        
        x = torch.arange(ksize).float() - ksize // 2
        kernel_1d = torch.exp(-x**2 / (2 * sigma**2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        kernel_2d = kernel_1d[:, None] * kernel_1d[None, :] # 
        return kernel_2d.view(1, 1, ksize, ksize)

    def forward(self, img):
        """
        img: [B, 3, H, W]
        """
        B, C, H, W = img.shape
        device = img.device
        
        # 1. (: 0.299R + 0.587G + 0.114B)
        # mean ， mean 
        gray = 0.299 * img[:, 0:1, :, :] + 0.587 * img[:, 1:2, :, :] + 0.114 * img[:, 2:3, :, :] # [B, 1, H, W]

        # 2. ()
        if self.blur_sigma > 0:
            k = self.gaussian_kernel.to(device).expand(1, 1, -1, -1) # expand to channels
            pad = k.shape[-1] // 2
            gray = F.conv2d(gray, k, padding=pad, groups=1)

        if self.use_canny_edge:
            # y_mean = gray.mean(dim=1, keepdim=True)
            
            # 
            # ，v ，
            # sigma = 0.33
            # low_threshold = int(max(0, (1.0 - sigma) * y_mean))
            # high_threshold = int(min(255, (1.0 + sigma) * y_mean))
            
            # 2. Kornia Canny 
            # low_threshold high_threshold Canny ( 0~1，)
            # Sobel 
            magnitude, edges = kornia.filters.canny(gray,
                                                    low_threshold=self.canny_low_threshold,
                                                    high_threshold=self.canny_high_threshold)

            # ：
            # magnitude: [B, 1, H, W]
            # edges: [B, 1, H, W] 1.0， 0.0

            # 3. （ 0， 1），：
            weights = 1.0 - edges

        else:
            # 3. ( [B,1,H,W]， loss )
            if self.use_sobel:
                gray_pad = F.pad(gray, (1, 1, 1, 1), mode='reflect')
                
                sx = self.sobel_x.to(device)
                sy = self.sobel_y.to(device)
                
                g_x = F.conv2d(gray_pad, sx) # [B, 1, H, W]
                g_y = F.conv2d(gray_pad, sy)
                
                grad_mag = torch.sqrt(g_x**2 + g_y**2 + 1e-6) # [B, 1, H, W]
                
            else:
                dy = torch.abs(gray[..., 1:, :] - gray[..., :-1, :]) # [B,1,H-1,W]
                dx = torch.abs(gray[..., :, 1:] - gray[..., :, :-1]) # [B,1,H,W-1]
                # pad ：
                dy = F.pad(dy, (0, 0, 0, 1)) # [B,1,H,W]
                dx = F.pad(dx, (0, 1, 0, 0)) # [B,1,H,W]
                grad_mag = dy + dx

            if self.use_adaptive_grad:
                # 1. （）
                # 0.01，
                grad_mag = torch.clamp(grad_mag, min=0.01)
                
                # 2. ， max，
                # '1' 
                q95 = torch.quantile(grad_mag.view(B, -1), 0.95, dim=1).view(B, 1, 1, 1)
                
                grad_norm = grad_mag / (q95 + 1e-6)
                grad_norm = torch.clamp(grad_norm, max=1.0) # 95% 
                grad_mag = grad_norm

                # 4. ( Canny Hysteresis)
                grad_mag_clamped = torch.clamp(grad_mag, min=1e-3)
                
                # 
                # q_high: ; q_low: ，
                q_high = torch.quantile(grad_mag_clamped.view(B, -1), 0.95, dim=1).view(B, 1, 1, 1)
                q_low = torch.quantile(grad_mag_clamped.view(B, -1), 0.80, dim=1).view(B, 1, 1, 1)
                
                # (1 )
                strong_edges = (grad_mag_clamped >= q_high).float()
                weak_edges = (grad_mag_clamped >= q_low).float()
                
                # ： (kernel_size=3 5)，
                # ：，（）
                dilated_strong = F.max_pool2d(strong_edges, kernel_size=3, stride=1, padding=1)
                connected_edges = dilated_strong * weak_edges 
                
                # = + 
                final_edges = torch.max(strong_edges, connected_edges)
                
                # weight： weight=0， weight=1
                weights = 1.0 - final_edges
            else:
                # 4. 
                weights = torch.exp(-self.sensitivity * grad_mag)
        
        # 5. Min Pooling: ， edge_weight Hessian 
        if self.dilate_radius > 0:
            k = 2 * self.dilate_radius + 1
            # min pooling = -weights max pooling 
            weights = -F.max_pool2d(-weights, kernel_size=k, stride=1, padding=self.dilate_radius)

        return weights


TONE_ANCHORS = (None, 'expcomp', 'expcomp_smoothstep')


@torch.no_grad()
def compute_tone_anchor(linear_rgb, target_exposure, valid_mask=None, mode='expcomp_smoothstep',
                        gamma=2.2, iters=30):
    """Exposure-compensated camera tone anchor derived solely from dark P * I_raw without gradients."""
    lin = linear_rgb.clamp(0, 1)
    b = lin.shape[0]
    if valid_mask is None:
        w = torch.ones_like(lin[:, 0])
    else:
        w = valid_mask.to(lin.dtype)
        if w.dim() == 4:
            w = w[:, 0]
    wsum = w.sum(dim=(1, 2)).clamp_min(1.0)

    def render(k):
        x = (lin * k.view(b, 1, 1, 1)).clamp(1e-8, 1.0) ** (1.0 / gamma)
        if mode == 'expcomp_smoothstep':
            x = x * x * (3.0 - 2.0 * x)
        return x

    def mean_y(x):
        y = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]
        return (y * w).sum(dim=(1, 2)) / wsum

    lo = torch.full((b,), -10.0, device=lin.device, dtype=lin.dtype)
    hi = torch.full((b,), 10.0, device=lin.device, dtype=lin.dtype)
    for _ in range(iters):
        mid = (lo + hi) / 2
        under = mean_y(render(2.0 ** mid)) < target_exposure
        lo = torch.where(under, mid, lo)
        hi = torch.where(under, hi, mid)
    return render(2.0 ** ((lo + hi) / 2))
