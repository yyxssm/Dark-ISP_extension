"""ISP Enhancement Loss Calculator - shared between det and seg backbones.

Encapsulates the orchestration logic for computing ISP enhancement losses.
The loss functions themselves live in loss_utils.py; this class handles
which losses to enable, how to call them, and how to collect results.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .loss_utils import (
    TONE_ANCHORS, compute_tone_anchor,
    chromaticity_loss, exposure_loss, L_color, relaxed_L_color,
    tv_loss_weighted_channelwise, tv_loss_weighted_vector,
    tv_loss_isotropic_edge_aware, tv_loss_relative_isotropic_edge_aware,
    saturation_loss_ycbcr, dark_weight_smoothstep,
    sat_preserve_hinge_nodiv, contrast_preserve_hinge, range_loss,
    L_spa, L_spa_4D_cosine, HessianSmoothnessLoss,
    RobustEdgeWeightCalculator, FidelityRankingLoss,
    compute_patch_exposure_map,
)
from .n2s_utils import compute_self_supervised_loss_v2


def rgb_to_ycbcr(rgb_tensor):
    """RGB -> YCbCr (ITU-R BT.601). Input/output: (B,3,H,W), values [0,1]."""
    mat = torch.tensor([[ 0.299, 0.587, 0.114],
                        [-0.169, -0.331, 0.500],
                        [ 0.500, -0.419, -0.081]],
                       dtype=rgb_tensor.dtype, device=rgb_tensor.device)
    bias = torch.tensor([0.0, 0.5, 0.5], dtype=rgb_tensor.dtype, device=rgb_tensor.device)
    if rgb_tensor.dim() == 4:
        b, c, h, w = rgb_tensor.shape
        flat = torch.einsum('ij,bjk->bik', mat, rgb_tensor.reshape(b, 3, -1))
        return (flat + bias.reshape(1, 3, 1)).reshape(b, 3, h, w)
    c, h, w = rgb_tensor.shape
    flat = mat @ rgb_tensor.reshape(3, -1)
    return (flat + bias.reshape(3, 1)).reshape(3, h, w)


class ISPEnhancementLossCalculator(nn.Module):
    """Computes ISP enhancement losses from pre-computed ISP pipeline outputs.

    This class does NOT run the ISP pipeline itself. It expects intermediate
    results (linear/nonlinear enhanced images, CCM params, etc.) and computes
    the configured losses on them.

    Usage:
        # In backbone __init__:
        self.isp_loss_calc = ISPEnhancementLossCalculator(
            chromaticity_loss_nonlinear_weight=50.0,
            exposure_loss_weight=[10.0, 10.0],
            ...
        )

        # In backbone forward (after ISP pipeline):
        loss_dict = self.isp_loss_calc(
            nonlinear_enhanced_image=x_nl,
            default_enhanced_image=x_default,
            linear_enhanced_image=x_linear,
            ...
        )
    """

    def __init__(self,
                 # Chromaticity loss
                 chromaticity_loss_nonlinear_weight=0.0,
                 chromaticity_loss_nonlinear_type='cosine',
                 chromaticity_loss_linear_local_ccm_weight=0.0,
                 chromaticity_loss_linear_local_ccm_type='cosine',
                 chromaticity_loss_linear_glo_ccm_weight=0.0,
                 chromaticity_loss_linear_glo_ccm_type='cosine',
                 chromaticity_loss_nonlinear_light_weight_enhance=0.0,
                 chromaticity_ignore_dark_pixels=False,
                 chromaticity_dark_pixels_threshold=0.02,
                 chromaticity_use_dark_weight=True,
                 desat_loss_nonlinear_weight=0.0,
                 # Chroma LC spatial loss
                 chroma_lc_spa_loss_nonlinear_weight=0.0,
                 chroma_lc_spa_loss_linear_local_ccm_weight=0.0,
                 chroma_lc_spa_loss_linear_glo_ccm_weight=0.0,
                 # Exposure loss
                 exposure_loss_weight=None,
                 expousre_loss_type='L1',
                 adaptive_lift_ratio=1.0,
                 exposure_loss_target=0.6,
                 exposure_loss_patch_size=16,
                 exposure_ignore_dark_pixels=False,
                 exposure_loss_no_suppress_light_pixels=False,
                 tone_anchor=None,
                 patch_exposure_tv_loss_weight=0.0,
                 exposure_patch_ranking_loss_nonlinear_weight=[3.0, 1.0],
                 ranking_max_patchs=5000,
                 ranking_bound=[1.0, 1.2], # Loss patch
                 exposure_patch_ranking_loss_min_diff=0.03, # Loss patchranking loss，ranking loss
                 # L_spa loss
                 L_spa_loss_weight=0.0,
                 L_spa_4D_cosine_loss_linear_local_ccm_weight=0.0,
                 L_spa_4D_cosine_loss_linear_global_ccm_weight=0.0,
                 L_spa_4D_cosine_loss_nonlinear_weight=0.0,
                 # L_color loss
                 L_color_loss_linear_weight=0.0,
                 L_color_loss_nonlinear_weight=0.0,
                 L_color_loss_type='l2',
                 relaxed_L_color_nonlinear_weight=0.0,
                 relaxed_L_color_nonlinear_type='l2',
                 relaxed_L_color_nonlinear_margin=0.05,
                 # TV losses
                 tv_loss_weight=0.0,
                 tv_loss_linear_glo_ccm_magnitude=0.0,
                 tv_loss_nonlinear_magnitude=0.0,
                 linear_local_img_tv_loss_weight=0.0,
                 linear_local_img_tv_loss_use_edge_weight=False,
                 linear_global_img_tv_loss_weight=0.0,
                 linear_global_img_tv_loss_use_edge_weight=False,
                 linear_global_img_tv_loss_reverse_dark_weight=0.0,
                 nonlinear_img_tv_loss_weight=0.0,
                 nonlinear_img_tv_loss_use_edge_weight=False,
                 # Param TV losses
                 linear_param_tv_loss_weight=0.0,
                 linear_local_ccm_param_tv_loss_weight=0.0,
                 linear_local_ccm_param_tv_loss_use_edge_weight=False,
                 linear_global_ccm_param_tv_loss_weight=0.0,
                 linear_global_ccm_param_tv_loss_use_edge_weight=False,
                 linear_global_ccm_param_tv_loss_reverse_dark_weight=0.0,
                 linear_global_ccm_param_tv_loss_relative=False,
                 linear_global_ccm_param_tv_loss_relative_tau=0.1,
                 nonlinear_param_tv_loss_weight=0.0,
                 nonlinear_param_tv_loss_use_edge_weight=False,
                 nonlinear_param_tv_loss_reverse_dark_weight=0.0,
                 nonlinear_param_tv_loss_relative=False,
                 nonlinear_param_tv_loss_relative_tau=0.1,
                 # Chrom TV losses
                 chrom_linear_glo_ccm_tv_loss_weight=0.0,
                 chrom_linear_glo_ccm_tv_loss_use_edge_weight=False,
                 chrom_nonlinear_tv_loss_weight=0.0,
                 chrom_nonlinear_tv_loss_use_edge_weight=False,
                 # YCbCr TV losses
                 linear_global_y_tv_loss_weight=0.0,
                 linear_global_y_tv_loss_use_edge_weight=False,
                 linear_global_y_tv_loss_reverse_dark_weight=0.0,
                 linear_global_cbcr_tv_loss_weight=0.0,
                 linear_global_cbcr_tv_loss_use_edge_weight=False,
                 linear_global_cbcr_tv_loss_reverse_dark_weight=0.0,
                 nonlinear_y_tv_loss_weight=0.0,
                 nonlinear_y_tv_loss_use_edge_weight=False,
                 nonlinear_y_tv_loss_reverse_dark_weight=0.0,
                 nonlinear_cbcr_tv_loss_weight=0.0,
                 nonlinear_cbcr_tv_loss_use_edge_weight=False,
                 nonlinear_cbcr_tv_loss_reverse_dark_weight=0.0,
                 # Hessian losses
                 hessian_glo_ccm_weight=0.0,
                 hessian_glo_ccm_use_edge_weight=False,
                 hessian_glo_ccm_img_magnitude_weight=0.0,
                 hessian_glo_ccm_img_magnitude_use_edge_weight=False,
                 hessian_nonlinear_weight=0.0,
                 hessian_nonlinear_use_edge_weight=False,
                 hessian_nonlinear_img_magnitude_weight=0.0,
                 hessian_nonlinear_img_magnitude_use_edge_weight=False,
                 # Preservation losses
                 sat_preserve_loss_weight=0.0,
                 contrast_preserve_loss_weight=0.0,
                 saturation_loss_weight=0.0,
                 saturation_loss_dark_weight=False,
                 # N2S losses
                 n2s_loss_linear_weight=0.0,
                 n2s_loss_linear_glo_ccm_weight=0.0,
                 n2s_loss_nonlinear_weight=0.0,
                 # Range losses
                 linear_range_loss_weight=0.0,
                 nonlinear_range_loss_weight=0.0,
                 # Y/Cb/Cr spatial losses
                 nonlinear_y_spa_loss_weight=0.0,
                 nonlinear_cb_spa_loss_weight=0.0,
                 nonlinear_cr_spa_loss_weight=0.0,
                 # General config
                 img_type_for_loss='nonlinear',
                 exposure_ignore_dark_pixels_threshold=0.02,
                 # Edge weight extractor
                 edge_weight_sigma=0.5,
                 edge_weight_dilate_radius=2,
                 canny_low_threshold=0.02,
                 canny_high_threshold=0.05,
                 ):
        super().__init__()
        # Store all config as attributes
        self.__dict__.update({k: v for k, v in locals().items() if k != 'self'})

        # Chromaticity loss
        self.chromaticity_loss_nonlinear_weight = chromaticity_loss_nonlinear_weight
        self.chromaticity_loss_nonlinear_type = chromaticity_loss_nonlinear_type
        self.chromaticity_loss_linear_local_ccm_weight = chromaticity_loss_linear_local_ccm_weight
        self.chromaticity_loss_linear_local_ccm_type = chromaticity_loss_linear_local_ccm_type
        self.chromaticity_loss_linear_glo_ccm_weight = chromaticity_loss_linear_glo_ccm_weight
        self.chromaticity_loss_linear_glo_ccm_type = chromaticity_loss_linear_glo_ccm_type
        self.chromaticity_loss_nonlinear_light_weight_enhance = chromaticity_loss_nonlinear_light_weight_enhance
        self.chromaticity_ignore_dark_pixels = chromaticity_ignore_dark_pixels
        self.chromaticity_dark_pixels_threshold = chromaticity_dark_pixels_threshold
        self.chromaticity_use_dark_weight = chromaticity_use_dark_weight
        self.desat_loss_nonlinear_weight = desat_loss_nonlinear_weight
        # Chroma LC spatial loss
        self.chroma_lc_spa_loss_nonlinear_weight = chroma_lc_spa_loss_nonlinear_weight
        self.chroma_lc_spa_loss_linear_local_ccm_weight = chroma_lc_spa_loss_linear_local_ccm_weight
        self.chroma_lc_spa_loss_linear_glo_ccm_weight = chroma_lc_spa_loss_linear_glo_ccm_weight
        # Exposure loss
        self.exposure_loss_weight = exposure_loss_weight
        self.expousre_loss_type = expousre_loss_type
        self.adaptive_lift_ratio = adaptive_lift_ratio
        self.exposure_loss_target = exposure_loss_target
        self.exposure_loss_patch_size = exposure_loss_patch_size
        self.exposure_ignore_dark_pixels = exposure_ignore_dark_pixels
        self.exposure_loss_no_suppress_light_pixels = exposure_loss_no_suppress_light_pixels
        if tone_anchor not in TONE_ANCHORS:
            raise ValueError(f'Unknown tone_anchor: {tone_anchor}')
        self.tone_anchor = tone_anchor
        self.patch_exposure_tv_loss_weight = patch_exposure_tv_loss_weight
        self.exposure_patch_ranking_loss_nonlinear_weight = exposure_patch_ranking_loss_nonlinear_weight
        self.ranking_max_patchs = ranking_max_patchs
        self.ranking_bound = ranking_bound # Loss patch
        self.exposure_patch_ranking_loss_min_diff = exposure_patch_ranking_loss_min_diff # Loss patchranking loss，ranking loss
        # L_spa loss
        self.L_spa_loss_weight = L_spa_loss_weight
        self.L_spa_4D_cosine_loss_linear_local_ccm_weight = L_spa_4D_cosine_loss_linear_local_ccm_weight
        self.L_spa_4D_cosine_loss_linear_global_ccm_weight = L_spa_4D_cosine_loss_linear_global_ccm_weight
        self.L_spa_4D_cosine_loss_nonlinear_weight = L_spa_4D_cosine_loss_nonlinear_weight
        # L_color loss
        self.L_color_loss_linear_weight = L_color_loss_linear_weight
        self.L_color_loss_nonlinear_weight = L_color_loss_nonlinear_weight
        self.L_color_loss_type = L_color_loss_type
        self.relaxed_L_color_nonlinear_weight = relaxed_L_color_nonlinear_weight
        self.relaxed_L_color_nonlinear_type = relaxed_L_color_nonlinear_type
        self.relaxed_L_color_nonlinear_margin = relaxed_L_color_nonlinear_margin
        # TV losses
        self.tv_loss_weight = tv_loss_weight
        self.tv_loss_linear_glo_ccm_magnitude = tv_loss_linear_glo_ccm_magnitude
        self.tv_loss_nonlinear_magnitude = tv_loss_nonlinear_magnitude
        self.linear_local_img_tv_loss_weight = linear_local_img_tv_loss_weight
        self.linear_local_img_tv_loss_use_edge_weight = linear_local_img_tv_loss_use_edge_weight
        self.linear_global_img_tv_loss_weight = linear_global_img_tv_loss_weight
        self.linear_global_img_tv_loss_use_edge_weight = linear_global_img_tv_loss_use_edge_weight
        self.linear_global_img_tv_loss_reverse_dark_weight = linear_global_img_tv_loss_reverse_dark_weight
        self.nonlinear_img_tv_loss_weight = nonlinear_img_tv_loss_weight
        self.nonlinear_img_tv_loss_use_edge_weight = nonlinear_img_tv_loss_use_edge_weight
        # Param TV losses
        self.linear_param_tv_loss_weight = linear_param_tv_loss_weight
        self.linear_local_ccm_param_tv_loss_weight = linear_local_ccm_param_tv_loss_weight
        self.linear_local_ccm_param_tv_loss_use_edge_weight = linear_local_ccm_param_tv_loss_use_edge_weight
        self.linear_global_ccm_param_tv_loss_weight = linear_global_ccm_param_tv_loss_weight
        self.linear_global_ccm_param_tv_loss_use_edge_weight = linear_global_ccm_param_tv_loss_use_edge_weight
        self.linear_global_ccm_param_tv_loss_reverse_dark_weight = linear_global_ccm_param_tv_loss_reverse_dark_weight
        self.linear_global_ccm_param_tv_loss_relative = linear_global_ccm_param_tv_loss_relative
        self.linear_global_ccm_param_tv_loss_relative_tau = linear_global_ccm_param_tv_loss_relative_tau
        self.nonlinear_param_tv_loss_weight = nonlinear_param_tv_loss_weight
        self.nonlinear_param_tv_loss_use_edge_weight = nonlinear_param_tv_loss_use_edge_weight
        self.nonlinear_param_tv_loss_reverse_dark_weight = nonlinear_param_tv_loss_reverse_dark_weight
        self.nonlinear_param_tv_loss_relative = nonlinear_param_tv_loss_relative
        self.nonlinear_param_tv_loss_relative_tau = nonlinear_param_tv_loss_relative_tau
        # Chrom TV losses
        self.chrom_linear_glo_ccm_tv_loss_weight = chrom_linear_glo_ccm_tv_loss_weight
        self.chrom_linear_glo_ccm_tv_loss_use_edge_weight = chrom_linear_glo_ccm_tv_loss_use_edge_weight
        self.chrom_nonlinear_tv_loss_weight = chrom_nonlinear_tv_loss_weight
        self.chrom_nonlinear_tv_loss_use_edge_weight = chrom_nonlinear_tv_loss_use_edge_weight
        # YCbCr TV losses
        self.linear_global_y_tv_loss_weight = linear_global_y_tv_loss_weight
        self.linear_global_y_tv_loss_use_edge_weight = linear_global_y_tv_loss_use_edge_weight
        self.linear_global_y_tv_loss_reverse_dark_weight = linear_global_y_tv_loss_reverse_dark_weight
        self.linear_global_cbcr_tv_loss_weight = linear_global_cbcr_tv_loss_weight
        self.linear_global_cbcr_tv_loss_use_edge_weight = linear_global_cbcr_tv_loss_use_edge_weight
        self.linear_global_cbcr_tv_loss_reverse_dark_weight = linear_global_cbcr_tv_loss_reverse_dark_weight
        self.nonlinear_y_tv_loss_weight = nonlinear_y_tv_loss_weight
        self.nonlinear_y_tv_loss_use_edge_weight = nonlinear_y_tv_loss_use_edge_weight
        self.nonlinear_y_tv_loss_reverse_dark_weight = nonlinear_y_tv_loss_reverse_dark_weight
        self.nonlinear_cbcr_tv_loss_weight = nonlinear_cbcr_tv_loss_weight
        self.nonlinear_cbcr_tv_loss_use_edge_weight = nonlinear_cbcr_tv_loss_use_edge_weight
        self.nonlinear_cbcr_tv_loss_reverse_dark_weight = nonlinear_cbcr_tv_loss_reverse_dark_weight
        # Hessian losses
        self.hessian_glo_ccm_weight = hessian_glo_ccm_weight
        self.hessian_glo_ccm_use_edge_weight = hessian_glo_ccm_use_edge_weight
        self.hessian_glo_ccm_img_magnitude_weight = hessian_glo_ccm_img_magnitude_weight
        self.hessian_glo_ccm_img_magnitude_use_edge_weight = hessian_glo_ccm_img_magnitude_use_edge_weight
        self.hessian_nonlinear_weight = hessian_nonlinear_weight
        self.hessian_nonlinear_use_edge_weight = hessian_nonlinear_use_edge_weight
        self.hessian_nonlinear_img_magnitude_weight = hessian_nonlinear_img_magnitude_weight
        self.hessian_nonlinear_img_magnitude_use_edge_weight = hessian_nonlinear_img_magnitude_use_edge_weight
        # Preservation losses
        self.sat_preserve_loss_weight = sat_preserve_loss_weight
        self.contrast_preserve_loss_weight = contrast_preserve_loss_weight
        self.saturation_loss_weight = saturation_loss_weight
        self.saturation_loss_dark_weight = saturation_loss_dark_weight
        # N2S losses
        self.n2s_loss_linear_weight = n2s_loss_linear_weight
        self.n2s_loss_linear_glo_ccm_weight = n2s_loss_linear_glo_ccm_weight
        self.n2s_loss_nonlinear_weight = n2s_loss_nonlinear_weight
        # Range losses
        self.linear_range_loss_weight = linear_range_loss_weight
        self.nonlinear_range_loss_weight = nonlinear_range_loss_weight
        # Y/Cb/Cr spatial losses
        self.nonlinear_y_spa_loss_weight = nonlinear_y_spa_loss_weight
        self.nonlinear_cb_spa_loss_weight = nonlinear_cb_spa_loss_weight
        self.nonlinear_cr_spa_loss_weight = nonlinear_cr_spa_loss_weight
        # General config
        self.img_type_for_loss = img_type_for_loss
        self.exposure_ignore_dark_pixels_threshold = exposure_ignore_dark_pixels_threshold
        # Edge weight extractor
        self.edge_weight_sigma = edge_weight_sigma
        self.edge_weight_dilate_radius = edge_weight_dilate_radius
        self.canny_low_threshold = canny_low_threshold
        self.canny_high_threshold = canny_high_threshold


        self.l_spa = L_spa()
        self.l_spa_4d_cosine = L_spa_4D_cosine()
        self.hessian_smoothness_loss = HessianSmoothnessLoss()
        self.edge_weight_extractor = RobustEdgeWeightCalculator(
            blur_sigma=edge_weight_sigma,
            dilate_radius=edge_weight_dilate_radius,
            canny_low_threshold=canny_low_threshold,
            canny_high_threshold=canny_high_threshold,
        )
        if sum(self.exposure_patch_ranking_loss_nonlinear_weight) > 0:
            self.fidelity_ranking_loss = FidelityRankingLoss()

        self._current_preset_weights = {}

    def _add_loss(self, loss_dict, key, loss_value, preset_weight):
        loss_dict[key] = loss_value * preset_weight
        self._current_preset_weights[key] = preset_weight

    def forward(self,
                nonlinear_enhanced_image,
                default_enhanced_image,
                linear_enhanced_image=None,
                default_linear_enhanced_image=None,
                linear_local_ccm_image=None,
                glo=None,
                local=None,
                r_list=None,
                linear_enhanced_ccm=None,
                nonlinear_residual=None,
                nonlinear_residual_ycbcr=None,
                valid_mask=None,
                n2s_mask=None,
                batch_data_samples=None,
                vis_hook=None,
                return_visualization_data=False,
                ):
        """Compute all enabled ISP enhancement losses.

        Args:
            nonlinear_enhanced_image: ISP nonlinear output [B,3,H,W]
            default_enhanced_image: default ISP nonlinear output [B,3,H,W]
            linear_enhanced_image: ISP linear output (global CCM applied) [B,3,H,W]
            default_linear_enhanced_image: default ISP linear output [B,3,H,W]
            linear_local_ccm_image: local CCM applied linear image [B,3,H,W]
            glo: global CCM params [B,C,H,W]
            local: local CCM params [B,C,H,W]
            r_list: nonlinear parameter maps (list of tensors)
            linear_enhanced_ccm: overall linear CCM [B,C,H,W]
            nonlinear_residual: nonlinear residual [B,3,H,W]
            nonlinear_residual_ycbcr: nonlinear residual in YCbCr [B,3,H,W]
            valid_mask: [B,H,W] valid pixel mask
            n2s_mask: noise2self mask
            batch_data_samples: for constructing valid_mask from metainfo

        Returns:
            dict of loss tensors
        """
        loss_dict = {}
        vis_data = {} if return_visualization_data else None
        self._current_preset_weights = {}
        B, _, H, W = nonlinear_enhanced_image.shape
        device = nonlinear_enhanced_image.device

        # Build valid_mask if not provided
        if valid_mask is None:
            if batch_data_samples is not None:
                valid_mask = torch.zeros((B, H, W), device=device)
                for i, ds in enumerate(batch_data_samples):
                    img_shape = ds.metainfo.get('img_shape', (H, W))
                    valid_mask[i, :img_shape[0], :img_shape[1]] = 1.0
            else:
                valid_mask = torch.ones((B, H, W), device=device)

        # ====== YCbCr conversion ======
        ycbcr_nonlinear_org = rgb_to_ycbcr(default_enhanced_image)
        ycbcr_nonlinear_enh = rgb_to_ycbcr(nonlinear_enhanced_image)
        if linear_enhanced_image is not None and default_linear_enhanced_image is not None:
            ycbcr_linear_org = rgb_to_ycbcr(default_linear_enhanced_image)
            ycbcr_linear_enh = rgb_to_ycbcr(linear_enhanced_image)
        else:
            ycbcr_linear_org = ycbcr_linear_enh = None

        if linear_local_ccm_image is not None:
            ycbcr_linear_local_ccm = rgb_to_ycbcr(linear_local_ccm_image)
        else:
            ycbcr_linear_local_ccm = None

        if vis_hook is not None:
            vis_hook(
                'ycbcr',
                default_enhanced_image=default_enhanced_image,
                nonlinear_enhanced_image=nonlinear_enhanced_image,
                linear_enhanced_image=linear_enhanced_image,
                default_linear_enhanced_image=default_linear_enhanced_image,
                linear_local_ccm_image=linear_local_ccm_image,
                ycbcr_nonlinear_org=ycbcr_nonlinear_org,
                ycbcr_nonlinear_enh=ycbcr_nonlinear_enh,
                ycbcr_linear_org=ycbcr_linear_org,
                ycbcr_linear_enh=ycbcr_linear_enh,
                ycbcr_linear_local_ccm=ycbcr_linear_local_ccm,
                valid_mask=valid_mask,
            )

        # ====== Edge weight & dark masks ======
        need_edge_weight = (
            vis_hook is not None
            or (self.nonlinear_img_tv_loss_weight > 0 and self.nonlinear_img_tv_loss_use_edge_weight)
            or (self.linear_local_img_tv_loss_weight > 0 and self.linear_local_img_tv_loss_use_edge_weight)
            or (self.linear_global_img_tv_loss_weight > 0 and self.linear_global_img_tv_loss_use_edge_weight)
            or (self.nonlinear_param_tv_loss_weight > 0 and self.nonlinear_param_tv_loss_use_edge_weight)
            or (self.linear_global_ccm_param_tv_loss_weight > 0 and self.linear_global_ccm_param_tv_loss_use_edge_weight)
            or (self.chrom_nonlinear_tv_loss_weight > 0 and self.chrom_nonlinear_tv_loss_use_edge_weight)
            or (self.chrom_linear_glo_ccm_tv_loss_weight > 0 and self.chrom_linear_glo_ccm_tv_loss_use_edge_weight)
            or (self.linear_global_y_tv_loss_weight > 0 and self.linear_global_y_tv_loss_use_edge_weight)
            or (self.linear_global_cbcr_tv_loss_weight > 0 and self.linear_global_cbcr_tv_loss_use_edge_weight)
            or (self.nonlinear_y_tv_loss_weight > 0 and self.nonlinear_y_tv_loss_use_edge_weight)
            or (self.nonlinear_cbcr_tv_loss_weight > 0 and self.nonlinear_cbcr_tv_loss_use_edge_weight)
            or (self.hessian_glo_ccm_weight > 0 and self.hessian_glo_ccm_use_edge_weight)
            or (self.hessian_nonlinear_weight > 0 and self.hessian_nonlinear_use_edge_weight)
            or (self.hessian_glo_ccm_img_magnitude_weight > 0
                and self.hessian_glo_ccm_img_magnitude_use_edge_weight)
            or (self.hessian_nonlinear_img_magnitude_weight > 0
                and self.hessian_nonlinear_img_magnitude_use_edge_weight)
        )
        default_enhanced_edge_weight = (
            self.edge_weight_extractor(default_enhanced_image) if need_edge_weight else None)
        thres = self.chromaticity_dark_pixels_threshold
        if ycbcr_linear_org is not None:
            chromaticity_dark_mask = (ycbcr_linear_org[:, 0] > thres).to(ycbcr_linear_org.dtype)
        else:
            chromaticity_dark_mask = None

        thres_exp = self.exposure_ignore_dark_pixels_threshold
        if ycbcr_linear_org is not None:
            exposure_dark_mask = (ycbcr_linear_org[:, 0] > thres_exp).to(ycbcr_linear_org.dtype)
        else:
            exposure_dark_mask = None

        default_enhanced_dark_mask = (ycbcr_nonlinear_org[:, 0] > thres_exp).to(ycbcr_nonlinear_org.dtype)
        default_enhanced_dark_weight = ycbcr_nonlinear_org[:, 0] / (ycbcr_nonlinear_org[:, 0] + 0.04)
        chromaticity_weight = default_enhanced_dark_weight if self.chromaticity_use_dark_weight \
            else torch.ones_like(default_enhanced_dark_weight)

        _any_reverse = (self.linear_global_ccm_param_tv_loss_reverse_dark_weight > 0
                        or self.nonlinear_param_tv_loss_reverse_dark_weight > 0
                        or self.linear_global_y_tv_loss_reverse_dark_weight > 0
                        or self.linear_global_cbcr_tv_loss_reverse_dark_weight > 0
                        or self.nonlinear_y_tv_loss_reverse_dark_weight > 0
                        or self.nonlinear_cbcr_tv_loss_reverse_dark_weight > 0)
        reverse_dark_w = (1 - default_enhanced_dark_weight).unsqueeze(1) if _any_reverse else None

        if nonlinear_residual_ycbcr is None and nonlinear_residual is not None:
            nonlinear_residual_ycbcr = rgb_to_ycbcr(nonlinear_residual)

        if return_visualization_data:
            vis_data.update({
                'gray_img': ycbcr_nonlinear_enh[:, 0] if self.img_type_for_loss == 'nonlinear'
                else (ycbcr_linear_enh[:, 0] if ycbcr_linear_enh is not None else None),
                'img_type_for_loss': self.img_type_for_loss,
                'default_linear_enhanced_ycbcr': ycbcr_linear_org,
                'default_enhanced_ycbcr': ycbcr_nonlinear_org,
                'pred_linear_enhanced_ycbcr': ycbcr_linear_enh,
                'pred_nonlinear_enhanced_ycbcr': ycbcr_nonlinear_enh,
                'pred_nonlinear_residual_ycbcr': nonlinear_residual_ycbcr,
                'nonlinear_residual': nonlinear_residual,
                'chrom_linear_map': None,
                'chrom_nonlinear_map': None,
                'patch_exposure_map': None,
                'default_patch_exposure_map': compute_patch_exposure_map(
                    ycbcr_nonlinear_org[:, 0], valid_mask=valid_mask,
                    patch_size=self.exposure_loss_patch_size),
                'patch_loss_map': None,
                'loss_L_spa_map': None,
                'loss_contrast_preserve_nonlinear_map': None,
                'loss_L_spa_4D_cosine_linear_local_ccm_map': None,
                'loss_L_spa_4D_cosine_linear_global_ccm_map': None,
                'loss_L_spa_4D_cosine_nonlinear_map': None,
                'loss_tv_linear_enh_xdim': None,
                'loss_tv_linear_enh_ydim': None,
                'loss_tv_default_linear_enh_xdim': None,
                'loss_tv_default_linear_enh_ydim': None,
                'loss_tv_nonlinear_y_xdim': None,
                'loss_tv_nonlinear_y_ydim': None,
                'loss_tv_nonlinear_enh_xdim': None,
                'loss_tv_nonlinear_enh_ydim': None,
                'loss_tv_default_enh_xdim': None,
                'loss_tv_default_enh_ydim': None,
                'hessian_glo_ccm_loss_map': None,
                'hessian_nonlinear_loss_map': None,
            })

        # ====== Loss computations (only if weight > 0) ======

        # --- Chromaticity losses ---
        if self.chromaticity_loss_nonlinear_weight > 0:
            dw = chromaticity_weight
            if self.chromaticity_loss_nonlinear_light_weight_enhance > 0 and ycbcr_linear_org is not None:
                lwe = (ycbcr_linear_org[:, 0].detach() > self.chromaticity_dark_pixels_threshold).float()
                lwe = (lwe * self.chromaticity_loss_nonlinear_light_weight_enhance).clamp_min(1.0)
                dw = dw * lwe
            loss_chrom_nl, loss_desat_nl, chrom_nonlinear_map, *_ = chromaticity_loss(
                nonlinear_enhanced_image, default_enhanced_image,
                valid_mask=valid_mask, loss_type=self.chromaticity_loss_nonlinear_type,
                ignore_dark_pixels=self.chromaticity_ignore_dark_pixels,
                dark_mask=default_enhanced_dark_mask,
                n2s_mask=n2s_mask if self.n2s_loss_nonlinear_weight < 0 else None,
                weight=dw, training=self.training)
            self._add_loss(loss_dict, 'loss_chromaticity_nonlinear', loss_chrom_nl, self.chromaticity_loss_nonlinear_weight)
            self._add_loss(loss_dict, 'loss_desat_nonlinear', loss_desat_nl, self.desat_loss_nonlinear_weight)

        if self.chromaticity_loss_linear_local_ccm_weight > 0 and linear_local_ccm_image is not None:
            loss_chrom_llc, _, chrom_linear_local_ccm_map, lc_orig_llc, lc_enh_llc = chromaticity_loss(
                linear_local_ccm_image, default_linear_enhanced_image,
                valid_mask=valid_mask, loss_type=self.chromaticity_loss_linear_local_ccm_type,
                ignore_dark_pixels=self.chromaticity_ignore_dark_pixels,
                dark_mask=chromaticity_dark_mask, weight=chromaticity_weight,
                training=self.training)
            self._add_loss(loss_dict, 'loss_chromaticity_linear_local_ccm', loss_chrom_llc,
                           self.chromaticity_loss_linear_local_ccm_weight)
            if return_visualization_data:
                vis_data['chrom_linear_map'] = chrom_linear_local_ccm_map
            if lc_orig_llc is not None and lc_enh_llc is not None and self.chroma_lc_spa_loss_linear_local_ccm_weight > 0:
                loss_lc_spa, _ = self.l_spa(lc_orig_llc, lc_enh_llc, valid_mask=valid_mask, training=self.training)
                self._add_loss(loss_dict, 'loss_chroma_lc_spa_linear_local_ccm', loss_lc_spa,
                               self.chroma_lc_spa_loss_linear_local_ccm_weight)
            if vis_hook is not None:
                vis_hook(
                    'local_ccm_chromaticity',
                    linear_local_ccm_image=linear_local_ccm_image,
                    default_linear_enhanced_image=default_linear_enhanced_image,
                    chrom_map=chrom_linear_local_ccm_map,
                    default_enhanced_dark_weight=default_enhanced_dark_weight,
                )

        if self.chromaticity_loss_linear_glo_ccm_weight > 0 and linear_enhanced_image is not None:
            loss_chrom_lgc, _, chrom_linear_glo_ccm_map, lc_orig_lgc, lc_enh_lgc = chromaticity_loss(
                linear_enhanced_image, default_linear_enhanced_image,
                valid_mask=valid_mask, loss_type=self.chromaticity_loss_linear_glo_ccm_type,
                ignore_dark_pixels=False, weight=chromaticity_weight,
                training=self.training)
            self._add_loss(loss_dict, 'loss_chromaticity_linear_glo_ccm', loss_chrom_lgc,
                           self.chromaticity_loss_linear_glo_ccm_weight)
            if return_visualization_data and vis_data.get('chrom_linear_map') is None:
                vis_data['chrom_linear_map'] = chrom_linear_glo_ccm_map
            if lc_orig_lgc is not None and lc_enh_lgc is not None and self.chroma_lc_spa_loss_linear_glo_ccm_weight > 0:
                loss_lc_spa_g, _ = self.l_spa(lc_orig_lgc, lc_enh_lgc, valid_mask=valid_mask, training=self.training)
                self._add_loss(loss_dict, 'loss_chroma_lc_spa_linear_glo_ccm', loss_lc_spa_g,
                               self.chroma_lc_spa_loss_linear_glo_ccm_weight)
            if vis_hook is not None:
                vis_hook(
                    'global_ccm_chromaticity',
                    linear_enhanced_image=linear_enhanced_image,
                    default_linear_enhanced_image=default_linear_enhanced_image,
                    chrom_map=chrom_linear_glo_ccm_map,
                    default_enhanced_dark_weight=default_enhanced_dark_weight,
                )

        tone_anchor_gray = None
        if self.tone_anchor is not None and ycbcr_nonlinear_enh is not None:
            if default_linear_enhanced_image is None:
                raise ValueError('tone_anchor needs default_linear_enhanced_image')
            tone_anchor_gray = rgb_to_ycbcr(compute_tone_anchor(
                default_linear_enhanced_image, self.exposure_loss_target,
                valid_mask=valid_mask, mode=self.tone_anchor))[:, 0]

        # --- Exposure loss ---
        if sum(self.exposure_loss_weight) > 0 and ycbcr_nonlinear_enh is not None:
            gray_img = ycbcr_nonlinear_enh[:, 0] if self.img_type_for_loss == 'nonlinear' else ycbcr_linear_enh[:, 0]
            ref_gray = ycbcr_nonlinear_org[:, 0] if self.exposure_loss_no_suppress_light_pixels else None
            lift_ratio = self.adaptive_lift_ratio
            if tone_anchor_gray is not None:
                ref_gray, lift_ratio = tone_anchor_gray, 0.0
            loss_ge, loss_pe, _, _, patch_exposure_map, _, _, patch_loss_map = exposure_loss(
                gray_img,
                target_exposure=self.exposure_loss_target,
                patch_size=self.exposure_loss_patch_size,
                valid_mask=valid_mask,
                training=self.training,
                exposure_loss_weight=self.exposure_loss_weight,
                exposure_loss_type=self.expousre_loss_type,
                adaptive_lift_ratio=lift_ratio,
                ignore_dark_pixels=self.exposure_ignore_dark_pixels,
                dark_mask=exposure_dark_mask, reference_gray_image=ref_gray)
            self._add_loss(loss_dict, 'loss_global_exposure', loss_ge, float(self.exposure_loss_weight[0]))
            self._add_loss(loss_dict, 'loss_patch_exposure', loss_pe, float(self.exposure_loss_weight[1]))
            if return_visualization_data:
                vis_data['patch_exposure_map'] = patch_exposure_map
                vis_data['patch_loss_map'] = patch_loss_map

        # --- L_color loss ---
        if self.L_color_loss_linear_weight > 0 and linear_enhanced_image is not None:
            loss_lc_lin = L_color(linear_enhanced_image, valid_mask=valid_mask, loss_type=self.L_color_loss_type)
            self._add_loss(loss_dict, 'loss_L_color_linear', loss_lc_lin, self.L_color_loss_linear_weight)

        if self.L_color_loss_nonlinear_weight > 0:
            loss_lc_nl = L_color(nonlinear_enhanced_image, valid_mask=valid_mask, loss_type=self.L_color_loss_type)
            self._add_loss(loss_dict, 'loss_L_color_nonlinear', loss_lc_nl, self.L_color_loss_nonlinear_weight)

        if self.relaxed_L_color_nonlinear_weight > 0:
            loss_rlc = relaxed_L_color(nonlinear_enhanced_image, valid_mask=valid_mask,
                                       loss_type=self.relaxed_L_color_nonlinear_type,
                                       margin=self.relaxed_L_color_nonlinear_margin)
            self._add_loss(loss_dict, 'loss_relaxed_L_color_nonlinear', loss_rlc, self.relaxed_L_color_nonlinear_weight)

        # --- TV losses on images ---
        if self.tv_loss_linear_glo_ccm_magnitude > 0 and linear_enhanced_image is not None:
            mag = torch.linalg.norm(linear_enhanced_image, 2, dim=1, keepdim=True)
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(mag, valid_mask=valid_mask, training=self.training)
            self._add_loss(loss_dict, 'loss_tv_linear_magnitude', loss_tv, self.tv_loss_linear_glo_ccm_magnitude)
            if vis_hook is not None:
                vis_hook(
                    'linear_glo_ccm_img_magnitude',
                    default_linear_enhanced_image=default_linear_enhanced_image,
                    linear_enhanced_image=linear_enhanced_image,
                    linear_glo_ccm_image_magnitude=mag,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        if self.tv_loss_nonlinear_magnitude > 0:
            mag = torch.linalg.norm(nonlinear_enhanced_image, 2, dim=1, keepdim=True)
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(mag, valid_mask=valid_mask, training=self.training)
            self._add_loss(loss_dict, 'loss_tv_nonlinear_magnitude', loss_tv, self.tv_loss_nonlinear_magnitude)
            if vis_hook is not None:
                vis_hook(
                    'nonlinear_img_magnitude',
                    default_enhanced_image=default_enhanced_image,
                    nonlinear_enhanced_image=nonlinear_enhanced_image,
                    nonlinear_enhanced_image_magnitude=mag,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        if self.nonlinear_img_tv_loss_weight > 0:
            ew = default_enhanced_edge_weight if self.nonlinear_img_tv_loss_use_edge_weight else None
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(
                nonlinear_enhanced_image, valid_mask=valid_mask,
                weight_map=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_tv_nonlinear_enh', loss_tv, self.nonlinear_img_tv_loss_weight)
            if return_visualization_data:
                vis_data['loss_tv_nonlinear_enh_xdim'] = tmp_loss_x
                vis_data['loss_tv_nonlinear_enh_ydim'] = tmp_loss_y
            if vis_hook is not None:
                vis_hook(
                    'nonlinear_img_tv_loss',
                    default_enhanced_image=default_enhanced_image,
                    nonlinear_enhanced_image=nonlinear_enhanced_image,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    edge_weight=(ew if ew is not None else default_enhanced_edge_weight),
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        if self.linear_local_img_tv_loss_weight > 0 and linear_local_ccm_image is not None:
            ew = default_enhanced_edge_weight if self.linear_local_img_tv_loss_use_edge_weight else None
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(
                linear_local_ccm_image, valid_mask=valid_mask,
                weight_map=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_tv_linear_local_ccm_img', loss_tv,
                           self.linear_local_img_tv_loss_weight)
            if vis_hook is not None:
                vis_hook(
                    'local_img_tv_loss',
                    default_linear_enhanced_image=default_linear_enhanced_image,
                    linear_local_ccm_image=linear_local_ccm_image,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        if self.linear_global_img_tv_loss_weight > 0 and linear_enhanced_image is not None:
            ew = default_enhanced_edge_weight if self.linear_global_img_tv_loss_use_edge_weight else None
            if self.linear_global_img_tv_loss_reverse_dark_weight > 0 and ew is not None:
                ew = ew * (reverse_dark_w * self.linear_global_img_tv_loss_reverse_dark_weight).clamp_min(1.0)
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(
                linear_enhanced_image, valid_mask=valid_mask,
                weight_map=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_tv_linear_global_ccm_img', loss_tv,
                           self.linear_global_img_tv_loss_weight)
            if return_visualization_data:
                vis_data['loss_tv_linear_enh_xdim'] = tmp_loss_x
                vis_data['loss_tv_linear_enh_ydim'] = tmp_loss_y
            if vis_hook is not None:
                vis_hook(
                    'linear_glo_ccm_img_tv_loss',
                    default_linear_enhanced_image=default_linear_enhanced_image,
                    linear_enhanced_image=linear_enhanced_image,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    edge_weight=(ew if ew is not None else default_enhanced_edge_weight),
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        # --- TV losses on parameters ---
        if self.nonlinear_param_tv_loss_weight > 0 and r_list is not None:
            nl_cat = torch.cat(r_list, dim=1)
            ew = default_enhanced_edge_weight if self.nonlinear_param_tv_loss_use_edge_weight else None
            if self.nonlinear_param_tv_loss_reverse_dark_weight > 0 and ew is not None:
                ew = ew * (reverse_dark_w * self.nonlinear_param_tv_loss_reverse_dark_weight).clamp_min(1.0)
            if self.nonlinear_param_tv_loss_relative:
                loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_relative_isotropic_edge_aware(
                    nl_cat, valid_mask=valid_mask, weight_map=ew,
                    tau=self.nonlinear_param_tv_loss_relative_tau, training=self.training)
            else:
                loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(nl_cat, valid_mask=valid_mask,
                                                                               weight_map=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_nonlinear_param_tv', loss_tv, self.nonlinear_param_tv_loss_weight)
            if vis_hook is not None:
                vis_hook(
                    'nonlinear_param_tv_loss',
                    params=nl_cat,
                    default_enhanced_image=default_enhanced_image,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    edge_weight=(ew if ew is not None else default_enhanced_edge_weight),
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                    total_tv=loss_tv.item(),
                )

        if self.linear_global_ccm_param_tv_loss_weight > 0 and glo is not None and glo.shape[-1] > 1:
            ew = default_enhanced_edge_weight if self.linear_global_ccm_param_tv_loss_use_edge_weight else None
            if self.linear_global_ccm_param_tv_loss_reverse_dark_weight > 0 and ew is not None:
                ew = ew * (reverse_dark_w * self.linear_global_ccm_param_tv_loss_reverse_dark_weight).clamp_min(1.0)
            if self.linear_global_ccm_param_tv_loss_relative:
                loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_relative_isotropic_edge_aware(
                    glo, valid_mask=valid_mask, weight_map=ew,
                    tau=self.linear_global_ccm_param_tv_loss_relative_tau, training=self.training)
            else:
                loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(glo, valid_mask=valid_mask,
                                                                               weight_map=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_linear_global_ccm_param_tv', loss_tv,
                           self.linear_global_ccm_param_tv_loss_weight)
            if vis_hook is not None:
                vis_hook(
                    'glo_ccm_param_tv_loss',
                    default_enhanced_image=default_enhanced_image,
                    params=glo,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    edge_weight=(ew if ew is not None else default_enhanced_edge_weight),
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                    total_tv=loss_tv.item(),
                )

        # --- Chromaticity TV ---
        if self.chrom_nonlinear_tv_loss_weight > 0:
            norm_nl = F.normalize(nonlinear_enhanced_image, p=2, dim=1, eps=1e-6)
            ew = default_enhanced_edge_weight if self.chrom_nonlinear_tv_loss_use_edge_weight else None
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(norm_nl, valid_mask=valid_mask,
                                                                           weight_map=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_chrom_nonlinear_glo_ccm_tv', loss_tv, self.chrom_nonlinear_tv_loss_weight)
            if vis_hook is not None:
                vis_hook(
                    'nonlinear_chrom_tv_loss',
                    default_enhanced_image=default_enhanced_image,
                    nonlinear_enhanced_image=nonlinear_enhanced_image,
                    default_enhanced_dark_weight=default_enhanced_dark_weight,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        if self.chrom_linear_glo_ccm_tv_loss_weight > 0 and linear_enhanced_image is not None:
            norm_linear = F.normalize(linear_enhanced_image, p=2, dim=1, eps=1e-6)
            ew = default_enhanced_edge_weight if self.chrom_linear_glo_ccm_tv_loss_use_edge_weight else None
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(
                norm_linear, valid_mask=valid_mask,
                weight_map=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_chrom_linear_glo_ccm_tv', loss_tv,
                           self.chrom_linear_glo_ccm_tv_loss_weight)
            if vis_hook is not None:
                vis_hook(
                    'linear_glo_ccm_chrom_tv_loss',
                    default_linear_enhanced_image=default_linear_enhanced_image,
                    linear_enhanced_image=linear_enhanced_image,
                    default_enhanced_dark_weight=default_enhanced_dark_weight,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        # --- Ranking loss ---
        if sum(self.exposure_patch_ranking_loss_nonlinear_weight) > 0:
            ranking_save_dir = None
            ranking_img_id = None
            if vis_hook is not None:
                ranking_save_dir, ranking_img_id = vis_hook('ranking_prepare')
            loss_lb_rank, loss_ub_rank = self.fidelity_ranking_loss(
                org=(tone_anchor_gray.unsqueeze(1) if tone_anchor_gray is not None
                     else ycbcr_nonlinear_org[:, 0:1, ...]),
                enhance=ycbcr_nonlinear_enh[:, 0:1, ...],
                valid_mask=valid_mask,
                save_dir=ranking_save_dir,
                img_id=ranking_img_id,
                max_pairs=self.ranking_max_patchs)
            self._add_loss(loss_dict, 'loss_patch_exposure_lower_bound_ranking',
                           loss_lb_rank, self.exposure_patch_ranking_loss_nonlinear_weight[0])
            self._add_loss(loss_dict, 'loss_patch_exposure_upper_bound_ranking',
                           loss_ub_rank, self.exposure_patch_ranking_loss_nonlinear_weight[1])
            if vis_hook is not None:
                vis_hook(
                    'ranking',
                    org=ycbcr_nonlinear_org[:, 0:1, ...],
                    enhance=ycbcr_nonlinear_enh[:, 0:1, ...],
                    valid_mask=valid_mask,
                    loss_lower=loss_lb_rank,
                    loss_upper=loss_ub_rank,
                )

        # --- L_spa_4D_cosine losses ---
        if self.L_spa_4D_cosine_loss_linear_local_ccm_weight > 0 and ycbcr_linear_local_ccm is not None and ycbcr_linear_org is not None:
            loss_4d_llc, loss_4d_llc_map = self.l_spa_4d_cosine(
                ycbcr_linear_org[:, 0:1, ...], ycbcr_linear_local_ccm[:, 0:1, ...],
                valid_mask=valid_mask, training=self.training)
            self._add_loss(loss_dict, 'loss_L_spa_4D_cosine_linear_local_ccm',
                           loss_4d_llc, self.L_spa_4D_cosine_loss_linear_local_ccm_weight)
            if return_visualization_data:
                vis_data['loss_L_spa_4D_cosine_linear_local_ccm_map'] = loss_4d_llc_map

        if self.L_spa_4D_cosine_loss_linear_global_ccm_weight > 0 and ycbcr_linear_org is not None and ycbcr_linear_enh is not None:
            loss_4d_lgc, loss_4d_lgc_map = self.l_spa_4d_cosine(
                ycbcr_linear_org[:, 0:1, ...], ycbcr_linear_enh[:, 0:1, ...],
                valid_mask=valid_mask, training=self.training)
            self._add_loss(loss_dict, 'loss_L_spa_4D_cosine_linear_global_ccm',
                           loss_4d_lgc, self.L_spa_4D_cosine_loss_linear_global_ccm_weight)
            if return_visualization_data:
                vis_data['loss_L_spa_4D_cosine_linear_global_ccm_map'] = loss_4d_lgc_map

        if self.L_spa_4D_cosine_loss_nonlinear_weight > 0:
            loss_4d_nl, loss_4d_nl_map = self.l_spa_4d_cosine(
                ycbcr_nonlinear_org[:, 0:1, ...], ycbcr_nonlinear_enh[:, 0:1, ...],
                valid_mask=valid_mask, training=self.training)
            self._add_loss(loss_dict, 'loss_L_spa_4D_cosine_nonlinear',
                           loss_4d_nl, self.L_spa_4D_cosine_loss_nonlinear_weight)
            if return_visualization_data:
                vis_data['loss_L_spa_4D_cosine_nonlinear_map'] = loss_4d_nl_map
            if vis_hook is not None and self.chromaticity_loss_nonlinear_weight > 0:
                vis_hook(
                    'nonlinear_chromaticity',
                    nonlinear_enhanced_image=nonlinear_enhanced_image,
                    default_enhanced_image=default_enhanced_image,
                    chrom_map=chrom_nonlinear_map,
                    default_enhanced_dark_weight=default_enhanced_dark_weight,
                )

        # --- Y/Cb/Cr spatial losses ---
        if self.nonlinear_y_spa_loss_weight > 0 and ycbcr_linear_org is not None:
            loss_y_spa, _ = self.l_spa(ycbcr_linear_org[:, 0:1, :, :],
                                       ycbcr_nonlinear_enh[:, 0:1, :, :],
                                       valid_mask, training=self.training)
            self._add_loss(loss_dict, 'loss_nonlinear_y_spa', loss_y_spa, self.nonlinear_y_spa_loss_weight)

        if self.nonlinear_cb_spa_loss_weight > 0 and ycbcr_linear_org is not None:
            loss_cb_spa, _ = self.l_spa(ycbcr_linear_org[:, 1:2, :, :],
                                        ycbcr_nonlinear_enh[:, 1:2, :, :],
                                        valid_mask, training=self.training)
            self._add_loss(loss_dict, 'loss_nonlinear_cb_spa', loss_cb_spa, self.nonlinear_cb_spa_loss_weight)

        if self.nonlinear_cr_spa_loss_weight > 0 and ycbcr_linear_org is not None:
            loss_cr_spa, _ = self.l_spa(ycbcr_linear_org[:, 2:3, :, :],
                                        ycbcr_nonlinear_enh[:, 2:3, :, :],
                                        valid_mask, training=self.training)
            self._add_loss(loss_dict, 'loss_nonlinear_cr_spa', loss_cr_spa, self.nonlinear_cr_spa_loss_weight)

        # --- YCbCr TV losses ---
        if self.linear_global_y_tv_loss_weight > 0 and ycbcr_linear_enh is not None:
            _ew = default_enhanced_edge_weight if self.linear_global_y_tv_loss_use_edge_weight else None
            if self.linear_global_y_tv_loss_reverse_dark_weight > 0 and _ew is not None:
                _ew = _ew * (reverse_dark_w * self.linear_global_y_tv_loss_reverse_dark_weight).clamp_min(1.0)
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(
                ycbcr_linear_enh[:, 0:1, :, :], valid_mask=valid_mask,
                weight_map=_ew, training=self.training)
            self._add_loss(loss_dict, 'loss_linear_global_y_tv', loss_tv, self.linear_global_y_tv_loss_weight)
            if return_visualization_data:
                vis_data['loss_tv_linear_enh_xdim'] = tmp_loss_x
                vis_data['loss_tv_linear_enh_ydim'] = tmp_loss_y
            if vis_hook is not None:
                vis_hook(
                    'linear_global_y_tv_loss',
                    linear_enhanced_image=linear_enhanced_image,
                    ycbcr_linear_enh=ycbcr_linear_enh,
                    default_enhanced_edge_weight=(default_enhanced_edge_weight if _ew is None else _ew),
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        if self.linear_global_cbcr_tv_loss_weight > 0 and ycbcr_linear_enh is not None:
            _ew = default_enhanced_edge_weight if self.linear_global_cbcr_tv_loss_use_edge_weight else None
            if self.linear_global_cbcr_tv_loss_reverse_dark_weight > 0 and _ew is not None:
                _ew = _ew * (reverse_dark_w * self.linear_global_cbcr_tv_loss_reverse_dark_weight).clamp_min(1.0)
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(
                ycbcr_linear_enh[:, 1:3, :, :], valid_mask=valid_mask,
                weight_map=_ew, training=self.training)
            self._add_loss(loss_dict, 'loss_linear_global_cbcr_tv', loss_tv, self.linear_global_cbcr_tv_loss_weight)
            if vis_hook is not None:
                vis_hook(
                    'linear_global_cbcr_tv_loss',
                    linear_enhanced_image=linear_enhanced_image,
                    ycbcr_linear_enh=ycbcr_linear_enh,
                    default_enhanced_edge_weight=(default_enhanced_edge_weight if _ew is None else _ew),
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        if self.nonlinear_y_tv_loss_weight > 0:
            _ew = default_enhanced_edge_weight if self.nonlinear_y_tv_loss_use_edge_weight else None
            if self.nonlinear_y_tv_loss_reverse_dark_weight > 0 and _ew is not None:
                _ew = _ew * (reverse_dark_w * self.nonlinear_y_tv_loss_reverse_dark_weight).clamp_min(1.0)
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(
                ycbcr_nonlinear_enh[:, 0:1, :, :], valid_mask=valid_mask,
                weight_map=_ew, training=self.training)
            self._add_loss(loss_dict, 'loss_nonlinear_y_tv', loss_tv, self.nonlinear_y_tv_loss_weight)
            if return_visualization_data:
                vis_data['loss_tv_nonlinear_y_xdim'] = tmp_loss_x
                vis_data['loss_tv_nonlinear_y_ydim'] = tmp_loss_y
            if vis_hook is not None:
                vis_hook(
                    'nonlinear_y_tv_loss',
                    nonlinear_enhanced_image=nonlinear_enhanced_image,
                    ycbcr_nonlinear_enh=ycbcr_nonlinear_enh,
                    default_enhanced_edge_weight=(default_enhanced_edge_weight if _ew is None else _ew),
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        if self.nonlinear_cbcr_tv_loss_weight > 0:
            _ew = default_enhanced_edge_weight if self.nonlinear_cbcr_tv_loss_use_edge_weight else None
            if self.nonlinear_cbcr_tv_loss_reverse_dark_weight > 0 and _ew is not None:
                _ew = _ew * (reverse_dark_w * self.nonlinear_cbcr_tv_loss_reverse_dark_weight).clamp_min(1.0)
            loss_tv, tmp_loss_x, tmp_loss_y = tv_loss_isotropic_edge_aware(
                ycbcr_nonlinear_enh[:, 1:3, :, :], valid_mask=valid_mask,
                weight_map=_ew, training=self.training)
            self._add_loss(loss_dict, 'loss_nonlinear_cbcr_tv', loss_tv, self.nonlinear_cbcr_tv_loss_weight)
            if vis_hook is not None:
                vis_hook(
                    'nonlinear_cbcr_tv_loss',
                    nonlinear_enhanced_image=nonlinear_enhanced_image,
                    ycbcr_nonlinear_enh=ycbcr_nonlinear_enh,
                    default_enhanced_edge_weight=(default_enhanced_edge_weight if _ew is None else _ew),
                    tmp_loss_x=tmp_loss_x,
                    tmp_loss_y=tmp_loss_y,
                )

        # --- Preservation losses ---
        if self.sat_preserve_loss_weight > 0:
            loss_sat = sat_preserve_hinge_nodiv(default_enhanced_image, nonlinear_enhanced_image, valid_mask=valid_mask)
            self._add_loss(loss_dict, 'loss_sat_preserve_nonlinear', loss_sat, self.sat_preserve_loss_weight)
            if vis_hook is not None:
                vis_hook(
                    'sat_preserve_loss',
                    default_enhanced_image=default_enhanced_image,
                    nonlinear_enhanced_image=nonlinear_enhanced_image,
                    valid_mask=valid_mask,
                )

        if self.contrast_preserve_loss_weight > 0:
            loss_cp, loss_cp_map = contrast_preserve_hinge(
                ycbcr_nonlinear_enh[:, 0], ycbcr_nonlinear_org[:, 0],
                valid_mask=valid_mask, dark_weight=default_enhanced_dark_weight, training=self.training)
            self._add_loss(loss_dict, 'loss_contrast_preserve_nonlinear', loss_cp, self.contrast_preserve_loss_weight)
            if return_visualization_data:
                vis_data['loss_contrast_preserve_nonlinear_map'] = loss_cp_map

        # --- N2S losses ---
        if self.n2s_loss_linear_weight > 0 and linear_enhanced_image is not None and default_linear_enhanced_image is not None:
            mask = n2s_mask if n2s_mask is not None else valid_mask
            loss_n2s = compute_self_supervised_loss_v2(default_linear_enhanced_image, linear_enhanced_image, mask, valid_mask)
            self._add_loss(loss_dict, 'loss_n2s_linear', loss_n2s, self.n2s_loss_linear_weight)

        if self.n2s_loss_nonlinear_weight > 0:
            mask = n2s_mask if n2s_mask is not None else valid_mask
            loss_n2s = compute_self_supervised_loss_v2(default_enhanced_image, nonlinear_enhanced_image, mask, valid_mask)
            self._add_loss(loss_dict, 'loss_n2s_nonlinear', loss_n2s, self.n2s_loss_nonlinear_weight)

        # --- Range losses ---
        if self.linear_range_loss_weight > 0 and linear_enhanced_image is not None:
            self._add_loss(loss_dict, 'loss_linear_range', range_loss(linear_enhanced_image), self.linear_range_loss_weight)

        if self.nonlinear_range_loss_weight > 0:
            self._add_loss(loss_dict, 'loss_nonlinear_range', range_loss(nonlinear_enhanced_image), self.nonlinear_range_loss_weight)

        # --- Hessian losses ---
        if self.hessian_glo_ccm_weight > 0 and glo is not None:
            ew = default_enhanced_edge_weight if self.hessian_glo_ccm_use_edge_weight else None
            loss_h, hessian_map = self.hessian_smoothness_loss(glo, valid_mask=valid_mask, edge_weight=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_hessian_glo_ccm', loss_h, self.hessian_glo_ccm_weight)
            if return_visualization_data:
                vis_data['hessian_glo_ccm_loss_map'] = hessian_map
            if vis_hook is not None:
                vis_hook(
                    'glo_ccm_param_hessian_loss',
                    default_enhanced_image=default_enhanced_image,
                    default_enhanced_edge_weight=default_enhanced_edge_weight,
                    params=glo,
                    hessian_map=hessian_map,
                )

        if self.hessian_nonlinear_weight > 0 and r_list is not None:
            ew = default_enhanced_edge_weight if self.hessian_nonlinear_use_edge_weight else None
            loss_h, hessian_nonlinear_map = self.hessian_smoothness_loss(
                torch.cat(r_list, dim=1), valid_mask=valid_mask,
                edge_weight=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_hessian_nonlinear', loss_h, self.hessian_nonlinear_weight)
            if return_visualization_data:
                vis_data['hessian_nonlinear_loss_map'] = hessian_nonlinear_map

        if self.hessian_glo_ccm_img_magnitude_weight > 0 and linear_enhanced_image is not None:
            ew = default_enhanced_edge_weight if self.hessian_glo_ccm_img_magnitude_use_edge_weight else None
            mag = torch.linalg.norm(linear_enhanced_image, 2, dim=1, keepdim=True)
            loss_h, _ = self.hessian_smoothness_loss(mag, valid_mask=valid_mask, edge_weight=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_hessian_linear_glo_ccm_img_magnitude', loss_h,
                           self.hessian_glo_ccm_img_magnitude_weight)

        if self.hessian_nonlinear_img_magnitude_weight > 0:
            ew = default_enhanced_edge_weight if self.hessian_nonlinear_img_magnitude_use_edge_weight else None
            mag = torch.linalg.norm(nonlinear_enhanced_image, 2, dim=1, keepdim=True)
            loss_h, _ = self.hessian_smoothness_loss(mag, valid_mask=valid_mask, edge_weight=ew, training=self.training)
            self._add_loss(loss_dict, 'loss_hessian_nonlinear_img_magnitude', loss_h,
                           self.hessian_nonlinear_img_magnitude_weight)

        if return_visualization_data:
            if nonlinear_residual is None:
                vis_data['nonlinear_residual'] = nonlinear_enhanced_image - default_enhanced_image
                if vis_data['pred_nonlinear_residual_ycbcr'] is None:
                    vis_data['pred_nonlinear_residual_ycbcr'] = rgb_to_ycbcr(vis_data['nonlinear_residual'])

            if self.chromaticity_loss_nonlinear_weight > 0:
                vis_data['chrom_nonlinear_map'] = chrom_nonlinear_map

            if self.L_spa_loss_weight > 0:
                _, loss_l_spa_map = self.l_spa(
                    ycbcr_nonlinear_org[:, 0:1, ...],
                    ycbcr_nonlinear_enh[:, 0:1, ...],
                    valid_mask=valid_mask, training=False)
                vis_data['loss_L_spa_map'] = loss_l_spa_map

            if default_linear_enhanced_image is not None:
                _, dx, dy = tv_loss_isotropic_edge_aware(
                    default_linear_enhanced_image, valid_mask=valid_mask, training=False)
                vis_data['loss_tv_default_linear_enh_xdim'] = dx
                vis_data['loss_tv_default_linear_enh_ydim'] = dy

            _, dx, dy = tv_loss_isotropic_edge_aware(
                default_enhanced_image, valid_mask=valid_mask, training=False)
            vis_data['loss_tv_default_enh_xdim'] = dx
            vis_data['loss_tv_default_enh_ydim'] = dy

            if vis_data['loss_tv_nonlinear_enh_xdim'] is None:
                _, dx, dy = tv_loss_isotropic_edge_aware(
                    nonlinear_enhanced_image, valid_mask=valid_mask, training=False)
                vis_data['loss_tv_nonlinear_enh_xdim'] = dx
                vis_data['loss_tv_nonlinear_enh_ydim'] = dy

            if linear_enhanced_image is not None and vis_data['loss_tv_linear_enh_xdim'] is None:
                _, dx, dy = tv_loss_isotropic_edge_aware(
                    linear_enhanced_image, valid_mask=valid_mask, training=False)
                vis_data['loss_tv_linear_enh_xdim'] = dx
                vis_data['loss_tv_linear_enh_ydim'] = dy

            if vis_data['loss_tv_nonlinear_y_xdim'] is None:
                _, dx, dy = tv_loss_isotropic_edge_aware(
                    ycbcr_nonlinear_enh[:, 0:1, :, :], valid_mask=valid_mask, training=False)
                vis_data['loss_tv_nonlinear_y_xdim'] = dx
                vis_data['loss_tv_nonlinear_y_ydim'] = dy

            return loss_dict, vis_data

        return loss_dict
