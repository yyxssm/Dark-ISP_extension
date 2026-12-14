import datetime
import os

import torch
from matplotlib import pyplot as plt

from mmseg.registry import MODELS

from .darkisp_raw_mit import (DarkISP_RAW_MixVisionTransformer,
                              color_transform, default_ISP,
                              gamma_expansion,
                              soft_clamp_min0)


@MODELS.register_module()
class DarkISP_RAW_DTP_SwinTransformer(DarkISP_RAW_MixVisionTransformer):
    """DarkISP RAW enhancement front-end with Swin Transformer segmentation backbone."""

    def __init__(self,
                 swin_backbone,
                 disentangle_head=None,
                 detach_illumination_features=True,
                 bypass_disentangle=False,
                 normalize_enhanced=True,
                 clamp_enhanced_for_swin=True,
                 imagenet_mean=(123.675, 116.28, 103.53),
                 imagenet_std=(58.395, 57.12, 57.375),
                 **kwargs):
        kwargs.setdefault('init_cfg', None)
        kwargs.update(
            embed_dims=8,
            num_layers=[1, 1, 1, 1],
            num_heads=[1, 1, 1, 1],
            fea_c_s=[8, 8, 8],
            ada_c_s=[4, 4, 4],
            mid_c_s=[8, 8, 8])
        super().__init__(**kwargs)
        self.bypass_disentangle = bypass_disentangle
        self.swin_backbone = MODELS.build(swin_backbone)
        self.disentangle_head = (
            None if (self.bypass_disentangle or disentangle_head is None)
            else MODELS.build(disentangle_head))
        self.detach_illumination_features = detach_illumination_features
        self.normalize_enhanced = normalize_enhanced
        self.clamp_enhanced_for_swin = clamp_enhanced_for_swin

        mean = torch.tensor(imagenet_mean, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor(imagenet_std, dtype=torch.float32).view(1, 3, 1, 1)
        self.register_buffer('_imnet_mean', mean, persistent=False)
        self.register_buffer('_imnet_std', std, persistent=False)

        for attr in ('layers', 'pre_encoder', 'model_adapter', 'merge_1',
                     'merge_2', 'merge_3'):
            if hasattr(self, attr):
                delattr(self, attr)
        self.merge_blocks = []

    def init_weights(self):
        super().init_weights()
        self.swin_backbone.init_weights()
        if self.disentangle_head is not None:
            self.disentangle_head.init_weights()

    def _norm_std2imnet(self, img):
        if self.clamp_enhanced_for_swin:
            img = img.clamp(0.0, 1.0)
        return (img * 255.0 - self._imnet_mean) / self._imnet_std

    def _forward_enhance_only(self, x_i, batch_data_samples=None,
                              metainfo=None):
        self._backbone_losses = {}

        skip_loss = getattr(self, 'skip_isp_loss', False) and self.training
        try:
            from mmengine.logging import MessageHub
            stage = MessageHub.get_current_instance().get_info(
                'loop_stage', default=None)
        except Exception:
            stage = None
        self._is_testing = (stage == 'test')
        need_isp_loss_vis = self._is_testing
        need_isp_loss_store = self.training and not skip_loss
        need_isp_loss_pass = need_isp_loss_store or need_isp_loss_vis

        default_enhanced_image = None
        default_linear_enhanced_image = None
        linear_enhanced_image = None
        nonlinear_enhanced_image = None
        linear_local_ccm_image = None
        linear_enhanced_ccm = None
        glo = None
        local = None
        r_list = None
        nonlinear_residual = None

        if self.version == 'v0':
            default_enhanced_image, default_linear_enhanced_image = \
                default_ISP(x_i, metainfo)
            default_enhanced_image = default_enhanced_image.detach()
            default_linear_enhanced_image = \
                default_linear_enhanced_image.detach()
            linear_enhanced_image = default_linear_enhanced_image
            nonlinear_enhanced_image = default_enhanced_image
            x = nonlinear_enhanced_image
            isp_vis_data = None

        elif self.version == 'v2':
            if x_i.shape[1] == 4:
                x = self._raw_to_rgb(x_i)
            else:
                x = x_i
            x = x.clip(0, 1)
            default_enhanced_image = x
            x_nl, r_list, nonlinear_residual = self.nonlinear(x)
            nonlinear_enhanced_image = x_nl
            if need_isp_loss_pass:
                vis_hook = self._build_isp_loss_vis_hook(batch_data_samples)
                isp_result = self.isp_loss_calc(
                    nonlinear_enhanced_image=x_nl,
                    default_enhanced_image=x,
                    r_list=r_list,
                    vis_hook=vis_hook,
                    return_visualization_data=self._is_testing)
                isp_losses = isp_result[0] if self._is_testing else isp_result
                if need_isp_loss_store:
                    self._backbone_losses.update(isp_losses)
            x = x_nl

        elif self.version in ['v3_n2s_ccm_global_map_v2']:
            default_enhanced_image, default_linear_enhanced_image = default_ISP(
                x_i, metainfo)
            default_linear_enhanced_image = default_linear_enhanced_image.detach()

            n2s_mask = None
            input_raw = x_i
            input_linear_isp_image = default_linear_enhanced_image
            if self.n2s_input_masking and self.training and self._n2s_any:
                from mmengine.logging import MessageHub
                _cur_iter = MessageHub.get_current_instance().get_info('iter') or 0
                input_raw, n2s_mask = self.masker.mask(x_i, iteration=_cur_iter)
                _, input_linear_isp_image = default_ISP(input_raw, metainfo)
                input_linear_isp_image = input_linear_isp_image.detach()

            linear_enhanced_ccm, glo, local = None, None, None
            if self.params_predictor is not None:
                wb_ccm_mat = self.whittened_mat(metainfo)
                linear_enhanced_ccm, glo, local = self.params_predictor(
                    input_raw, wb_ccm_mat)
            b, _, h, w = x_i.shape

            linear_enhanced_image = input_linear_isp_image
            local_for_global = input_linear_isp_image

            if self.enable_local_linear and local is not None:
                zero = torch.zeros_like(wb_ccm_mat)
                linear_local_residual, _ = color_transform(
                    input_raw, zero, dmat=local)
                linear_local_ccm_image = (
                    linear_local_residual + input_linear_isp_image)
                linear_local_ccm_image = torch.relu(linear_local_ccm_image)
                linear_enhanced_image = linear_local_ccm_image
                local_for_global = linear_local_ccm_image

            if self.enable_global_linear and glo is not None:
                glo_3x3 = glo.permute(0, 2, 3, 1).reshape(b, h, w, 3, 3)
                linear_enhanced_image = (
                    glo_3x3 @ local_for_global.permute(
                        0, 2, 3, 1).unsqueeze(-1))
                linear_enhanced_image = linear_enhanced_image.squeeze(-1).permute(
                    0, 3, 1, 2)
                linear_enhanced_image = soft_clamp_min0(linear_enhanced_image)
            linear_enhanced_image = torch.clamp(linear_enhanced_image, max=1.0)
            if self.nonlinear is not None:
                x_nl, r_list, nonlinear_residual = self.nonlinear(
                    linear_enhanced_image,
                    use_res_flag=self.nonlinear_use_res_flag)
                nonlinear_enhanced_image = x_nl
            elif self.fixed_nonlinear_gamma is not None:
                nonlinear_enhanced_image = gamma_expansion(
                    linear_enhanced_image, self.fixed_nonlinear_gamma)
                nonlinear_residual = nonlinear_enhanced_image - linear_enhanced_image
            else:
                nonlinear_enhanced_image = linear_enhanced_image
            x = nonlinear_enhanced_image

            if need_isp_loss_pass:
                vis_hook = self._build_isp_loss_vis_hook(batch_data_samples)
                isp_kwargs = dict(
                    n2s_mask=n2s_mask,
                    nonlinear_enhanced_image=nonlinear_enhanced_image,
                    default_enhanced_image=default_enhanced_image,
                    r_list=r_list,
                    batch_data_samples=batch_data_samples,
                    vis_hook=vis_hook,
                    linear_enhanced_image=linear_enhanced_image,
                    default_linear_enhanced_image=default_linear_enhanced_image,
                    linear_local_ccm_image=linear_local_ccm_image,
                    glo=glo,
                    local=local,
                    linear_enhanced_ccm=linear_enhanced_ccm,
                    return_visualization_data=self._is_testing)
                isp_result = self.isp_loss_calc(**isp_kwargs)
                if self._is_testing:
                    isp_losses, isp_vis_data = isp_result
                else:
                    isp_losses = isp_result
                    isp_vis_data = None
                if need_isp_loss_store:
                    self._backbone_losses.update(isp_losses)
            else:
                isp_vis_data = None

        else:
            if x_i.shape[1] == 4:
                x = self._raw_to_rgb(x_i)
            else:
                x = x_i
            x = x.clip(0, 1)
            nonlinear_enhanced_image = x
            isp_vis_data = None

        has_linear_outputs = self.version in [
            'v0', 'v3_n2s_ccm_global_map_v2'
        ]

        if batch_data_samples is not None and self._is_testing:
            info_dict = {}
            self._store_enhanced_images(
                batch_data_samples,
                info_dict,
                linear_enhanced_image=linear_enhanced_image
                if has_linear_outputs else None,
                nonlinear_enhanced_image=nonlinear_enhanced_image,
                linear_local_ccm_image=linear_local_ccm_image
                if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                default_enhanced_image=default_enhanced_image)
            self._store_comprehensive_analysis_data(
                batch_data_samples=batch_data_samples,
                input_image=x_i,
                nonlinear_enhanced_image=nonlinear_enhanced_image,
                default_enhanced_image=default_enhanced_image,
                linear_enhanced_image=linear_enhanced_image
                if has_linear_outputs else None,
                default_linear_enhanced_image=default_linear_enhanced_image
                if has_linear_outputs else None,
                linear_local_ccm_image=linear_local_ccm_image
                if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                linear_enhanced_ccm=linear_enhanced_ccm
                if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                glo=glo
                if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                local=local
                if self.version in ['v3_n2s_ccm_global_map_v2'] else None,
                r_list=r_list,
                vis_aux_data=isp_vis_data)

        if self.training:
            def _detach_or_none(tensor):
                return tensor.detach() if tensor is not None else None

            self._train_vis_payload = dict(
                cur_epoch=getattr(self, '_cur_epoch', None),
                default_linear_enhanced_image=_detach_or_none(
                    default_linear_enhanced_image),
                default_enhanced_image=_detach_or_none(
                    default_enhanced_image),
                linear_local_ccm_image=_detach_or_none(
                    linear_local_ccm_image),
                linear_enhanced_image=_detach_or_none(linear_enhanced_image),
                nonlinear_enhanced_image=_detach_or_none(
                    nonlinear_enhanced_image),
                nonlinear_residual=_detach_or_none(nonlinear_residual))

        self._last_enhanced_image = x
        return x

    def _maybe_save_training_vis(self):
        payload = getattr(self, '_train_vis_payload', None)
        self._train_vis_payload = None
        if payload is None:
            return

        default_linear_enhanced_image = payload.get(
            'default_linear_enhanced_image')
        default_enhanced_image = payload.get('default_enhanced_image')
        linear_enhanced_image = payload.get('linear_enhanced_image')
        nonlinear_enhanced_image = payload.get('nonlinear_enhanced_image')
        if (default_linear_enhanced_image is None
                or default_enhanced_image is None
                or linear_enhanced_image is None
                or nonlinear_enhanced_image is None):
            return

        vis_scale_factor = 10
        save_interval = 1000
        if not hasattr(self, '_train_vis_cnt'):
            self._train_vis_cnt = 0
            from mmengine.logging import MMLogger
            logger = MMLogger.get_current_instance()
            if hasattr(logger, 'log_file') and logger.log_file is not None:
                log_dir = os.path.dirname(logger.log_file)
                self._train_vis_dir = os.path.join(log_dir, 'training_vis')
            else:
                timestamp = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                self._train_vis_dir = f'work_dirs/training_vis_{timestamp}'
            os.makedirs(self._train_vis_dir, exist_ok=True)

        self._train_vis_cnt += 1
        if self._train_vis_cnt % save_interval != 0:
            return
        if self._rank != 0:
            return

        linear_local_ccm_image = payload.get('linear_local_ccm_image')
        nonlinear_residual_vis = payload.get('nonlinear_residual')
        nonlinear_residual_title = (
            f'{vis_scale_factor} * Nonlinear Enhanced Residual')
        if nonlinear_residual_vis is None:
            nonlinear_residual_vis = (
                nonlinear_enhanced_image - linear_enhanced_image)
            nonlinear_residual_title = (
                f'{vis_scale_factor} * Nonlinear Enhanced Residual (fallback)')

        fig = plt.figure(figsize=(12, 12))
        title = ''
        for k, v in self._backbone_losses.items():
            title += f'{k}: {v.mean().item():.4f}\n'
        fig.suptitle(title, fontsize=12, y=0.995)
        gs = fig.add_gridspec(5, 2)

        ax = fig.add_subplot(gs[0, 0])
        ax.imshow(default_linear_enhanced_image[0].permute(
            1, 2, 0).detach().cpu().numpy().clip(0, 1))
        ax.set_title('Default Linear Enhanced')
        ax.axis('off')

        ax = fig.add_subplot(gs[0, 1])
        ax.imshow(default_enhanced_image[0].permute(
            1, 2, 0).detach().cpu().numpy().clip(0, 1))
        ax.set_title('Default Enhanced')
        ax.axis('off')

        if linear_local_ccm_image is not None:
            ax = fig.add_subplot(gs[1, 0])
            ax.imshow(linear_local_ccm_image[0].permute(
                1, 2, 0).detach().cpu().numpy().clip(0, 1))
            ax.set_title('Linear Enhanced local ccm')
            ax.axis('off')

            ax = fig.add_subplot(gs[2, 0])
            ax.imshow((vis_scale_factor * 10 * abs(
                linear_local_ccm_image - default_linear_enhanced_image)[0]
                .permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
            ax.set_title(
                f'{vis_scale_factor * 10} * abs(Linear Local ccm Enhanced - '
                'Default Linear Enhanced)')
            ax.axis('off')
        else:
            linear_residual = (
                linear_enhanced_image - default_linear_enhanced_image)

            ax = fig.add_subplot(gs[1, 0])
            ax.imshow((vis_scale_factor * linear_residual[0].permute(
                1, 2, 0).detach().cpu().numpy()).clip(0, 1))
            ax.set_title(f'{vis_scale_factor} * Linear Enhanced Residual')
            ax.axis('off')

            ax = fig.add_subplot(gs[2, 0])
            ax.imshow((vis_scale_factor * nonlinear_residual_vis[0].permute(
                1, 2, 0).detach().cpu().numpy()).clip(0, 1))
            ax.set_title(nonlinear_residual_title)
            ax.axis('off')

        ax = fig.add_subplot(gs[1, 1])
        ax.imshow(linear_enhanced_image[0].permute(
            1, 2, 0).detach().cpu().numpy().clip(0, 1))
        ax.set_title('Linear Enhanced')
        ax.axis('off')

        ax = fig.add_subplot(gs[2, 1])
        ax.imshow(nonlinear_enhanced_image[0].permute(
            1, 2, 0).detach().cpu().numpy().clip(0, 1))
        ax.set_title('Nonlinear Enhanced')
        ax.axis('off')

        if linear_local_ccm_image is not None:
            ax = fig.add_subplot(gs[3, 0])
            ax.imshow((linear_local_ccm_image[0]**(1 / 5.2)).permute(
                1, 2, 0).detach().cpu().numpy().clip(0, 1))
            ax.set_title('(Linear Enhanced local ccm) ** (1/5.2)')
            ax.axis('off')

            ax = fig.add_subplot(gs[3, 1])
            ax.imshow((vis_scale_factor * 10 * (
                default_linear_enhanced_image - linear_enhanced_image)[0]
                .permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
            ax.set_title(
                f'{vis_scale_factor * 10} * '
                '(Default Linear Enhanced - Linear Enhanced)')
            ax.axis('off')

            ax = fig.add_subplot(gs[4, 0])
            ax.imshow((linear_enhanced_image[0]**(1 / 5.2)).permute(
                1, 2, 0).detach().cpu().numpy().clip(0, 1))
            ax.set_title('(Linear Enhanced) ** (1/5.2)')
            ax.axis('off')
        else:
            ax = fig.add_subplot(gs[3, 0])
            ax.imshow((vis_scale_factor * 10 * (
                default_linear_enhanced_image - linear_enhanced_image)[0]
                .permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
            ax.set_title(
                f'{vis_scale_factor * 10} * '
                '(Default Linear Enhanced - Linear Enhanced)')
            ax.axis('off')

            ax = fig.add_subplot(gs[3, 1])
            ax.imshow((vis_scale_factor * (
                nonlinear_enhanced_image - default_enhanced_image)[0].permute(
                    1, 2, 0).detach().cpu().numpy()).clip(0, 1))
            ax.set_title(
                f'{vis_scale_factor} * '
                '(Nonlinear Enhanced - Default Enhanced)')
            ax.axis('off')

            ax = fig.add_subplot(gs[4, 0])
            ax.imshow((vis_scale_factor * 10 * (
                linear_enhanced_image - default_linear_enhanced_image)[0]
                .permute(1, 2, 0).detach().cpu().numpy()).clip(0, 1))
            ax.set_title(
                f'{vis_scale_factor * 10} * '
                '(Linear Enhanced - Default Linear Enhanced)')
            ax.axis('off')

        ax = fig.add_subplot(gs[4, 1])
        ax.imshow((vis_scale_factor * (
            default_enhanced_image - nonlinear_enhanced_image)[0].permute(
                1, 2, 0).detach().cpu().numpy()).clip(0, 1))
        ax.set_title(
            f'{vis_scale_factor} * '
            '(Default Enhanced - Nonlinear Enhanced)')
        ax.axis('off')

        cur_epoch = payload.get('cur_epoch')
        plt.tight_layout()
        plt.savefig(
            f'{self._train_vis_dir}/iter_{self._train_vis_cnt:06d}_'
            f'epoch_{cur_epoch}_rank_{self._rank}.png',
            dpi=100,
            bbox_inches='tight')
        plt.close(fig)

    def forward(self, x_i, cur_epoch=None, batch_data_samples=None,
                metainfo=None):
        if cur_epoch is not None:
            self._cur_epoch = cur_epoch
        enhanced = self._forward_enhance_only(
            x_i, batch_data_samples=batch_data_samples, metainfo=metainfo)

        if self.bypass_disentangle:
            self._maybe_save_training_vis()
            if self.normalize_enhanced:
                rgb_for_swin = self._norm_std2imnet(enhanced)
            else:
                rgb_for_swin = enhanced
            ref_feats = self.swin_backbone(rgb_for_swin)
            return ref_feats, None

        if self.training:
            repres, sod_losses = self.disentangle_head.forward_train(enhanced)
            if not getattr(self, 'skip_isp_loss', False):
                self._backbone_losses.update({
                    f'sod.{name}': value
                    for name, value in sod_losses.items()
                })
            self._maybe_save_training_vis()
        else:
            repres = self.disentangle_head(enhanced)

        reflectance = self._norm_std2imnet(repres.reflectance)
        ref_feats = self.swin_backbone(reflectance)
        ill_feats = repres.features
        if self.training and self.detach_illumination_features:
            ill_feats = ill_feats.detach()
        return ref_feats, ill_feats
