import os

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib import pyplot as plt


def ycbcr_to_rgb(ycbcr_tensor):
    if ycbcr_tensor.dim() == 3:
        ycbcr_tensor = ycbcr_tensor.unsqueeze(0)
        squeeze_back = True
    else:
        squeeze_back = False

    y = ycbcr_tensor[:, 0:1]
    cb = ycbcr_tensor[:, 1:2] - 0.5
    cr = ycbcr_tensor[:, 2:3] - 0.5

    r = y + 1.402 * cr
    g = y - 0.344136 * cb - 0.714136 * cr
    b = y + 1.772 * cb
    rgb = torch.cat([r, g, b], dim=1).clamp(0, 1)
    if squeeze_back:
        rgb = rgb.squeeze(0)
    return rgb


class ISPLossVisualizer:
    def __init__(self, crop_h=400, crop_w=600, save_dpi=60, png_compress_level=9):
        self.crop_h = crop_h
        self.crop_w = crop_w
        self.save_dpi = save_dpi
        self.png_compress_level = png_compress_level

    def _crop(self, x):
        if x is None:
            return None
        if torch.is_tensor(x):
            if x.dim() == 4:
                return x[..., :self.crop_h, :self.crop_w]
            if x.dim() == 3:
                return x[:, :self.crop_h, :self.crop_w]
            if x.dim() == 2:
                return x[:self.crop_h, :self.crop_w]
        if isinstance(x, np.ndarray):
            if x.ndim == 4:
                return x[..., :self.crop_h, :self.crop_w]
            if x.ndim == 3:
                return x[:, :self.crop_h, :self.crop_w]
            if x.ndim == 2:
                return x[:self.crop_h, :self.crop_w]
        return x

    def _to_numpy(self, x):
        if x is None:
            return None
        if torch.is_tensor(x):
            return x.detach().cpu().numpy()
        if isinstance(x, np.ndarray):
            return x
        return np.asarray(x)

    def _to_imshow_array(self, x):
        array = self._to_numpy(x)
        if array is None:
            return None
        if array.ndim == 3:
            if array.shape[0] == 1:
                return array[0]
            if array.shape[0] in (3, 4):
                return np.moveaxis(array, 0, -1)
            if array.shape[-1] == 1:
                return array[..., 0]
        return array

    def _save(self, fig, save_path):
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.tight_layout()
        plt.savefig(
            save_path,
            dpi=self.save_dpi,
            bbox_inches='tight',
            pad_inches=0.05,
            pil_kwargs={
                'compress_level': self.png_compress_level,
                'optimize': True,
            })
        plt.close(fig)

    def visualize(self, vis_name, save_path, **kwargs):
        fn = getattr(self, f'visualize_{vis_name}', None)
        if fn is None:
            return
        fn(save_path=save_path, **kwargs)

    def visualize_ycbcr(self, save_path, ycbcr_nonlinear_org, ycbcr_nonlinear_enh,
                        nonlinear_enhanced_image, default_enhanced_image, index=0, **kwargs):
        fig = plt.figure(figsize=(15, 15))
        gs = plt.GridSpec(7, 4)
        org = self._crop(ycbcr_nonlinear_org[index]).detach().cpu().numpy()
        enh = self._crop(ycbcr_nonlinear_enh[index]).detach().cpu().numpy()
        y_max, y_min = max(org[0].max(), enh[0].max()), min(org[0].min(), enh[0].min())
        cb_max, cb_min = max(org[1].max(), enh[1].max()), min(org[1].min(), enh[1].min())
        cr_max, cr_min = max(org[2].max(), enh[2].max()), min(org[2].min(), enh[2].min())

        titles = [
            ('Nonlinear Y Original', org[0], y_min, y_max, (0, 0)),
            ('Nonlinear Cb Original', org[1], cb_min, cb_max, (0, 1)),
            ('Nonlinear Cr Original', org[2], cr_min, cr_max, (0, 2)),
            ('Nonlinear Y Pred', enh[0], y_min, y_max, (1, 0)),
            ('Nonlinear Cb Pred', enh[1], cb_min, cb_max, (1, 1)),
            ('Nonlinear Cr Pred', enh[2], cr_min, cr_max, (1, 2)),
        ]
        for title, data, vmin, vmax, (r, c) in titles:
            ax = fig.add_subplot(gs[r, c])
            im = ax.imshow(data, vmin=vmin, vmax=vmax)
            plt.colorbar(im, ax=ax)
            plt.title(title)
            ax.axis('off')

        colors_dist = plt.cm.tab10(np.linspace(0, 1, 12))
        for col, name in enumerate(['Y', 'Cb', 'Cr']):
            ax = fig.add_subplot(gs[2, col])
            org_data = org[col]
            enh_data = enh[col]
            bins = np.linspace(min(org_data.min(), enh_data.min()), max(org_data.max(), enh_data.max()), 26)
            ax.hist(org_data.flatten(), bins=bins, alpha=0.5, label='Original', color=colors_dist[4], density=False)
            ax.hist(enh_data.flatten(), bins=bins, alpha=0.5, label='Enhanced', color=colors_dist[0], density=False)
            ax.legend(fontsize=7, loc='upper right')
            ax.set_title(f'{name} Channel Distribution', fontsize=9)

        tmp_img = torch.cat((self._crop(ycbcr_nonlinear_enh[index, 0:1]), self._crop(ycbcr_nonlinear_org[index, 1:])), dim=0)
        ax = fig.add_subplot(gs[3, 0])
        ax.imshow(ycbcr_to_rgb(tmp_img).permute(1, 2, 0).detach().cpu().numpy())
        plt.title('Nonlinear Y + original CbCr')
        ax.axis('off')
        tmp_img = torch.cat((self._crop(ycbcr_nonlinear_org[index, 0:1]), self._crop(ycbcr_nonlinear_enh[index, 1:])), dim=0)
        ax = fig.add_subplot(gs[3, 1])
        ax.imshow(ycbcr_to_rgb(tmp_img).permute(1, 2, 0).detach().cpu().numpy())
        plt.title('original Y + Nonlinear CbCr')
        ax.axis('off')
        ax = fig.add_subplot(gs[3, 2])
        ax.imshow(self._crop(nonlinear_enhanced_image[index]).permute(1, 2, 0).detach().cpu().numpy())
        plt.title('Nonlinear Enhanced RGB')
        ax.axis('off')
        ax = fig.add_subplot(gs[3, 3])
        ax.imshow(self._crop(default_enhanced_image[index]).permute(1, 2, 0).detach().cpu().numpy())
        plt.title('Default Enhanced RGB')
        ax.axis('off')

        default_rgb = self._crop(default_enhanced_image[index]).detach().cpu().numpy()
        nonlinear_rgb = self._crop(nonlinear_enhanced_image[index]).detach().cpu().numpy()
        channel_names = ['R', 'G', 'B']
        for ch in range(3):
            tmp_min = max(nonlinear_rgb[ch].min(), default_rgb[ch].min())
            tmp_max = min(nonlinear_rgb[ch].max(), default_rgb[ch].max())
            ax = fig.add_subplot(gs[4, ch])
            im = ax.imshow(default_rgb[ch], vmin=tmp_min, vmax=tmp_max)
            plt.colorbar(im, ax=ax)
            plt.title(f'Default {channel_names[ch]}')
            ax.axis('off')
            ax = fig.add_subplot(gs[5, ch])
            im = ax.imshow(nonlinear_rgb[ch], vmin=tmp_min, vmax=tmp_max)
            plt.colorbar(im, ax=ax)
            plt.title(f'Nonlinear {channel_names[ch]}')
            ax.axis('off')
            ax = fig.add_subplot(gs[6, ch])
            bins = np.linspace(min(default_rgb[ch].min(), nonlinear_rgb[ch].min()),
                               max(default_rgb[ch].max(), nonlinear_rgb[ch].max()), 26)
            ax.hist(default_rgb[ch].flatten(), bins=bins, alpha=0.5, label='Default', color=colors_dist[4], density=False)
            ax.hist(nonlinear_rgb[ch].flatten(), bins=bins, alpha=0.5, label='Nonlinear', color=colors_dist[0], density=False)
            ax.legend(fontsize=7, loc='upper right')
            ax.set_title(f'{channel_names[ch]} Channel Distribution', fontsize=9)

        self._save(fig, save_path)

    def _visualize_chromaticity_common(self, save_path, image_a, image_b, chrom_map, dark_weight,
                                       title_a, title_b, gamma=False):
        if image_a is None or image_b is None or chrom_map is None or dark_weight is None:
            return
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        a = self._crop(image_a)
        b = self._crop(image_b)
        if gamma:
            a_show = (a ** (1 / 5.2))[0].permute(1, 2, 0).detach().cpu().numpy()
            b_show = (b ** (1 / 5.2))[0].permute(1, 2, 0).detach().cpu().numpy()
        else:
            a_show = a[0].permute(1, 2, 0).detach().cpu().numpy()
            b_show = b[0].permute(1, 2, 0).detach().cpu().numpy()
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(a_show); ax.set_title(title_a); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow(b_show); ax.set_title(title_b); ax.axis('off')
        c_orig = F.normalize(image_a, p=2, dim=1, eps=1e-6)
        c_enh = F.normalize(image_b, p=2, dim=1, eps=1e-6)
        ax = fig.add_subplot(gs[1, 0]); ax.imshow(self._to_numpy(self._crop(c_orig[0]).permute(1, 2, 0))); ax.set_title('c_orig'); ax.axis('off')
        ax = fig.add_subplot(gs[1, 1]); ax.imshow(self._to_numpy(self._crop(c_enh[0]).permute(1, 2, 0))); ax.set_title('c_enh'); ax.axis('off')
        chrom_map = self._to_numpy(self._crop(chrom_map))
        dark_weight_crop = self._to_numpy(self._crop(dark_weight[0]))
        if chrom_map.ndim == 3 and chrom_map.shape[0] == 1:
            chrom_map = chrom_map[0]
        if dark_weight_crop.ndim == 3 and dark_weight_crop.shape[0] == 1:
            dark_weight_crop = dark_weight_crop[0]
        ax = fig.add_subplot(gs[2, 0]); im = ax.imshow(chrom_map, vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'chrom_map w/ dark weight, mean: {chrom_map.mean():.4f}'); ax.axis('off')
        ax = fig.add_subplot(gs[2, 1]); tmp = chrom_map / np.clip(dark_weight_crop, 1e-6, None); im = ax.imshow(tmp, vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'chrom_map w/o dark weight, mean: {tmp.mean():.4f}'); ax.axis('off')
        ax = fig.add_subplot(gs[2, 2]); im = ax.imshow(dark_weight_crop, cmap='gray'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.0); ax.set_title('default_enhanced_dark_weight'); ax.axis('off')
        self._save(fig, save_path)

    def visualize_local_ccm_chromaticity(self, save_path, default_linear_enhanced_image, linear_local_ccm_image,
                                         chrom_map, default_enhanced_dark_weight, **kwargs):
        self._visualize_chromaticity_common(
            save_path, default_linear_enhanced_image, linear_local_ccm_image, chrom_map,
            default_enhanced_dark_weight, 'default_linear_enhanced_image ** 1/5.2',
            'linear_local_ccm_image ** 1/5.2', gamma=True)

    def visualize_global_ccm_chromaticity(self, save_path, default_linear_enhanced_image, linear_enhanced_image,
                                          chrom_map, default_enhanced_dark_weight, **kwargs):
        self._visualize_chromaticity_common(
            save_path, default_linear_enhanced_image, linear_enhanced_image, chrom_map,
            default_enhanced_dark_weight, 'default_linear_enhanced_image ** 1/5.2',
            'linear_enhanced_image ** 1/5.2', gamma=True)

    def visualize_nonlinear_chromaticity(self, save_path, default_enhanced_image, nonlinear_enhanced_image,
                                         chrom_map, default_enhanced_dark_weight, **kwargs):
        self._visualize_chromaticity_common(
            save_path, default_enhanced_image, nonlinear_enhanced_image, chrom_map,
            default_enhanced_dark_weight, 'default_nonlinear_enhanced_image',
            'nonlinear_enhanced_image', gamma=False)

    def visualize_glo_ccm_param_tv_loss(self, save_path, default_enhanced_image, glo=None,
                                        default_enhanced_edge_weight=None, edge_weight=None,
                                        tmp_loss_x=None, tmp_loss_y=None, total_tv=None,
                                        params=None, **kwargs):
        if glo is None:
            glo = params
        if glo is None:
            raise ValueError('`visualize_glo_ccm_param_tv_loss` requires `glo` or `params`.')
        wx = edge_weight[..., :-1, :-1]
        wy = edge_weight[..., :-1, :-1]
        for channel_index in [0, 4, 8]:
            fig = plt.figure(figsize=(15, 15))
            gs = fig.add_gridspec(3, 3)
            ax = fig.add_subplot(gs[0, 0])
            if channel_index == 0:
                ax.imshow(self._crop(default_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy())
                ax.set_title('default_enhanced_image')
                ax.axis('off')
            else:
                im = ax.imshow(self._crop(edge_weight[0]).permute(1, 2, 0).detach().cpu().numpy())
                ax.set_title('_edge_w')
                plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                ax.axis('off')
            ax = fig.add_subplot(gs[0, 1]); im = ax.imshow(self._crop(glo[0, channel_index]).detach().cpu().numpy()); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'glo channel {channel_index}'); ax.axis('off')
            ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._crop(default_enhanced_edge_weight[0, 0]).detach().cpu().numpy()); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title('default_enhanced_edge_weight')
            ax = fig.add_subplot(gs[1, 0]); im = ax.imshow(self._crop(tmp_loss_x[0, channel_index]).detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'tv loss_x (horizontal grad), mean: {self._crop(tmp_loss_x[0, channel_index]).mean().item():.4f}')
            ax = fig.add_subplot(gs[1, 1]); im = ax.imshow(self._crop(tmp_loss_y[0, channel_index]).detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'tv loss_y (vertical grad), mean: {self._crop(tmp_loss_y[0, channel_index]).mean().item():.4f}')
            plt.suptitle(f'TV Loss Visualization | total_tv={float(total_tv):.6f}', fontsize=14)
            ax = fig.add_subplot(gs[1, 2]); im = ax.imshow(self._crop((10 * wx * tmp_loss_x)[0, channel_index]).detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title('10*wx*tmp_loss_x')
            ax = fig.add_subplot(gs[2, 0]); im = ax.imshow(self._crop((wx * tmp_loss_x)[0, channel_index]).detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'wx*tmp_loss_x, mean: {self._crop((wx * tmp_loss_x)[0, channel_index]).mean().item():.4f}')
            ax = fig.add_subplot(gs[2, 1]); im = ax.imshow(self._crop((wy * tmp_loss_y)[0, channel_index]).detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'wy*tmp_loss_y, mean: {self._crop((wy * tmp_loss_y)[0, channel_index]).mean().item():.4f}')
            ax = fig.add_subplot(gs[2, 2]); im = ax.imshow(self._crop((10 * wy * tmp_loss_y)[0, channel_index]).detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title('10*wy*tmp_loss_y')
            self._save(fig, save_path.replace('.png', f'_channel{channel_index}.png'))

    def visualize_nonlinear_param_tv_loss(self, save_path, default_enhanced_image, params,
                                          default_enhanced_edge_weight, edge_weight,
                                          tmp_loss_x, tmp_loss_y, total_tv, **kwargs):
        wx = edge_weight[..., :-1, :-1]
        wy = edge_weight[..., :-1, :-1]
        for channel_index in [0, 1, 2]:
            fig = plt.figure(figsize=(15, 15))
            gs = fig.add_gridspec(3, 3)
            ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(default_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_enhanced_image'); ax.axis('off')
            ax = fig.add_subplot(gs[0, 1]); im = ax.imshow(self._crop(params[0, channel_index]).detach().cpu().numpy()); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'nonlinear channel {channel_index}'); ax.axis('off')
            ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(default_enhanced_edge_weight[0, 0].detach().cpu().numpy()); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title('default_enhanced_edge_weight')
            ax = fig.add_subplot(gs[1, 0]); im = ax.imshow(tmp_loss_x[0, channel_index].detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'tv loss_x (horizontal grad), mean: {self._crop(tmp_loss_x[0, channel_index]).mean().item():.4f}')
            ax = fig.add_subplot(gs[1, 1]); im = ax.imshow(tmp_loss_y[0, channel_index].detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'tv loss_y (vertical grad), mean: {self._crop(tmp_loss_y[0, channel_index]).mean().item():.4f}')
            plt.suptitle(f'TV Loss Visualization | total_tv={float(total_tv):.6f}', fontsize=14)
            ax = fig.add_subplot(gs[1, 2]); im = ax.imshow((10 * wx * tmp_loss_x[:, channel_index:channel_index+1])[0, 0].detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title('10*wx*tmp_loss_x')
            ax = fig.add_subplot(gs[2, 0]); im = ax.imshow((wx * tmp_loss_x[:, channel_index:channel_index+1])[0, 0].detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'wx*tmp_loss_x, mean: {self._crop((wx * tmp_loss_x)[0, channel_index]).mean().item():.4f}')
            ax = fig.add_subplot(gs[2, 1]); im = ax.imshow((wy * tmp_loss_y[:, channel_index:channel_index+1])[0, 0].detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'wy*tmp_loss_y, mean: {self._crop((wy * tmp_loss_y)[0, channel_index]).mean().item():.4f}')
            ax = fig.add_subplot(gs[2, 2]); im = ax.imshow((10 * wy * tmp_loss_y[:, channel_index:channel_index+1])[0, 0].detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title('10*wy*tmp_loss_y')
            self._save(fig, save_path.replace('.png', f'_channel{channel_index}.png'))

    def visualize_glo_ccm_param_hessian_loss(self, save_path, default_enhanced_image, default_enhanced_edge_weight,
                                             params, hessian_map, **kwargs):
        channel_index = 0
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(default_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow(1 - default_enhanced_edge_weight[0, channel_index].detach().cpu().numpy()); ax.set_title('1 - default_enhanced_edge_weight'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 2]); ax.imshow((default_enhanced_image + (1 - default_enhanced_edge_weight))[0].permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_enhanced_image + (1-default_enhanced_edge_weight)'); ax.axis('off')
        ax = fig.add_subplot(gs[1, 0]); ax.imshow(params[0, channel_index].detach().cpu().numpy()); ax.set_title('glo'); ax.axis('off')
        ax = fig.add_subplot(gs[1, 1]); im = ax.imshow(hessian_map[0, channel_index].detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title('hessian_glo_ccm_loss_map')
        ax = fig.add_subplot(gs[1, 2]); ax.imshow((hessian_map[0, channel_index:channel_index+1].repeat(3, 1, 1) + torch.cat([1 - default_enhanced_edge_weight[0, 0:1, 1:-1, 1:-1], torch.zeros_like(default_enhanced_edge_weight[0, 0, 1:-1, 1:-1]).repeat(2, 1, 1)], dim=0)).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('hessian_glo_ccm_loss_map + (1-default_enhanced_edge_weight)'); ax.axis('off')
        ax = fig.add_subplot(gs[2, 0]); ax.imshow(hessian_map[0, channel_index:channel_index+1].repeat(3, 1, 1).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('hessian_glo_ccm_loss_map repeat 3'); ax.axis('off')
        ax = fig.add_subplot(gs[2, 1]); im = ax.imshow((hessian_map * default_enhanced_edge_weight[0, 0:1, 1:-1, 1:-1])[0, channel_index].detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title('hessian_glo_ccm_loss_map * default_enhanced_edge_weight'); ax.axis('off')
        self._save(fig, save_path)

    def _visualize_ycbcr_tv_common(self, save_path, image, channel_map, default_enhanced_edge_weight,
                                   tmp_loss_x, tmp_loss_y, prefix):
        tmp_loss_sum = tmp_loss_x + tmp_loss_y
        vm = default_enhanced_edge_weight[..., :-1, :-1]
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(2 if channel_map.shape[1] == 1 else 3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title(prefix['image']); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); im = ax.imshow(self._crop(channel_map[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(prefix['c0']); ax.axis('off')
        if channel_map.shape[1] == 2:
            ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._crop(channel_map[0, 1]).detach().cpu().numpy(), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(prefix['c1']); ax.axis('off')
        else:
            ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._crop(default_enhanced_edge_weight[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title('default_enhanced_edge_weight'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')

        rows = [0] if channel_map.shape[1] == 1 else [0, 1]
        base_row = 1
        for idx, row_idx in enumerate(rows):
            label = 'Y' if channel_map.shape[1] == 1 else ['Cb', 'Cr'][idx]
            ax = fig.add_subplot(gs[base_row + idx, 0]); im = ax.imshow(self._crop(tmp_loss_sum[0, row_idx]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'tmp_loss_sum {label} w/o edge weight, mean={self._crop(tmp_loss_sum[0, row_idx]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
            ax = fig.add_subplot(gs[base_row + idx, 1]); im = ax.imshow(self._crop((tmp_loss_sum * vm)[0, row_idx]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'tmp_loss_sum {label} w/ edge weight, mean={self._crop((tmp_loss_sum * vm)[0, row_idx]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
            ax = fig.add_subplot(gs[base_row + idx, 2]); im = ax.imshow(self._crop((10 * tmp_loss_sum * vm)[0, row_idx]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'10 * tmp_loss_sum {label} w/ edge weight, mean={self._crop((tmp_loss_sum * vm)[0, row_idx]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        self._save(fig, save_path)

    def visualize_linear_global_y_tv_loss(self, save_path, linear_enhanced_image, ycbcr_linear_enh,
                                          default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y, **kwargs):
        self._visualize_ycbcr_tv_common(save_path, linear_enhanced_image, ycbcr_linear_enh[:, 0:1], default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y,
                                        {'image': 'linear_enhanced_image', 'c0': 'ycbcr_linear_enh'})

    def visualize_linear_global_cbcr_tv_loss(self, save_path, linear_enhanced_image, ycbcr_linear_enh,
                                             default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y, **kwargs):
        self._visualize_ycbcr_tv_common(save_path, linear_enhanced_image, ycbcr_linear_enh[:, 1:3], default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y,
                                        {'image': 'linear_enhanced_image', 'c0': 'cb_linear_enh', 'c1': 'cr_linear_enh'})

    def visualize_nonlinear_y_tv_loss(self, save_path, nonlinear_enhanced_image, ycbcr_nonlinear_enh,
                                      default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y, **kwargs):
        self._visualize_ycbcr_tv_common(save_path, nonlinear_enhanced_image, ycbcr_nonlinear_enh[:, 0:1], default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y,
                                        {'image': 'nonlinear_enhanced_image', 'c0': 'ycbcr_nonlinear_enh'})

    def visualize_nonlinear_cbcr_tv_loss(self, save_path, nonlinear_enhanced_image, ycbcr_nonlinear_enh,
                                         default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y, **kwargs):
        self._visualize_ycbcr_tv_common(save_path, nonlinear_enhanced_image, ycbcr_nonlinear_enh[:, 1:3], default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y,
                                        {'image': 'nonlinear_enhanced_image', 'c0': 'cb_nonlinear_enh', 'c1': 'cr_nonlinear_enh'})

    def visualize_local_img_tv_loss(self, save_path, default_linear_enhanced_image, linear_local_ccm_image,
                                    default_enhanced_edge_weight, tmp_loss_x, tmp_loss_y, **kwargs):
        tmp_loss_sum = tmp_loss_x + tmp_loss_y
        vm = default_enhanced_edge_weight[..., :-1, :-1]
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(default_linear_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_linear_local_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow(self._crop(linear_local_ccm_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('linear_local_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._crop(default_enhanced_edge_weight[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title('default_enhanced_edge_weight'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        for ch, title in enumerate(['R', 'G', 'B']):
            ax = fig.add_subplot(gs[1, ch]); im = ax.imshow(self._crop(tmp_loss_sum[0, ch]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'{title} dim w/o edge weight: tv loss x+y, mean: {self._crop(tmp_loss_sum[0, ch]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
            ax = fig.add_subplot(gs[2, ch]); im = ax.imshow(self._crop((tmp_loss_sum * vm)[0, ch]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'{title} dim w/ edge weight: tv loss x+y, mean: {self._crop((tmp_loss_sum * vm)[0, ch]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        self._save(fig, save_path)

    def visualize_linear_glo_ccm_img_tv_loss(self, save_path, default_linear_enhanced_image, linear_enhanced_image,
                                             default_enhanced_edge_weight, edge_weight, tmp_loss_x, tmp_loss_y, **kwargs):
        tmp_loss_sum = tmp_loss_x + tmp_loss_y
        vm = edge_weight[..., :-1, :-1]
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(default_linear_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_linear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow(self._crop(linear_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('linear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._crop(default_enhanced_edge_weight[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title('default_enhanced_edge_weight'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        for ch, title in enumerate(['R', 'G', 'B']):
            ax = fig.add_subplot(gs[1, ch]); im = ax.imshow(self._crop(tmp_loss_sum[0, ch]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'{title} dim w/o edge weight: tv loss x+y, mean: {self._crop(tmp_loss_sum[0, ch]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
            ax = fig.add_subplot(gs[2, ch]); im = ax.imshow(self._crop((tmp_loss_sum * vm)[0, ch]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'{title} dim w/ edge weight: tv loss x+y, mean: {self._crop((tmp_loss_sum * vm)[0, ch]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        self._save(fig, save_path)

    def visualize_nonlinear_img_tv_loss(self, save_path, default_enhanced_image, nonlinear_enhanced_image,
                                        default_enhanced_edge_weight, edge_weight, tmp_loss_x, tmp_loss_y, **kwargs):
        tmp_loss_sum = tmp_loss_x + tmp_loss_y
        vm = edge_weight[..., :-1, :-1]
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(default_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow(self._crop(nonlinear_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('nonlinear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._crop(default_enhanced_edge_weight[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title('default_enhanced_edge_weight'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        for ch, title in enumerate(['R', 'G', 'B']):
            ax = fig.add_subplot(gs[1, ch]); im = ax.imshow(self._crop(tmp_loss_sum[0, ch]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'{title} dim w/o edge weight: tv loss x+y, mean: {self._crop(tmp_loss_sum[0, ch]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
            ax = fig.add_subplot(gs[2, ch]); im = ax.imshow(self._crop((tmp_loss_sum * vm)[0, ch]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'{title} dim w/ edge weight: tv loss x+y, mean: {self._crop((tmp_loss_sum * vm)[0, ch]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        self._save(fig, save_path)

    def visualize_linear_glo_ccm_img_magnitude(self, save_path, default_linear_enhanced_image, linear_enhanced_image,
                                               linear_glo_ccm_image_magnitude, default_enhanced_edge_weight,
                                               tmp_loss_x, tmp_loss_y, **kwargs):
        default_mag = torch.linalg.norm(default_linear_enhanced_image, 2, dim=1, keepdim=True)
        tmp_max = max(default_mag.max(), linear_glo_ccm_image_magnitude.max())
        tmp_min = min(default_mag.min(), linear_glo_ccm_image_magnitude.min())
        tmp_loss_sum = tmp_loss_x + tmp_loss_y
        vm = default_enhanced_edge_weight[..., :-1, :-1]
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(default_linear_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_nonlinear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow(self._to_imshow_array(self._crop(linear_glo_ccm_image_magnitude[0]))); ax.set_title('nonlinear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._crop(default_enhanced_edge_weight[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title('default_enhanced_edge_weight'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        ax = fig.add_subplot(gs[1, 0]); im = ax.imshow(self._to_imshow_array(self._crop(default_mag[0])), vmin=tmp_min, vmax=tmp_max); ax.set_title(f'default_linear_enhanced_image_magnitude, mean: {self._crop(default_mag).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        ax = fig.add_subplot(gs[1, 1]); im = ax.imshow(self._to_imshow_array(self._crop(linear_glo_ccm_image_magnitude[0])), vmin=tmp_min, vmax=tmp_max); ax.set_title(f'linear_glo_ccm_image_magnitude, mean: {self._crop(linear_glo_ccm_image_magnitude).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        ax = fig.add_subplot(gs[2, 1]); im = ax.imshow(self._crop(tmp_loss_sum[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'magnitude tv loss x+y, mean: {self._crop(tmp_loss_sum[0, 0]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        ax = fig.add_subplot(gs[2, 2]); im = ax.imshow(self._crop((tmp_loss_sum * vm)[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'magnitude tv loss x+y w/ edge weight, mean: {self._crop((tmp_loss_sum * vm)[0, 0]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        self._save(fig, save_path)

    def visualize_nonlinear_img_magnitude(self, save_path, default_enhanced_image, nonlinear_enhanced_image,
                                          nonlinear_enhanced_image_magnitude, default_enhanced_edge_weight,
                                          tmp_loss_x, tmp_loss_y, **kwargs):
        default_mag = torch.linalg.norm(default_enhanced_image, 2, dim=1, keepdim=True)
        tmp_max = max(default_mag.max(), nonlinear_enhanced_image_magnitude.max())
        tmp_min = min(default_mag.min(), nonlinear_enhanced_image_magnitude.min())
        tmp_loss_sum = tmp_loss_x + tmp_loss_y
        vm = default_enhanced_edge_weight[..., :-1, :-1]
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(default_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_nonlinear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow(self._crop(nonlinear_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('nonlinear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._crop(default_enhanced_edge_weight[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title('default_enhanced_edge_weight'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        ax = fig.add_subplot(gs[1, 0]); im = ax.imshow(self._to_imshow_array(self._crop(default_mag[0])), vmin=tmp_min, vmax=tmp_max); ax.set_title(f'default_enhanced_image_magnitude, mean: {self._crop(default_mag).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        ax = fig.add_subplot(gs[1, 1]); im = ax.imshow(self._to_imshow_array(self._crop(nonlinear_enhanced_image_magnitude[0])), vmin=tmp_min, vmax=tmp_max); ax.set_title(f'nonlinear_enhanced_image_magnitude, mean: {self._crop(nonlinear_enhanced_image_magnitude).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        ax = fig.add_subplot(gs[2, 1]); im = ax.imshow(self._crop(tmp_loss_sum[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'magnitude tv loss x+y, mean: {self._crop(tmp_loss_sum[0, 0]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        ax = fig.add_subplot(gs[2, 2]); im = ax.imshow(self._crop((tmp_loss_sum * vm)[0, 0]).detach().cpu().numpy(), vmin=0, vmax=1); ax.set_title(f'magnitude tv loss x+y w/ edge weight, mean: {self._crop((tmp_loss_sum * vm)[0, 0]).mean().item():.4f}'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.axis('off')
        self._save(fig, save_path)

    def visualize_linear_glo_ccm_chrom_tv_loss(self, save_path, default_linear_enhanced_image, linear_enhanced_image,
                                               default_enhanced_dark_weight, default_enhanced_edge_weight,
                                               tmp_loss_x, tmp_loss_y, **kwargs):
        vm = default_enhanced_edge_weight[..., :-1, :-1]
        tmp_loss_sum = (tmp_loss_x + tmp_loss_y).sum(1)
        tmp_loss_map_w_dark_weight = tmp_loss_sum * vm[0]
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow((self._crop(default_linear_enhanced_image[0]) ** (1 / 5.2)).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_linear_enhanced_image ** 1/5.2'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow((self._crop(linear_enhanced_image[0]) ** (1 / 5.2)).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('linear_enhanced_image ** 1/5.2'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._to_imshow_array(self._crop(default_enhanced_dark_weight[0])), cmap='gray'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.0); ax.set_title('default_enhanced_dark_weight'); ax.axis('off')
        norm_default = F.normalize(default_linear_enhanced_image, p=2, dim=1, eps=1e-6)
        norm_enh = F.normalize(linear_enhanced_image, p=2, dim=1, eps=1e-6)
        ax = fig.add_subplot(gs[1, 0]); ax.imshow(self._crop(norm_default[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('Normalized default_linear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[1, 1]); ax.imshow(self._crop(norm_enh[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('Normalized linear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[2, 1]); im = ax.imshow(self._to_imshow_array(self._crop(tmp_loss_sum[0])), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'L1_n2s chrom_linear_local_ccm_map w/o dark weight, mean: {self._crop(tmp_loss_sum[0]).mean().item():.4f}'); ax.axis('off')
        ax = fig.add_subplot(gs[2, 2]); im = ax.imshow(self._to_imshow_array(self._crop(tmp_loss_map_w_dark_weight)), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'L1_n2s chrom_linear_local_ccm_map w dark weight, mean: {self._crop(tmp_loss_map_w_dark_weight).mean().item():.4f}'); ax.axis('off')
        self._save(fig, save_path)

    def visualize_nonlinear_chrom_tv_loss(self, save_path, default_enhanced_image, nonlinear_enhanced_image,
                                          default_enhanced_dark_weight, default_enhanced_edge_weight,
                                          tmp_loss_x, tmp_loss_y, **kwargs):
        vm = default_enhanced_edge_weight[..., :-1, :-1]
        tmp_loss_sum = (tmp_loss_x + tmp_loss_y).sum(1)
        tmp_loss_map_w_dark_weight = tmp_loss_sum * vm[0]
        fig = plt.figure(figsize=(15, 15))
        gs = fig.add_gridspec(3, 3)
        ax = fig.add_subplot(gs[0, 0]); ax.imshow(self._crop(default_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('default_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 1]); ax.imshow(self._crop(nonlinear_enhanced_image[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('nonlinear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[0, 2]); im = ax.imshow(self._to_imshow_array(self._crop(default_enhanced_dark_weight[0])), cmap='gray'); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.0); ax.set_title('default_enhanced_dark_weight'); ax.axis('off')
        norm_default = F.normalize(default_enhanced_image, p=2, dim=1, eps=1e-6)
        norm_enh = F.normalize(nonlinear_enhanced_image, p=2, dim=1, eps=1e-6)
        ax = fig.add_subplot(gs[1, 0]); ax.imshow(self._crop(norm_default[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('Normalized default_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[1, 1]); ax.imshow(self._crop(norm_enh[0]).permute(1, 2, 0).detach().cpu().numpy()); ax.set_title('Normalized nonlinear_enhanced_image'); ax.axis('off')
        ax = fig.add_subplot(gs[2, 1]); im = ax.imshow(self._to_imshow_array(self._crop(tmp_loss_sum[0])), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'L1_n2s chrom_linear_local_ccm_map w/o dark weight, mean: {self._crop(tmp_loss_sum[0]).mean().item():.4f}'); ax.axis('off')
        ax = fig.add_subplot(gs[2, 2]); im = ax.imshow(self._to_imshow_array(self._crop(tmp_loss_map_w_dark_weight)), vmin=0, vmax=1); plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04); ax.set_title(f'L1_n2s chrom_linear_local_ccm_map w dark weight, mean: {self._crop(tmp_loss_map_w_dark_weight).mean().item():.4f}'); ax.axis('off')
        self._save(fig, save_path)
