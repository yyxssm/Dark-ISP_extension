import os
from os.path import join

import cv2
import numpy as np
import scipy.stats as stats
import torch


def process(img, shape):
    img4c = np.transpose(img, (2, 0, 1))
    _, h, w = img4c.shape
    h2 = int(h * 2)
    w2 = int(w * 2)
    cfa_img = np.zeros((h2, w2), dtype=np.float32)
    cfa_img[0:h2:2, 0:w2:2] = img4c[0, :, :]
    cfa_img[0:h2:2, 1:w2:2] = img4c[1, :, :]
    cfa_img[1:h2:2, 1:w2:2] = img4c[2, :, :]
    cfa_img[1:h2:2, 0:w2:2] = img4c[3, :, :]
    bayer = (cfa_img * 255.).round().astype(np.uint8)
    rgb = cv2.cvtColor(bayer, cv2.COLOR_BAYER_RG2RGB)
    return cv2.resize(rgb, shape)


def _get_calibrated_cam2rgb():
    return np.array([[2.04840695, -1.27161572, 0.22320878],
                     [-0.22163155, 1.77694640, -0.55531485],
                     [-0.00770995, -0.59257895, 1.60028890]],
                    dtype=np.float32)


def _random_gains():
    rgb_gain = 1.0 / np.random.normal(0.8, 0.1)
    red_gain = np.random.uniform(1.9, 2.4)
    blue_gain = np.random.uniform(1.5, 1.9)
    return rgb_gain, red_gain, blue_gain


def _inverse_smoothstep(image):
    image = np.clip(image, 0.0, 1.0)
    return 0.5 - np.sin(np.arcsin(1.0 - 2.0 * image) / 3.0)


def _gamma_expansion(image):
    return np.maximum(image, 1e-8) ** 2.2


def _apply_ccm(image, ccm):
    shape = image.shape
    image = np.reshape(image, [-1, 3])
    image = np.tensordot(image, ccm, [[-1], [-1]])
    return np.reshape(image, shape)


def _safe_invert_gains(image, rgb_gain, red_gain, blue_gain):
    gains = np.stack((1.0 / red_gain, 1.0, 1.0 / blue_gain)) / rgb_gain
    gains = gains.squeeze()[None, None, :]
    gray = np.mean(image, axis=-1, keepdims=True)
    inflection = 0.9
    mask = (np.maximum(gray - inflection, 0.0) / (1.0 - inflection)) ** 2.0
    safe_gains = np.maximum(mask + (1.0 - mask) * gains, gains)
    return image * safe_gains


def _mosaic(image):
    shape = image.shape
    red = image[0::2, 0::2, 0]
    green_red = image[0::2, 1::2, 1]
    green_blue = image[1::2, 0::2, 1]
    blue = image[1::2, 1::2, 2]
    out = np.stack((red, green_red, blue, green_blue), axis=-1)
    out = np.reshape(out, (shape[0] // 2, shape[1] // 2, 4))
    return out


def unprocess(image):
    cam2rgb = _get_calibrated_cam2rgb()
    rgb2cam = np.linalg.inv(cam2rgb)
    rgb_gain, red_gain, blue_gain = _random_gains()
    image = _inverse_smoothstep(image)
    image = _gamma_expansion(image)
    image = _apply_ccm(image, rgb2cam)
    image = _safe_invert_gains(image, rgb_gain, red_gain, blue_gain)
    image = np.clip(image, 0.0, 1.0)
    image = _mosaic(image)
    wb = np.stack((red_gain, 1.0, blue_gain, 1.0)) * rgb_gain
    return image, cam2rgb, wb


class LISNoiseModel:

    def __init__(self,
                 param_dir=None,
                 model='g',
                 camera='CanonEOS5D4',
                 use_255=True,
                 pre_adjust_brightness=False,
                 mode='addnoise',
                 to_rgb=True,
                 fix_noise=False,
                 dark_ratio=(0, 1.0),
                 noise_ratio=(10, 100)):
        self.mode = mode
        self.to_rgb = to_rgb
        self.fix_noise = fix_noise
        self.camera = camera
        if param_dir is None:
            raise ValueError('param_dir must be provided for LISNoiseModel')
        self.param_dir = param_dir
        self.camera_params = {
            camera:
            np.load(
                join(self.param_dir, f'{camera}_params.npy'),
                allow_pickle=True).item()
        }
        self.model = model
        self.use_255 = use_255
        self.pre_adjust_brightness = pre_adjust_brightness
        self.dark_ratio = dark_ratio
        self.noise_ratio = noise_ratio

    def _sample_params(self):
        camera_params = self.camera_params[self.camera]
        k_min = camera_params['Kmin']
        k_max = camera_params['Kmax']
        g_shape = np.random.choice(camera_params['G_shape'])
        ind = np.random.randint(0, camera_params['color_bias'].shape[0])
        color_bias = camera_params['color_bias'][ind, :]
        profile = 'Profile-1'
        camera_params = camera_params[profile]
        log_k = np.random.uniform(low=np.log(k_min), high=np.log(k_max))
        log_g_scale = np.random.standard_normal() * camera_params[
            'g_scale']['sigma'] + camera_params['g_scale']['slope'] * log_k + \
            camera_params['g_scale']['bias']
        log_g_lambda = np.random.standard_normal() * camera_params[
            'G_scale']['sigma'] + camera_params['G_scale']['slope'] * log_k + \
            camera_params['G_scale']['bias']
        log_r_scale = np.random.standard_normal() * camera_params[
            'R_scale']['sigma'] + camera_params['R_scale']['slope'] * log_k + \
            camera_params['R_scale']['bias']
        k = np.exp(log_k)
        g_scale = np.exp(log_g_scale)
        g_lambda = np.exp(log_g_lambda)
        r_scale = np.exp(log_r_scale)
        ratio = np.random.uniform(
            low=self.noise_ratio[0], high=self.noise_ratio[1])
        saturation_level = 16383 - 512
        q_step = 1
        return k, color_bias, g_scale, g_lambda, g_shape, r_scale, q_step, \
            saturation_level, ratio

    def add_color_bias(self, img, color_bias):
        return img + color_bias.reshape((1, 1, img.shape[2]))

    def add_banding_noise(self, img, scale):
        return img + np.random.randn(img.shape[0], 1, img.shape[2]).astype(
            np.float32) * scale

    def add_noise(self, image, params=None):
        if params is None:
            k, color_bias, g_scale, g_lambda, g_shape, r_scale, q_step, \
                saturation_level, ratio = self._sample_params()
        else:
            k, color_bias, g_scale, g_lambda, g_shape, r_scale, q_step, \
                saturation_level, ratio = params

        image = image * saturation_level
        image = image / ratio
        if 'P' in self.model:
            noisy = np.random.poisson(image / k).astype(np.float32) * k
        elif 'p' in self.model:
            noisy = image + np.random.randn(*image.shape).astype(np.float32) * \
                np.sqrt(np.maximum(k * image, 1e-10))
        else:
            noisy = image

        if 'g' in self.model:
            noisy = noisy + np.random.randn(*image.shape).astype(
                np.float32) * np.maximum(g_scale, 1e-10)
        elif 'G' in self.model:
            noisy = noisy + stats.tukeylambda.rvs(
                g_shape, loc=0, scale=g_lambda,
                size=image.shape).astype(np.float32)

        if 'B' in self.model:
            noisy = self.add_color_bias(noisy, color_bias=color_bias)
        if 'R' in self.model:
            noisy = self.add_banding_noise(noisy, scale=r_scale)
        if 'U' in self.model:
            noisy = noisy + np.random.uniform(
                low=-0.5 * q_step, high=0.5 * q_step)
        return noisy, saturation_level, ratio

    def add_noise_255(self, image, params=None):
        image = (1.0 / 255.) * np.array(image).astype(np.float32)
        noisy, _, _ = self.add_noise(image, params)
        return (noisy * 255).round()

    def unprocess(self, image, addnoise=True, return_clean=False):
        if self.to_rgb:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        height, width, _ = image.shape
        image = cv2.resize(image, (width // 2 * 2, height // 2 * 2))
        if self.use_255:
            image = np.array(image).astype(np.float32) / 255.

        raw, ccm, wb = unprocess(image)
        if addnoise:
            noisy_raw, saturation_level, ratio = self.add_noise(raw.copy())
            noisy_result = process(noisy_raw, (width, height))
            if self.to_rgb:
                noisy_result = cv2.cvtColor(noisy_result, cv2.COLOR_RGB2BGR)
            if return_clean:
                clean_result = process(raw, (width, height))
                if self.to_rgb:
                    clean_result = cv2.cvtColor(clean_result,
                                                cv2.COLOR_RGB2BGR)
                return noisy_result, clean_result, ccm, wb, saturation_level, ratio
            return noisy_result

        result = process(raw, (width, height))
        if self.to_rgb:
            result = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
        return result


class LISAddNoisyImg(LISNoiseModel):

    def __init__(self,
                 param_dir,
                 model='g',
                 camera='CanonEOS5D4',
                 use_255=True,
                 pre_adjust_brightness=False,
                 mode='addnoise',
                 fix_noise=False,
                 dark_ratio=(0, 1.0),
                 noise_ratio=(10, 100),
                 only_noise=True):
        super().__init__(
            param_dir=param_dir,
            model=model,
            camera=camera,
            use_255=use_255,
            pre_adjust_brightness=pre_adjust_brightness,
            mode=mode,
            fix_noise=fix_noise,
            dark_ratio=dark_ratio,
            noise_ratio=noise_ratio)
        self.only_noise = only_noise

    def __call__(self, results, params=None):
        results['ori_img'] = results['img'].copy()
        dark_scale = np.random.uniform(self.dark_ratio[0], self.dark_ratio[1])
        image = results['img']
        if self.mode == 'addnoise':
            if self.use_255:
                results['noisy_img'] = self.add_noise_255(image, params) * dark_scale
            else:
                noisy_img, _, _ = self.add_noise(image, params)
                results['noisy_img'] = noisy_img * dark_scale
        elif self.mode == 'unprocess':
            clean_img = self.unprocess(image, addnoise=False)
            results['img'] = clean_img * dark_scale
        elif self.mode == 'unprocess_addnoise':
            noisy_img, clean_img, _, _, _, _ = self.unprocess(
                image, addnoise=True, return_clean=True)
            results['noisy_img'] = noisy_img * dark_scale
            results['img'] = clean_img * dark_scale
        else:
            raise NotImplementedError

        if self.only_noise:
            results['img'] = results['noisy_img']
        return results
