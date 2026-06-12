# Copyright (c) OpenMMLab. All rights reserved.
import os.path as osp
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock

import mmcv
import numpy as np
import torch
from mmengine.structures import PixelData

from mmseg.engine.hooks import SegRAWVisualizationHook, SegVisualizationHook
from mmseg.structures import SegDataSample
from mmseg.visualization import SegLocalVisualizer


class TestVisualizationHook(TestCase):

    def setUp(self) -> None:

        h = 288
        w = 512
        num_class = 2

        SegLocalVisualizer.get_instance('visualizer')
        SegLocalVisualizer.dataset_meta = dict(
            classes=('background', 'foreground'),
            palette=[[120, 120, 120], [6, 230, 230]])

        data_sample = SegDataSample()
        data_sample.set_metainfo({'img_path': 'tests/data/color.jpg'})
        self.data_batch = [{'data_sample': data_sample}] * 2

        pred_sem_seg_data = dict(data=torch.randint(0, num_class, (1, h, w)))
        pred_sem_seg = PixelData(**pred_sem_seg_data)
        pred_seg_data_sample = SegDataSample()
        pred_seg_data_sample.set_metainfo({'img_path': 'tests/data/color.jpg'})
        pred_seg_data_sample.pred_sem_seg = pred_sem_seg
        self.outputs = [pred_seg_data_sample] * 2

    def test_after_iter(self):
        runner = Mock()
        runner.iter = 1
        hook = SegVisualizationHook(draw=True, interval=1)
        hook._after_iter(
            runner, 1, self.data_batch, self.outputs, mode='train')
        hook._after_iter(runner, 1, self.data_batch, self.outputs, mode='val')
        hook._after_iter(runner, 1, self.data_batch, self.outputs, mode='test')

    def test_after_val_iter(self):
        runner = Mock()
        runner.iter = 2
        hook = SegVisualizationHook(interval=1)
        hook.after_val_iter(runner, 1, self.data_batch, self.outputs)

        hook = SegVisualizationHook(draw=True, interval=1)
        hook.after_val_iter(runner, 1, self.data_batch, self.outputs)

        hook = SegVisualizationHook(
            draw=True, interval=1, show=True, wait_time=1)
        hook.after_val_iter(runner, 1, self.data_batch, self.outputs)

    def test_after_test_iter(self):
        runner = Mock()
        runner.iter = 3
        hook = SegVisualizationHook(draw=True, interval=1)
        hook.after_test_iter(runner, 1, self.data_batch, self.outputs)

    def test_after_test_iter_with_test_out_dir(self):
        with TemporaryDirectory() as tmp_dir:
            runner = Mock()
            runner.iter = 3
            runner.work_dir = tmp_dir
            runner.timestamp = 'timestamp'
            hook = SegVisualizationHook(
                draw=True, interval=1, test_out_dir='vis')
            hook.after_test_iter(runner, 1, self.data_batch, [self.outputs[0]])
            assert osp.exists(osp.join(tmp_dir, 'timestamp', 'vis',
                                       'color.jpg'))

    def test_after_test_iter_single_image_none(self):
        with TemporaryDirectory() as tmp_dir:
            runner = Mock()
            runner.iter = 3
            runner.work_dir = tmp_dir
            runner.timestamp = 'timestamp'

            pure_img = np.full((32, 48, 3), 127, dtype=np.uint8)
            output = self.outputs[0]
            output.set_metainfo({'enhanced_img_metric_size': pure_img})

            hook = SegVisualizationHook(
                draw=True,
                interval=1,
                test_out_dir='vis',
                single_image_source='enhanced_img_metric_size',
                single_image_bbox_type='none')
            hook.after_test_iter(runner, 1, self.data_batch, [output])

            out_file = osp.join(tmp_dir, 'timestamp', 'vis', 'color.jpg')
            saved_img = mmcv.imread(out_file)
            assert saved_img.shape[:2] == pure_img.shape[:2]

    def test_raw_hook_single_image_none_keeps_pure_image(self):
        if SegRAWVisualizationHook is None:
            self.skipTest('SegRAWVisualizationHook is unavailable')

        with TemporaryDirectory() as tmp_dir:
            runner = Mock()
            runner.work_dir = tmp_dir
            runner.timestamp = 'timestamp'

            pure_img = np.full((32, 48, 3), 127, dtype=np.uint8)
            output = SegDataSample()
            output.set_metainfo({
                'img_path': 'pure.png',
                'enhanced_img_metric_size': pure_img,
            })
            output.pred_sem_seg = PixelData(
                data=torch.ones((1, 32, 48), dtype=torch.long))

            hook = SegRAWVisualizationHook(
                draw=True,
                interval=1,
                test_out_dir='vis',
                single_image_source='enhanced_img_metric_size',
                single_image_bbox_type='none',
                num_classes=2)
            hook.after_test_iter(runner, 1, self.data_batch, [output])

            out_file = osp.join(tmp_dir, 'timestamp', 'vis', 'pure.png')
            saved_img = mmcv.imread(out_file)
            assert saved_img.shape[:2] == pure_img.shape[:2]
            assert np.all(saved_img == 127)
