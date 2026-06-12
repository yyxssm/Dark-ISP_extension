from typing import Any, Dict, List, Optional

import torch

from mmseg.registry import MODELS
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmseg.utils import stack_batch


@MODELS.register_module()
class LISSegDataPreProcessor(SegDataPreProcessor):
    """SegDataPreProcessor that also batches a noisy RGB branch for DSL."""

    def _preprocess_images(self, images: List[torch.Tensor]) -> List[torch.Tensor]:
        if self.channel_conversion and images[0].size(0) == 3:
            images = [img[[2, 1, 0], ...] for img in images]
        images = [img.float() for img in images]
        if self._enable_normalize:
            images = [(img - self.mean) / self.std for img in images]
        return images

    def forward(self, data: dict, training: bool = False) -> Dict[str, Any]:
        data = self.cast_data(data)
        inputs = self._preprocess_images(data['inputs'])
        noisy_inputs = data.get('noisy_inputs', None)
        if noisy_inputs is not None:
            noisy_inputs = self._preprocess_images(noisy_inputs)
        data_samples = data.get('data_samples', None)

        if training:
            assert data_samples is not None, '`data_samples` must be defined.'
            inputs, data_samples = stack_batch(
                inputs=inputs,
                data_samples=data_samples,
                size=self.size,
                size_divisor=self.size_divisor,
                pad_val=self.pad_val,
                seg_pad_val=self.seg_pad_val)
            if noisy_inputs is not None:
                noisy_inputs, _ = stack_batch(
                    inputs=noisy_inputs,
                    data_samples=None,
                    size=self.size,
                    size_divisor=self.size_divisor,
                    pad_val=self.pad_val,
                    seg_pad_val=self.seg_pad_val)
        else:
            img_size = inputs[0].shape[1:]
            assert all(inp.shape[1:] == img_size for inp in inputs), \
                'The image size in a batch should be the same.'
            if self.test_cfg:
                inputs, padded_samples = stack_batch(
                    inputs=inputs,
                    size=self.test_cfg.get('size', None),
                    size_divisor=self.test_cfg.get('size_divisor', None),
                    pad_val=self.pad_val,
                    seg_pad_val=self.seg_pad_val)
                for data_sample, pad_info in zip(data_samples, padded_samples):
                    data_sample.set_metainfo({**pad_info})
                if noisy_inputs is not None:
                    noisy_inputs, _ = stack_batch(
                        inputs=noisy_inputs,
                        data_samples=None,
                        size=self.test_cfg.get('size', None),
                        size_divisor=self.test_cfg.get('size_divisor', None),
                        pad_val=self.pad_val,
                        seg_pad_val=self.seg_pad_val)
            else:
                inputs = torch.stack(inputs, dim=0)
                if noisy_inputs is not None:
                    noisy_inputs = torch.stack(noisy_inputs, dim=0)

        output = dict(inputs=inputs, data_samples=data_samples)
        if noisy_inputs is not None:
            output['noisy_inputs'] = noisy_inputs
        return output
