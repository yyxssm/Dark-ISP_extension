import os

import torch


def import_npu_support() -> bool:
    """Import torch_npu when the current run explicitly targets NPU."""
    device_type = os.getenv('DEVICE_TYPE', '').strip().lower()
    if device_type != 'npu':
        return False

    try:
        import torch_npu  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            'DEVICE_TYPE=npu but torch_npu is not installed or unavailable '
            'in the current environment.'
        ) from exc
    return True


def get_current_device_type() -> str:
    device_type = os.getenv('DEVICE_TYPE', '').strip().lower()
    if device_type in {'cpu', 'cuda', 'npu'}:
        return device_type

    if torch.cuda.is_available():
        return 'cuda'

    torch_npu_mod = getattr(torch, 'npu', None)
    if torch_npu_mod is not None and callable(getattr(torch_npu_mod, 'is_available', None)):
        if torch_npu_mod.is_available():
            return 'npu'

    return 'cpu'


def get_default_device() -> torch.device:
    return torch.device(get_current_device_type())


def get_module_device(module: torch.nn.Module) -> torch.device:
    for parameter in module.parameters():
        return parameter.device
    for buffer in module.buffers():
        return buffer.device
    return get_default_device()
