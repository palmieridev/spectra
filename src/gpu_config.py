"""PyTorch device selection and reporting."""

import os

import torch


def configure_gpu(device: str = "auto") -> torch.device:
    """Select CUDA when available, or honor an explicitly requested device."""
    available = torch.cuda.is_available()
    if device == "cuda" and not available:
        raise RuntimeError("CUDA was requested but PyTorch cannot access a CUDA device.")
    if device == "auto":
        device = "cuda" if available else "cpu"
    return torch.device(device)


def get_device_info() -> dict[str, int | str | list[str] | None]:
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return {
        "gpus": count,
        "cpus": os.cpu_count(),
        "gpu_devices": [torch.cuda.get_device_name(index) for index in range(count)],
        "pytorch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
    }
