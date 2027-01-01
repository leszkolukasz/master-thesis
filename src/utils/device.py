import torch


def resolve_device(device: str) -> str:
    """Choose the compute device. In auto mode, prefer CUDA when available."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
