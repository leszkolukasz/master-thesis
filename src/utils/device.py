import torch


def resolve_device(device: str) -> str:
    """Select CUDA when available for auto, preserving explicit device names."""
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device
