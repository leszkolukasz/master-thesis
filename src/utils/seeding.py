"""Make random draws reproducible across experiments and resumed training runs."""

import hashlib
import json
import random
from collections.abc import Generator
from contextlib import contextmanager
from typing import TypedDict

import numpy as np
import torch


def derive_seed(seed: int, *keys: str | int) -> int:
    """Create a repeatable seed for a specific operation, independent of call order.

    Changing the names or order of keys changes the random draws for the same seed.
    """
    encoded = json.dumps([seed, *keys], separators=(",", ":")).encode()
    return int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big")


@contextmanager
def seeded(seed: int) -> Generator[None]:
    """Seed Python, NumPy and PyTorch for this block, then restore their previous states."""
    state = capture_rng_state()
    try:
        random.seed(seed)
        np.random.seed(seed % 2**32)
        torch.manual_seed(seed)
        yield
    finally:
        restore_rng_state(state)


class RNGState(TypedDict):
    python: tuple[int, tuple[int, ...], float | None]
    numpy: tuple[str, list[int], int, int, float]
    torch_cpu: torch.Tensor
    cuda: list[torch.Tensor]


def capture_rng_state() -> RNGState:
    """Save the current Python, NumPy and PyTorch random states for a checkpoint."""
    name, keys, position, has_gaussian, cached = np.random.get_state()
    return RNGState(
        python=random.getstate(),
        numpy=(name, keys.tolist(), position, has_gaussian, cached),
        torch_cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng_state(state: RNGState) -> None:
    """Continue Python, NumPy and PyTorch random sequences from a saved state."""
    random.setstate(state["python"])
    name, keys, position, has_gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gaussian, cached))
    torch.set_rng_state(state["torch_cpu"].cpu())
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
