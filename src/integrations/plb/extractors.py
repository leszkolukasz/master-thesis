"""PLB encoders for batches of grayscale images in [0, 1]."""

from collections.abc import Sequence
from pathlib import Path

import torch
from loguru import logger

from external.PLB.evaluation.src.plbevaluation.extractors import (
    CEMResNet50FeatureExtractor,
    DinoFeatureExtractor,
    EMDinoFeatureExtractor,
)
from src.utils.files import file_sha256

CEM_FILENAME = "cem1.5m_swav_resnet50_200ep_balanced.pth.tar"
CEM_URL = f"https://zenodo.org/records/6453160/files/{CEM_FILENAME}?download=1"
CEM_SHA256 = "645f989eddfc5ca9d1bc575903a406f42bd9fd04ccce46cfe7fa0869a9cd8610"


EM_DINO_FILENAME = "backbone_emdino_v1.pt"
EM_DINO_URL = (
    "https://drive.usercontent.google.com/download"
    "?id=1PMfzHsE-7IVmS6gm1cAKsQW5yvXwIK5z&export=download&confirm=t"
)
EM_DINO_SHA256 = "a3ceefa01f289aebabdb4fce08ae4ee36fea9c019a6fa4fa7008aeb3a24eb68d"


def _cached_checkpoint(filename: str, *, url: str, sha256: str) -> Path:
    checkpoint = Path(torch.hub.get_dir()) / "checkpoints" / filename

    # PLB loads the full checkpoint with pickle. Verify cached files before loading too.
    if checkpoint.is_file() and file_sha256(checkpoint) == sha256:
        return checkpoint

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading weights to {}", checkpoint)
    torch.hub.download_url_to_file(url, str(checkpoint), hash_prefix=sha256, progress=False)
    return checkpoint


def dino(
    *,
    model_name: str,
    image_size: int = 224,
    normalize_features: bool = True,
) -> DinoFeatureExtractor:
    """Load DINOv2 or DINOv3 to extract features from grayscale images using PLB preprocessing."""
    return DinoFeatureExtractor(
        model_name=model_name,
        image_size=image_size,
        normalize_features=normalize_features,
    )


def cem_resnet50(
    checkpoint_path: Path | None = None,
    *,
    image_size: int = 224,
    normalize_features: bool = True,
    mean: Sequence[float] | None = None,
    std: Sequence[float] | None = None,
) -> CEMResNet50FeatureExtractor:
    """Load CEM1.5M weights from the Torch Hub cache, downloading them on first use.

    Pass a trusted local checkpoint to skip the cache and download.
    """
    if checkpoint_path is None:
        checkpoint_path = _cached_checkpoint(CEM_FILENAME, url=CEM_URL, sha256=CEM_SHA256)

    return CEMResNet50FeatureExtractor(
        checkpoint_path=str(checkpoint_path),
        mean=mean,
        std=std,
        image_size=image_size,
        normalize_features=normalize_features,
    )


def em_dino(
    checkpoint_path: Path | None = None,
    *,
    image_size: int = 224,
    normalize_features: bool = True,
) -> EMDinoFeatureExtractor:
    """Load EM-DINO from a local checkpoint or download it into the Torch Hub cache."""
    if checkpoint_path is None:
        checkpoint_path = _cached_checkpoint(
            EM_DINO_FILENAME, url=EM_DINO_URL, sha256=EM_DINO_SHA256
        )

    return EMDinoFeatureExtractor(
        checkpoint_path=checkpoint_path,
        image_size=image_size,
        normalize_features=normalize_features,
    )
