"""Exercise the PLB integration offline with deterministic random weights."""

import os
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import pytest
import timm
import torch
from torch import nn
from torchvision.models import resnet50

from external.PLB.evaluation.src.plbevaluation.extractors import FeatureCache
from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.environ.get("PLB_PARITY") not in {"fixture", "real"}, reason="Run just test-plb"
    ),
]


@pytest.fixture
def images() -> Iterator[torch.Tensor]:
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            yield torch.rand(2, 1, 96, 96)
    finally:
        torch.set_num_threads(threads)


def check_cached_embeddings(images: torch.Tensor, encoder: nn.Module) -> None:
    ids = tuple(str(i) for i in range(len(images)))
    samples = ImageSet(images=images, sample_ids=ids, source_ids=ids, group_ids=ids)
    cache = FeatureCache(
        fixed_sets={"real": samples}, extractors={"encoder": encoder}, batch_size=1, device="cpu"
    )
    with cache.evaluation() as features:
        torch.testing.assert_close(features.get("real", "encoder"), encoder(images))


@pytest.mark.parametrize(
    "model_name", ["vit_small_patch14_dinov2.lvd142m", "vit_small_patch16_dinov3.lvd1689m"]
)
def test_dino(images: torch.Tensor, model_name: str) -> None:
    from src.integrations.plb.extractors import dino

    create_model = timm.create_model

    def offline_model(
        model_name: str,
        *,
        pretrained: bool,
        num_classes: int,
        img_size: int,
        global_pool: str,
    ) -> nn.Module:
        assert pretrained
        torch.manual_seed(42)
        return create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
            img_size=img_size,
            global_pool=global_pool,
        )

    with patch.object(timm, "create_model", side_effect=offline_model):
        encoder = dino(model_name=model_name)
        assert encoder.model.global_pool == "token"

    check_cached_embeddings(images, encoder)
    actual = encoder(images)

    assert actual.shape == (2, 384)
    torch.testing.assert_close(actual.norm(dim=1), torch.ones(len(images)))


def test_cem_resnet50(images: torch.Tensor, tmp_path: Path) -> None:
    from src.integrations.plb.extractors import cem_resnet50

    backbone = resnet50(weights=None)
    backbone.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
    checkpoint = tmp_path / "cem.pt"
    torch.save(
        {
            "state_dict": {
                f"module.encoder_q.{key}": value for key, value in backbone.state_dict().items()
            },
            "norms": {"mean": 0.57571, "std": 0.12765},
        },
        checkpoint,
    )

    encoder = cem_resnet50(checkpoint_path=checkpoint)
    check_cached_embeddings(images, encoder)
    actual = encoder(images)
    assert actual.shape == (2, 2048)
    torch.testing.assert_close(actual.norm(dim=1), torch.ones(len(images)))
