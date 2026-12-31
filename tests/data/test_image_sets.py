import random
from graphlib import CycleError
from pathlib import Path

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from jaxtyping import Float32
from omegaconf import OmegaConf

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from external.PLB.regression.src.plbregression import noise
from src.data.datasets.experimental import ExperimentalMetadata
from src.evaluation.image_sets import derivation_order, derive_image_set, sample_tem_records
from src.evaluation.translation import TranslationModel, Translator
from src.integrations.plb.perturbations import gaussian_blur, gaussian_noise, microscopic_noise
from src.schema import register_configs
from src.schema.image_sets import DerivedImageSetConfig, ImageSetsConfig
from src.schema.translators import Direction
from src.utils.typecheck import runtime_check


@pytest.fixture
def calibration() -> ImageSetsConfig:
    register_configs()
    directory = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(config_dir=str(directory)):
        cfg = compose(config_name="evaluate")
        settings = OmegaConf.to_object(cfg.image_sets)
    assert isinstance(settings, ImageSetsConfig)
    return settings


def test_tem_group_sampling() -> None:
    records = [
        ExperimentalMetadata(
            filename=f"{i}.jpg", raw_png=f"{i // 3}.png", width=4, height=4, resolution_px_nm=1.0
        )
        for i in range(18)
    ]
    state = random.getstate()
    selected = sample_tem_records(records, sample_counts={"real": 7, "reference": 6}, seed=12)
    assert selected == sample_tem_records(
        records[::-1], sample_counts={"reference": 6, "real": 7}, seed=12
    )
    assert selected != sample_tem_records(
        records, sample_counts={"real": 7, "reference": 6}, seed=13
    )
    assert random.getstate() == state
    assert len(selected["real"]) == 7 and len(selected["reference"]) == 6
    assert {r.raw_png for r in selected["real"]}.isdisjoint(
        r.raw_png for r in selected["reference"]
    )

    with pytest.raises(ValueError, match="Insufficient"):
        sample_tem_records(records[:3], sample_counts={"real": 1, "reference": 1}, seed=12)


def test_validate_dependencies(calibration: ImageSetsConfig) -> None:
    calibration.derived["real_blurred"].source = "real_noisy"
    order = derivation_order(calibration)
    assert set(order) == set(calibration.derived)
    assert order.index("real_noisy") < order.index("real_blurred")

    calibration.derived["real_noisy"].source = "real_blurred"
    with pytest.raises(CycleError):
        derivation_order(calibration)

    calibration.derived["real_noisy"].source = "typo"
    with pytest.raises(ValueError, match="typo"):
        derivation_order(calibration)

    calibration.derived["real"] = calibration.derived["real_noisy"]
    with pytest.raises(ValueError, match="Duplicate"):
        derivation_order(calibration)


def test_noise_sweep_and_provenance(calibration: ImageSetsConfig) -> None:
    images = torch.full((2, 1, 16, 16), 0.5)
    ids = ("a", "b")
    parent = ImageSet(images=images, sample_ids=ids, source_ids=ids, group_ids=("m", "m"))
    spec = calibration.derived["real_noisy"]
    state = torch.random.get_rng_state()
    noisy = derive_image_set(parent, name="noisy", spec=spec, seed=7)
    weaker = derive_image_set(
        parent,
        name="weaker",
        seed=7,
        spec=DerivedImageSetConfig(
            source=spec.source,
            transforms=[{"type": "gaussian_noise", "sigma": 0.025}],
        ),
    )
    torch.testing.assert_close(noisy.images - images, 2 * (weaker.images - images))
    assert torch.equal(state, torch.random.get_rng_state())
    assert (images == 0.5).all()

    blurred = derive_image_set(noisy, name="blur", spec=calibration.derived["real_blurred"], seed=7)
    assert blurred.images.std() < noisy.images.std()
    assert blurred.source_ids == parent.source_ids and blurred.group_ids == parent.group_ids
    assert blurred.sample_ids != noisy.sample_ids


@pytest.mark.parametrize("sigma", [-1.0, float("nan"), float("inf")])
def test_bad_noise_level(sigma: float) -> None:
    with pytest.raises(ValueError, match="sigma"):
        _ = DerivedImageSetConfig(
            source="real", transforms=[{"type": "gaussian_noise", "sigma": sigma}]
        ).steps


def test_perturbations_match_plb() -> None:
    pixels = np.arange(256, dtype=np.uint8).reshape(2, 8, 16)
    images = torch.from_numpy(pixels).unsqueeze(1).float() / 255

    blurred = noise.gaussian_blur(pixels, kernel_size=1.5)
    torch.testing.assert_close(
        gaussian_blur(images, sigma_px=1.5), torch.from_numpy(blurred).unsqueeze(1).float() / 255
    )

    noisy = noise.gaussian_noise(pixels, magnitude=50.0, rng=np.random.default_rng(42))
    torch.testing.assert_close(
        gaussian_noise(images, sigma=50 / (6 * 255), seed=42),
        torch.from_numpy(noisy).unsqueeze(1).float().clamp(0, 255) / 255,
    )

    simulated = noise.add_microscopic_noise(pixels, strength=0.5, rng=np.random.default_rng(42))
    assert torch.equal(
        microscopic_noise(images, strength=0.5, seed=42),
        torch.from_numpy(simulated).unsqueeze(1).float() / 255,
    )


def test_microscopic_noise_is_reproducible(calibration: ImageSetsConfig) -> None:
    images = torch.full((1, 1, 16, 16), 0.5)
    ids = ("projection",)
    parent = ImageSet(images=images, sample_ids=ids, source_ids=ids, group_ids=ids)
    spec = calibration.derived["synthetic_microscopic"]

    first = derive_image_set(parent, name="first", spec=spec, seed=7)
    repeat = derive_image_set(parent, name="repeat", spec=spec, seed=7)
    another = derive_image_set(parent, name="another", spec=spec, seed=8)

    assert torch.equal(first.images, repeat.images)
    assert not torch.equal(first.images, another.images)
    assert torch.equal(microscopic_noise(images, strength=0.0, seed=7), images)
    assert (images == 0.5).all()


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("nan")])
def test_bad_microscopic_strength(strength: float) -> None:
    with pytest.raises(ValueError, match="strength"):
        _ = DerivedImageSetConfig(
            source="real", transforms=[{"type": "microscopic_noise", "strength": strength}]
        ).steps


def test_reject_mixed_perturbation_parameters() -> None:
    with pytest.raises(ValueError, match="strength"):
        _ = DerivedImageSetConfig(
            source="real", transforms=[{"type": "gaussian_noise", "sigma": 0.1, "strength": 0.5}]
        ).steps


class Inverter(TranslationModel):
    directions: frozenset[Direction] = frozenset({"forward"})

    @runtime_check
    def translate_batch(
        self,
        images: Float32[torch.Tensor, "n 1 h w"],
        *,
        direction: Direction,
        rng: torch.Generator,
    ) -> Float32[torch.Tensor, "n 1 h w"]:
        assert direction == "forward"
        return 1 - images


def test_translation_pipeline(calibration: ImageSetsConfig) -> None:
    config = OmegaConf.create("""
    source: synthetic
    transforms:
      - type: gaussian_noise
        sigma: 0.05
      - type: translate
        translator: inverter
        direction: forward
        num_samples_per_input: 3
      - type: gaussian_blur
        sigma_px: 1.0
    """)
    spec = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DerivedImageSetConfig), config))
    assert isinstance(spec, DerivedImageSetConfig)
    calibration.derived["generated"] = spec
    models = {"inverter": Translator(model=Inverter(), batch_size=2, device="cpu")}
    assert "generated" in derivation_order(calibration, translators=models)

    images = torch.linspace(0, 1, 128).reshape(2, 1, 8, 8)
    ids = ("a", "b")
    parent = ImageSet(images=images, sample_ids=ids, source_ids=ids, group_ids=("m", "n"))
    result = derive_image_set(parent, name="generated", spec=spec, seed=7, translators=models)
    noisy = derive_image_set(
        parent,
        name="noise",
        seed=7,
        spec=DerivedImageSetConfig(source=spec.source, transforms=spec.transforms[:1]),
    )
    expected = gaussian_blur(1 - noisy.images, sigma_px=1.0)

    torch.testing.assert_close(result.images, expected.repeat_interleave(3, dim=0))
    assert result.source_ids == ("a", "a", "a", "b", "b", "b")
    assert result.group_ids == ("m", "m", "m", "n", "n", "n")
    assert len(set(result.sample_ids)) == 6


def test_translation_validation(calibration: ImageSetsConfig) -> None:
    calibration.derived["generated"] = DerivedImageSetConfig(
        source="synthetic",
        transforms=[{"type": "translate", "translator": "inverter", "direction": "reverse"}],
    )
    with pytest.raises(ValueError, match="Unknown translator"):
        derivation_order(calibration)
    with pytest.raises(ValueError, match="does not support reverse"):
        derivation_order(
            calibration,
            translators={"inverter": Translator(model=Inverter(), batch_size=2, device="cpu")},
        )


def test_multiply_matches_plb_and_tracks_dependencies(calibration: ImageSetsConfig) -> None:
    from external.PLB.uvcgan.metrics.benchmark_data import ProductDataset

    spec = DerivedImageSetConfig(
        source="synthetic", transforms=[{"type": "multiply", "other": "real_noisy"}]
    )
    calibration.derived["product"] = spec
    order = derivation_order(calibration)
    assert order.index("real_noisy") < order.index("product")

    def batch(name: str, values: list[float]) -> ImageSet:
        ids = tuple(f"{name}-{index}" for index in range(len(values)))
        return ImageSet(
            images=torch.tensor(values).reshape(-1, 1, 1, 1),
            sample_ids=ids,
            source_ids=ids,
            group_ids=ids,
        )

    parent = batch("synthetic", [0.2, 0.8])
    other = batch("real_noisy", [0.75, 0.5])
    result = derive_image_set(
        parent, name="product", spec=spec, image_sets={"real_noisy": other}, seed=42
    )
    expected = ProductDataset(
        synthetic=parent.images,
        backgrounds=other.images,
        synthetic_indices=[0, 1],
        background_indices=[0, 1],
    )
    assert torch.equal(result.images, torch.stack([expected[0], expected[1]]))
    assert result.source_ids == parent.source_ids

    with pytest.raises(ValueError, match="matching batch shapes"):
        derive_image_set(
            parent, name="product", spec=spec, image_sets={"real_noisy": batch("x", [0.5])}, seed=42
        )
    spec.transforms[0]["other"] = "product"
    with pytest.raises(CycleError):
        derivation_order(calibration)
    spec.transforms[0]["other"] = "missing"
    with pytest.raises(ValueError, match="Unknown multiplier"):
        derivation_order(calibration)


class StochasticTranslator(TranslationModel):
    directions: frozenset[Direction] = frozenset({"forward"})

    @runtime_check
    def translate_batch(
        self,
        images: Float32[torch.Tensor, "n 1 h w"],
        *,
        direction: Direction,
        rng: torch.Generator,
    ) -> Float32[torch.Tensor, "n 1 h w"]:
        assert not self.training and torch.is_inference_mode_enabled()
        noise = torch.rand(images.shape, generator=rng, device=images.device)
        return (images + noise) / 2


def test_stochastic_draws_share_one_reproducible_stream() -> None:
    model = Translator(model=StochasticTranslator(), batch_size=2, device="cpu")
    spec = DerivedImageSetConfig(
        source="synthetic",
        transforms=[
            dict(
                type="translate", translator="sampler", direction="forward", num_samples_per_input=3
            )
        ],
    )
    ids = ("a", "b")
    parent = ImageSet(images=torch.zeros(2, 1, 4, 4), sample_ids=ids, source_ids=ids, group_ids=ids)

    def draw(seed: int) -> ImageSet:
        return derive_image_set(
            parent, name="translated", spec=spec, seed=seed, translators={"sampler": model}
        )

    state = torch.get_rng_state()
    result = draw(42)
    assert result.source_ids == ("a", "a", "a", "b", "b", "b")
    assert len(torch.unique(result.images, dim=0)) == 6
    assert torch.equal(result.images, draw(42).images)
    assert not torch.equal(result.images, draw(43).images)
    assert torch.equal(state, torch.get_rng_state())
