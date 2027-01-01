import random
from graphlib import CycleError

import numpy as np
import pytest
import torch
from jaxtyping import Float32
from omegaconf import OmegaConf

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from external.PLB.regression.src.plbregression import noise
from src.data.datasets.experimental import ExperimentalMetadata
from src.evaluation.image_sets import ImageSetPlan, ImageSetProvider, derive_image_set
from src.evaluation.runner import TranslationRunner
from src.evaluation.sampling import EvaluationInputs, sample_tem_records
from src.integrations.plb.perturbations import gaussian_blur, gaussian_noise, microscopic_noise
from src.nn.translation import TranslationModel
from src.schema.image_sets import DerivedImageSetConfig, ImageSetsConfig
from src.schema.models import Direction
from src.schema.training import PreviewConfig
from src.utils.typecheck import runtime_check
from tests.test_evaluate import evaluate_config


@pytest.fixture
def calibration() -> ImageSetsConfig:
    return evaluate_config().evaluation.image_sets


def plan_order(config: ImageSetsConfig, *, runner: TranslationRunner | None = None) -> list[str]:
    plan = ImageSetPlan.build(config, comparison_set_names=set(config.derived), runner=runner)
    return list(plan.metric_derivations)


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
    order = plan_order(calibration)
    assert set(order) == set(calibration.derived)
    assert order.index("real_noisy") < order.index("real_blurred")

    calibration.derived["real_noisy"].source = "real_blurred"
    with pytest.raises(CycleError):
        plan_order(calibration)

    calibration.derived["real_noisy"].source = "typo"
    with pytest.raises(ValueError, match="typo"):
        plan_order(calibration)


def test_reject_duplicate_sampled_and_derived_names(calibration: ImageSetsConfig) -> None:
    calibration.derived["real"] = calibration.derived["real_noisy"]
    with pytest.raises(ValueError, match="Duplicate"):
        plan_order(calibration)


def test_noise_sweep_and_provenance(calibration: ImageSetsConfig) -> None:
    images = torch.full((2, 1, 16, 16), 0.5)
    ids = ("a", "b")
    parent = ImageSet(images=images, sample_ids=ids, source_ids=ids, group_ids=("m", "m"))
    spec = calibration.derived["real_noisy"]
    state = torch.random.get_rng_state()
    noisy = derive_image_set(parent, name="noisy", spec=spec.resolve(), seed=7)
    weaker = derive_image_set(
        parent,
        name="weaker",
        seed=7,
        spec=DerivedImageSetConfig(
            source=spec.source,
            transforms=[{"type": "gaussian_noise", "sigma": 0.025}],
        ).resolve(),
    )
    torch.testing.assert_close(noisy.images - images, 2 * (weaker.images - images))
    assert torch.equal(state, torch.random.get_rng_state())
    assert (images == 0.5).all()

    blurred = derive_image_set(
        noisy, name="blur", spec=calibration.derived["real_blurred"].resolve(), seed=7
    )
    assert blurred.images.std() < noisy.images.std()
    assert blurred.source_ids == parent.source_ids and blurred.group_ids == parent.group_ids
    assert blurred.sample_ids != noisy.sample_ids


@pytest.mark.parametrize("sigma", [-1.0, float("nan"), float("inf")])
def test_bad_noise_level(sigma: float) -> None:
    with pytest.raises(ValueError, match="sigma"):
        _ = DerivedImageSetConfig(
            source="real", transforms=[{"type": "gaussian_noise", "sigma": sigma}]
        ).resolve()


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

    first = derive_image_set(parent, name="first", spec=spec.resolve(), seed=7)
    repeat = derive_image_set(parent, name="repeat", spec=spec.resolve(), seed=7)
    another = derive_image_set(parent, name="another", spec=spec.resolve(), seed=8)

    assert torch.equal(first.images, repeat.images)
    assert not torch.equal(first.images, another.images)
    assert torch.equal(microscopic_noise(images, strength=0.0, seed=7), images)
    assert (images == 0.5).all()


@pytest.mark.parametrize("strength", [-0.1, 1.1, float("nan")])
def test_bad_microscopic_strength(strength: float) -> None:
    with pytest.raises(ValueError, match="strength"):
        _ = DerivedImageSetConfig(
            source="real", transforms=[{"type": "microscopic_noise", "strength": strength}]
        ).resolve()


def test_reject_mixed_perturbation_parameters() -> None:
    with pytest.raises(ValueError, match="strength"):
        _ = DerivedImageSetConfig(
            source="real", transforms=[{"type": "gaussian_noise", "sigma": 0.1, "strength": 0.5}]
        ).resolve()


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
        direction: forward
        num_samples_per_input: 3
      - type: gaussian_blur
        sigma_px: 1.0
    """)
    spec = OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DerivedImageSetConfig), config))
    assert isinstance(spec, DerivedImageSetConfig)
    calibration.derived["generated"] = spec
    runner = TranslationRunner(model=Inverter(), batch_size=2, device="cpu")
    assert "generated" in plan_order(calibration, runner=runner)

    images = torch.linspace(0, 1, 128).reshape(2, 1, 8, 8)
    ids = ("a", "b")
    parent = ImageSet(images=images, sample_ids=ids, source_ids=ids, group_ids=("m", "n"))
    result = derive_image_set(parent, name="generated", spec=spec.resolve(), seed=7, runner=runner)
    noisy = derive_image_set(
        parent,
        name="noise",
        seed=7,
        spec=DerivedImageSetConfig(source=spec.source, transforms=spec.transforms[:1]).resolve(),
    )
    expected = gaussian_blur(1 - noisy.images, sigma_px=1.0)

    torch.testing.assert_close(result.images, expected.repeat_interleave(3, dim=0))
    assert result.source_ids == ("a", "a", "a", "b", "b", "b")
    assert result.group_ids == ("m", "m", "m", "n", "n", "n")
    assert len(set(result.sample_ids)) == 6


def test_translation_validation(calibration: ImageSetsConfig) -> None:
    calibration.derived["generated"] = DerivedImageSetConfig(
        source="synthetic",
        transforms=[{"type": "translate", "direction": "reverse"}],
    )
    with pytest.raises(ValueError, match="Missing translation model"):
        plan_order(calibration)
    with pytest.raises(ValueError, match="does not support reverse"):
        plan_order(
            calibration,
            runner=TranslationRunner(model=Inverter(), batch_size=2, device="cpu"),
        )


def test_multiply_matches_plb_and_tracks_dependencies(calibration: ImageSetsConfig) -> None:
    from external.PLB.uvcgan.metrics.benchmark_data import ProductDataset

    spec = DerivedImageSetConfig(
        source="synthetic", transforms=[{"type": "multiply", "other": "real_noisy"}]
    )
    calibration.derived["product"] = spec
    order = plan_order(calibration)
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
        parent, name="product", spec=spec.resolve(), image_sets={"real_noisy": other}, seed=42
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
            parent,
            name="product",
            spec=spec.resolve(),
            image_sets={"real_noisy": batch("x", [0.5])},
            seed=42,
        )
    spec.transforms[0]["other"] = "product"
    with pytest.raises(CycleError):
        plan_order(calibration)
    spec.transforms[0]["other"] = "missing"
    with pytest.raises(ValueError, match="Unknown multiplier"):
        plan_order(calibration)


class StochasticTranslationModel(TranslationModel):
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
    runner = TranslationRunner(model=StochasticTranslationModel(), batch_size=2, device="cpu")
    spec = DerivedImageSetConfig(
        source="synthetic",
        transforms=[dict(type="translate", direction="forward", num_samples_per_input=3)],
    )
    ids = ("a", "b")
    parent = ImageSet(images=torch.zeros(2, 1, 4, 4), sample_ids=ids, source_ids=ids, group_ids=ids)

    def draw(seed: int) -> ImageSet:
        return derive_image_set(
            parent, name="translated", spec=spec.resolve(), seed=seed, runner=runner
        )

    state = torch.get_rng_state()
    result = draw(42)
    assert result.source_ids == ("a", "a", "a", "b", "b", "b")
    assert len(torch.unique(result.images, dim=0)) == 6
    assert torch.equal(result.images, draw(42).images)
    assert not torch.equal(result.images, draw(43).images)
    assert torch.equal(state, torch.get_rng_state())


def test_plan_samples_metrics_first_regardless_of_yaml_order(calibration: ImageSetsConfig) -> None:
    preview = PreviewConfig(every_n_epochs=1, num_samples=1, grids={"tem": ["real_noisy"]})
    comparison_set_names = {"synthetic", "real_reference"}
    calibration.sampled["real"].num_samples = 5
    plan = ImageSetPlan.build(
        calibration, comparison_set_names=comparison_set_names, preview=preview
    )

    calibration.sampled = dict(reversed(calibration.sampled.items()))
    reversed_plan = ImageSetPlan.build(
        calibration, comparison_set_names=comparison_set_names, preview=preview
    )

    assert list(plan.sets_to_sample) == list(reversed_plan.sets_to_sample)
    assert list(plan.sets_to_sample) == ["real_reference", "synthetic", "real"]
    assert plan.sets_to_sample["real"].num_samples == 1
    assert calibration.sampled["real"].num_samples == 5
    assert list(plan.preview_only_derivations) == ["real_noisy"]


def test_preview_reuses_translation_until_evaluation_ends(calibration: ImageSetsConfig) -> None:
    calibration.derived["generated"] = DerivedImageSetConfig(
        source="real_noisy", transforms=[{"type": "translate", "direction": "forward"}]
    )
    calibration.derived["extra"] = DerivedImageSetConfig(
        source="generated", transforms=[{"type": "multiply", "other": "real_noisy"}]
    )
    preview = PreviewConfig(every_n_epochs=1, num_samples=1, grids={"grid": ["generated", "extra"]})
    runner = TranslationRunner(model=Inverter(), batch_size=2, device="cpu")
    plan = ImageSetPlan.build(
        calibration, comparison_set_names={"generated"}, preview=preview, runner=runner
    )
    ids = ("a", "b")
    real = ImageSet(
        images=torch.full((2, 1, 8, 8), 0.5), sample_ids=ids, source_ids=ids, group_ids=ids
    )
    provider = ImageSetProvider(
        plan=plan,
        inputs=EvaluationInputs(image_sets={"real": real}, parameters_by_source={}),
        seed=7,
        runner=runner,
    )
    assert plan.preview_input_names == {"generated", "real_noisy"}
    noisy = provider.fixed_sets["real_noisy"]
    evaluated = provider.generate_metric_sets()
    generated = evaluated["generated"]
    rows = provider.preview_rows(evaluated)

    assert set(rows) == {"generated", "extra"}
    assert rows["generated"] is generated
    assert len(generated.images) == 2
    assert rows["extra"].source_ids == ("a",)
    torch.testing.assert_close(rows["extra"].images, generated.images[:1] * noisy.images[:1])

    assert set(provider.fixed_sets) == {"real", "real_noisy"}
    assert provider.fixed_sets["real_noisy"] is noisy
    assert provider.generate_metric_sets()["generated"] is not generated


def test_preview_only_keeps_all_draws_between_steps(calibration: ImageSetsConfig) -> None:
    calibration.derived["variants"] = DerivedImageSetConfig(
        source="real_noisy",
        transforms=[{"type": "translate", "direction": "forward", "num_samples_per_input": 3}],
    )
    calibration.derived["round_trip"] = DerivedImageSetConfig(
        source="variants", transforms=[{"type": "translate", "direction": "forward"}]
    )
    preview = PreviewConfig(every_n_epochs=1, num_samples=1, grids={"grid": ["round_trip"]})
    runner = TranslationRunner(model=Inverter(), batch_size=2, device="cpu")
    plan = ImageSetPlan.build(
        calibration, comparison_set_names=set(), preview=preview, runner=runner
    )
    ids = ("a",)
    real = ImageSet(
        images=torch.full((1, 1, 8, 8), 0.5), sample_ids=ids, source_ids=ids, group_ids=ids
    )
    provider = ImageSetProvider(
        plan=plan,
        inputs=EvaluationInputs(image_sets={"real": real}, parameters_by_source={}),
        seed=7,
        runner=runner,
    )

    assert set(provider.fixed_sets) == {"real"}
    assert plan.preview_input_names == {"real"}
    first = provider.preview_rows()
    noisy = provider.fixed_sets["real_noisy"]
    second = provider.preview_rows()

    assert provider.fixed_sets["real_noisy"] is noisy
    assert first["round_trip"] is not second["round_trip"]
    assert first["round_trip"].source_ids == ("a", "a", "a")
    torch.testing.assert_close(
        second["round_trip"].images, noisy.images.repeat_interleave(3, dim=0)
    )
