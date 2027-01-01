"""Sample evaluation images and create new image sets by transforming them."""

import random
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from graphlib import TopologicalSorter
from itertools import islice
from pathlib import Path
from typing import Literal

import torch

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from external.PLB.uvcgan.metrics.benchmark_data import shuffled_indices
from src.data.datasets.experimental import (
    BackgroundDataset,
    ExperimentalDataset,
    ExperimentalMetadata,
)
from src.data.manifests import (
    Manifest,
    load_background_splits,
    load_experimental_splits,
    load_synthetic_dataset,
)
from src.data.types import CrystalParameters
from src.evaluation.runner import TranslationRunner
from src.evaluation.transforms import apply_transform, validate_transforms
from src.integrations.plb.transforms import evaluation_transform
from src.schema import BaseConfig, ExperimentConfig
from src.schema.image_sets import DerivedImageSetConfig, ImageSetsConfig
from src.utils.progress import track
from src.utils.seeding import derive_seed


@dataclass(frozen=True)
class EvaluationInputs:
    """The images selected for evaluation and the SPIRE labels for each source projection."""

    image_sets: dict[str, ImageSet]
    parameters_by_source: dict[str, CrystalParameters]


def sample_tem_records(
    records: list[ExperimentalMetadata], *, sample_counts: dict[str, int], seed: int
) -> dict[str, list[ExperimentalMetadata]]:
    """Sample TEM crops for each named set without sharing source micrographs.

    A set can run out of eligible micrographs even when enough crops remain,
    because unused crops from a selected micrograph stay out of the other sets.
    """
    crops_by_micrograph: dict[str, list[ExperimentalMetadata]] = defaultdict(list)
    for record in sorted(records, key=lambda crop: crop.filename):
        crops_by_micrograph[record.raw_png].append(record)

    rng = random.Random(seed)
    micrographs = sorted(crops_by_micrograph)
    rng.shuffle(micrographs)

    selections: dict[str, list[ExperimentalMetadata]] = {}
    for name, requested in sorted(sample_counts.items()):
        selected: list[ExperimentalMetadata] = []
        while len(selected) < requested:
            if not micrographs:
                raise ValueError(
                    f"Insufficient disjoint TEM micrographs for {name} ({requested} crops)"
                )

            crops = crops_by_micrograph[micrographs.pop()]
            rng.shuffle(crops)
            selected.extend(crops[: requested - len(selected)])

        selections[name] = selected

    return selections


def derivation_order(
    config: ImageSetsConfig, *, translator: TranslationRunner | None = None
) -> list[str]:
    """Find the order in which to build image sets so their inputs are ready.

    Reject missing sources, circular dependencies and unsupported translations.
    """
    duplicates = config.sampled.keys() & config.derived.keys()
    if duplicates:
        raise ValueError(f"Duplicate image set names: {sorted(duplicates)}")

    names = config.sampled.keys() | config.derived.keys()
    if not config.sampled or any(not name.strip() for name in names):
        raise ValueError("Expected named image sets and at least one sampled set")

    dependencies: dict[str, list[str]] = {}
    for name, spec in sorted(config.derived.items()):
        if spec.source not in names:
            raise ValueError(f"Unknown source {spec.source} for {name}")

        additional = validate_transforms(spec, name=name, translator=translator)
        for other in additional:
            if other not in names:
                raise ValueError(f"Unknown multiplier {other} for {name}")
        dependencies[name] = [spec.source, *additional]

    return [
        name for name in TopologicalSorter(dependencies).static_order() if name in config.derived
    ]


def sample_image_sets(
    config: ExperimentConfig,
    *,
    manifest_directory: Path,
    split: Literal["validation", "test"],
    image_sets: ImageSetsConfig,
) -> EvaluationInputs:
    """Draw the base image sets and their SPIRE labels from one evaluation split."""
    if split not in ("validation", "test"):
        raise ValueError("Expected validation or test split")

    if not (manifest_directory / "metadata.json").is_file():
        raise FileNotFoundError(f"Missing manifest in {manifest_directory}. Run 'just prepare'.")

    manifest = Manifest.load(manifest_directory)
    if manifest.min_size_nm != config.preprocessing.image_size_nm:
        raise ValueError("Field of view differs from the manifest")

    synthetic = sample_synthetic_sets(
        config, manifest=manifest, split=split, sample_counts=image_sets.counts("synthetic")
    )
    experimental = sample_experimental_sets(
        config,
        manifest_directory=manifest_directory,
        split=split,
        sample_counts=image_sets.counts("experimental"),
    )
    backgrounds = sample_background_sets(
        config,
        manifest_directory=manifest_directory,
        split=split,
        seed=config.evaluation.seed,
        image_sets=image_sets,
    )
    prepared_sets = synthetic.image_sets | experimental | backgrounds

    return EvaluationInputs(
        image_sets=prepared_sets, parameters_by_source=synthetic.parameters_by_source
    )


def sample_synthetic_sets(
    config: ExperimentConfig,
    *,
    manifest: Manifest,
    split: Literal["validation", "test"],
    sample_counts: dict[str, int],
) -> EvaluationInputs:
    """Sample distinct SPIRE projections and keep their labels for later comparisons."""
    prepared_sets: dict[str, ImageSet] = {}
    parameters: dict[str, CrystalParameters] = {}
    if not sample_counts:
        return EvaluationInputs(image_sets={}, parameters_by_source={})

    transform = evaluation_transform(config.preprocessing)
    synthetic = load_synthetic_dataset(
        manifest, root=config.dataset.root, split=split, transform=transform
    )
    rng = torch.Generator().manual_seed(derive_seed(config.evaluation.seed, split, "synthetic"))
    indices = iter(shuffled_indices(len(synthetic), sum(sample_counts.values()), rng))
    for name, n_projections in sorted(sample_counts.items()):
        projections = [
            synthetic[index]
            for index in track(islice(indices, n_projections), name, total=n_projections)
        ]
        projection_ids = tuple(sample.sample_id for sample in projections)
        parameters.update({sample.sample_id: sample.parameters for sample in projections})
        prepared_sets[name] = ImageSet(
            images=torch.stack([sample.image for sample in projections]),
            sample_ids=projection_ids,
            source_ids=projection_ids,
            group_ids=projection_ids,
        )

    return EvaluationInputs(image_sets=prepared_sets, parameters_by_source=parameters)


def sample_experimental_sets(
    config: ExperimentConfig,
    *,
    manifest_directory: Path,
    split: Literal["validation", "test"],
    sample_counts: dict[str, int],
) -> dict[str, ImageSet]:
    """Load TEM crops into named sets that share no source micrographs."""
    if not sample_counts:
        return {}

    prepared_sets: dict[str, ImageSet] = {}
    transform = evaluation_transform(config.preprocessing)
    records = load_experimental_splits(manifest_directory, config.dataset)[split]
    tem_selections = sample_tem_records(
        records,
        sample_counts=sample_counts,
        seed=derive_seed(config.evaluation.seed, split, "experimental"),
    )
    for name, selection in tem_selections.items():
        experimental = ExperimentalDataset(
            directory=config.dataset.root / config.dataset.experimental_images,
            records=selection,
            transform=transform,
        )
        crop_ids = tuple(record.filename for record in selection)
        prepared_sets[name] = ImageSet(
            images=torch.stack(
                [experimental[i].image for i in track(range(len(experimental)), name)]
            ),
            sample_ids=crop_ids,
            source_ids=crop_ids,
            group_ids=tuple(record.raw_png for record in selection),
        )

    return prepared_sets


def sample_background_sets(
    config: BaseConfig,
    *,
    seed: int,
    manifest_directory: Path,
    split: Literal["validation", "test"],
    image_sets: ImageSetsConfig,
) -> dict[str, ImageSet]:
    """Sample TEM backgrounds for each set. Enable replacement to allow repeated images."""
    counts = image_sets.counts("backgrounds")
    if not counts:
        return {}

    records = load_background_splits(manifest_directory, config.dataset)[split]
    dataset = BackgroundDataset(
        directory=config.dataset.root / config.dataset.background_images,
        records=records,
        transform=evaluation_transform(config.preprocessing),
    )
    rng = random.Random(derive_seed(seed, split, "backgrounds"))
    remaining = list(range(len(dataset)))
    rng.shuffle(remaining)

    prepared: dict[str, ImageSet] = {}
    for name, requested in sorted(counts.items()):
        if image_sets.sampled[name].replacement:
            indices = rng.choices(range(len(dataset)), k=requested)
        else:
            if requested > len(remaining):
                raise ValueError(f"Insufficient distinct backgrounds for {name}")
            indices = remaining[:requested]
            del remaining[:requested]

        source_ids = tuple(records[index].filename for index in indices)
        prepared[name] = ImageSet(
            images=torch.stack([dataset[index].image for index in track(indices, name)]),
            sample_ids=tuple(f"{name}:{draw}:{source}" for draw, source in enumerate(source_ids)),
            source_ids=source_ids,
            group_ids=source_ids,
        )
    return prepared


def derive_image_sets(
    fixed: Mapping[str, ImageSet],
    *,
    graph: ImageSetsConfig,
    order: list[str],
    seed: int,
    translator: TranslationRunner | None,
) -> dict[str, ImageSet]:
    """Build the requested image sets from fixed inputs and return only the new sets."""
    available = dict(fixed)
    for name in track(order, "Deriving image sets"):
        spec = graph.derived[name]
        available[name] = derive_image_set(
            available[spec.source],
            name=name,
            spec=spec,
            image_sets=available,
            seed=seed,
            translator=translator,
        )

    return {name: available[name] for name in order}


def derive_image_set(
    parent: ImageSet,
    *,
    name: str,
    spec: DerivedImageSetConfig,
    seed: int,
    image_sets: Mapping[str, ImageSet] | None = None,
    translator: TranslationRunner | None = None,
) -> ImageSet:
    """Create a new image set by applying the configured transforms in order.

    Multiple translations of one image stay together and share its source ID.
    """
    images = parent.images
    for position, step in enumerate(spec.steps):
        # Hold random draws fixed across strengths for the same source.
        step_seed = derive_seed(seed, spec.source, position)

        images = apply_transform(
            images, step, name=name, seed=step_seed, image_sets=image_sets, translator=translator
        )

    draws_per_source = len(images) // len(parent.images)
    return ImageSet(
        images=images,
        sample_ids=tuple(
            f"{name}:{sample_id}" if draws_per_source == 1 else f"{name}:{sample_id}:{draw}"
            for sample_id in parent.sample_ids
            for draw in range(draws_per_source)
        ),
        source_ids=tuple(source for source in parent.source_ids for _ in range(draws_per_source)),
        group_ids=tuple(group for group in parent.group_ids for _ in range(draws_per_source)),
    )
