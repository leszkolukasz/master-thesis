"""Build evaluation inputs from a frozen PLB manifest."""

import hashlib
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
from src.data.datasets.synthetic import SyntheticDataset
from src.data.manifests import Manifest, load_background_splits, load_experimental_splits
from src.data.types import CrystalParameters
from src.evaluation.transforms import apply_transform, validate_transforms
from src.evaluation.translation import Translator
from src.integrations.plb.transforms import evaluation_transform
from src.schema import BaseConfig
from src.schema.image_sets import DerivedImageSetConfig, ImageSetsConfig
from src.utils.progress import track


@dataclass(frozen=True)
class EvaluationInputs:
    """Named image sets and original SPIRE labels indexed by source ID."""

    image_sets: dict[str, ImageSet]
    parameters_by_source: dict[str, CrystalParameters]


def sample_tem_records(
    records: list[ExperimentalMetadata], *, sample_counts: dict[str, int], seed: int
) -> dict[str, list[ExperimentalMetadata]]:
    """Draw exact crop budgets without sharing micrographs between named sets.

    Shuffle micrographs, then crops within each micrograph. Discard unused crops
    from a boundary micrograph so they cannot leak into the next set.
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
    config: ImageSetsConfig, *, translators: Mapping[str, Translator] | None = None
) -> list[str]:
    """Check all set references before loading data and return derived names in dependency order."""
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

        additional = validate_transforms(spec, name=name, translators=translators)
        for other in additional:
            if other not in names:
                raise ValueError(f"Unknown multiplier {other} for {name}")
        dependencies[name] = [spec.source, *additional]

    return [
        name for name in TopologicalSorter(dependencies).static_order() if name in config.derived
    ]


def build_image_sets(
    config: BaseConfig,
    *,
    manifest_directory: Path,
    split: Literal["validation", "test"],
    image_sets: ImageSetsConfig,
    translators: Mapping[str, Translator] | None = None,
) -> EvaluationInputs:
    """Materialize fixed crops from one manifest split without touching global RNGs.

    Args:
        config: Dataset paths, physical preprocessing and sampling seed.
        manifest_directory: Versioned directory written by prepare.
        split: Evaluation partition shared by all sampled sets.
        image_sets: Sample counts and source datasets keyed by set name.
        translators: Named models shared by all translation steps.
    """
    derived_names = derivation_order(image_sets, translators=translators)
    if split not in ("validation", "test"):
        raise ValueError("Expected validation or test split")

    if not (manifest_directory / "metadata.json").is_file():
        raise FileNotFoundError(f"Missing manifest in {manifest_directory}. Run 'just prepare'.")

    manifest = Manifest.model_validate_json((manifest_directory / "metadata.json").read_bytes())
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
        config, manifest_directory=manifest_directory, split=split, image_sets=image_sets
    )
    prepared_sets = synthetic.image_sets | experimental | backgrounds

    for name in track(derived_names, "Deriving image sets"):
        spec = image_sets.derived[name]
        prepared_sets[name] = derive_image_set(
            prepared_sets[spec.source],
            name=name,
            spec=spec,
            image_sets=prepared_sets,
            seed=config.seed,
            translators=translators,
        )

    return EvaluationInputs(
        image_sets=prepared_sets, parameters_by_source=synthetic.parameters_by_source
    )


def sample_synthetic_sets(
    config: BaseConfig,
    *,
    manifest: Manifest,
    split: Literal["validation", "test"],
    sample_counts: dict[str, int],
) -> EvaluationInputs:
    """Draw disjoint SPIRE sets and retain the simulation parameters by projection ID."""
    prepared_sets: dict[str, ImageSet] = {}
    parameters: dict[str, CrystalParameters] = {}
    if not sample_counts:
        return EvaluationInputs(image_sets={}, parameters_by_source={})

    transform = evaluation_transform(config.preprocessing)
    source = manifest.synthetic.get(split)
    if source is None:
        raise ValueError(f"Manifest has no SPIRE {split} source")

    directory = config.dataset.root / source.directory
    metadata_digest = hashlib.sha256((directory / "metadata.json").read_bytes()).hexdigest()
    if metadata_digest != source.metadata_sha256:
        raise ValueError("SPIRE metadata changed")

    synthetic = SyntheticDataset(directory=directory, transform=transform)
    if len(synthetic) != source.samples:
        raise ValueError("SPIRE sample count differs from the manifest")

    rng = torch.Generator().manual_seed(config.seed)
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
    config: BaseConfig,
    *,
    manifest_directory: Path,
    split: Literal["validation", "test"],
    sample_counts: dict[str, int],
) -> dict[str, ImageSet]:
    """Materialize TEM sets with disjoint source micrographs."""
    if not sample_counts:
        return {}

    prepared_sets: dict[str, ImageSet] = {}
    transform = evaluation_transform(config.preprocessing)
    records = load_experimental_splits(manifest_directory, config.dataset)[split]
    tem_selections = sample_tem_records(records, sample_counts=sample_counts, seed=config.seed)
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
    manifest_directory: Path,
    split: Literal["validation", "test"],
    image_sets: ImageSetsConfig,
) -> dict[str, ImageSet]:
    """Draw backgrounds independently of TEM. Only explicit replacement allows reuse."""
    counts = image_sets.counts("backgrounds")
    if not counts:
        return {}

    records = load_background_splits(manifest_directory, config.dataset)[split]
    dataset = BackgroundDataset(
        directory=config.dataset.root / config.dataset.background_images,
        records=records,
        transform=evaluation_transform(config.preprocessing),
    )
    rng = random.Random(f"background-draws:{config.seed}:{split}")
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


def derive_image_set(
    parent: ImageSet,
    *,
    name: str,
    spec: DerivedImageSetConfig,
    seed: int,
    image_sets: Mapping[str, ImageSet] | None = None,
    translators: Mapping[str, Translator] | None = None,
) -> ImageSet:
    """Apply ordered steps. Repeated draws stay adjacent to their source in input order."""
    images = parent.images
    for position, step in enumerate(spec.steps):
        # Hold random draws fixed across strengths for the same source.
        seed_key = f"{seed}:{spec.source}:{position}".encode()
        step_seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "big")

        images = apply_transform(
            images, step, name=name, seed=step_seed, image_sets=image_sets, translators=translators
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
