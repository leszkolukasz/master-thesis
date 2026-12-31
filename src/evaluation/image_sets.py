"""Build evaluation inputs from a frozen PLB manifest."""

import hashlib
import random
from collections import defaultdict
from dataclasses import dataclass
from graphlib import TopologicalSorter
from itertools import islice
from pathlib import Path
from typing import Literal

import torch

from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from external.PLB.uvcgan.metrics.benchmark_data import shuffled_indices
from src.data.datasets.experimental import ExperimentalDataset, ExperimentalMetadata
from src.data.datasets.synthetic import SyntheticDataset
from src.data.manifests import Manifest, load_experimental_splits
from src.data.types import CrystalParameters
from src.integrations.plb.perturbations import gaussian_blur, gaussian_noise, microscopic_noise
from src.integrations.plb.transforms import evaluation_transform
from src.schema import BaseConfig
from src.schema.evaluation import DerivedImageSetConfig, ImageSetsConfig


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


def derivation_order(config: ImageSetsConfig) -> list[str]:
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
        if not spec.transforms:
            raise ValueError(f"Missing transforms for {name}")
        dependencies[name] = [spec.source]

    return [
        name for name in TopologicalSorter(dependencies).static_order() if name in config.derived
    ]


def build_image_sets(
    config: BaseConfig,
    *,
    manifest_directory: Path,
    split: Literal["validation", "test"],
    image_sets: ImageSetsConfig,
) -> EvaluationInputs:
    """Materialize fixed crops from one manifest split without touching global RNGs.

    Args:
        config: Dataset paths, physical preprocessing and sampling seed.
        manifest_directory: Versioned directory written by prepare.
        split: Evaluation partition shared by all sampled sets.
        image_sets: Sample counts and source datasets keyed by set name.
    """
    derived_names = derivation_order(image_sets)
    if split not in ("validation", "test"):
        raise ValueError("Expected validation or test split")

    manifest = Manifest.model_validate_json((manifest_directory / "metadata.json").read_bytes())
    if manifest.min_size_nm != config.preprocessing.image_size_nm:
        raise ValueError("Field of view differs from the manifest")

    transform = evaluation_transform(config.preprocessing)
    prepared_sets: dict[str, ImageSet] = {}
    parameters: dict[str, CrystalParameters] = {}
    tem_counts = {
        name: spec.num_samples
        for name, spec in image_sets.sampled.items()
        if spec.dataset == "experimental"
    }
    synthetic_counts = {
        name: spec.num_samples
        for name, spec in image_sets.sampled.items()
        if spec.dataset == "synthetic"
    }

    if synthetic_counts:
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
        indices = iter(shuffled_indices(len(synthetic), sum(synthetic_counts.values()), rng))
        for name, count in sorted(synthetic_counts.items()):
            projections = [synthetic[index] for index in islice(indices, count)]
            projection_ids = tuple(sample.sample_id for sample in projections)
            parameters.update({sample.sample_id: sample.parameters for sample in projections})
            prepared_sets[name] = ImageSet(
                images=torch.stack([sample.image for sample in projections]),
                sample_ids=projection_ids,
                source_ids=projection_ids,
                group_ids=projection_ids,
            )

    if tem_counts:
        records = load_experimental_splits(manifest_directory, config.dataset)[split]
        tem_selections = sample_tem_records(records, sample_counts=tem_counts, seed=config.seed)
        for name, selection in tem_selections.items():
            experimental = ExperimentalDataset(
                directory=config.dataset.root / config.dataset.experimental_images,
                records=selection,
                transform=transform,
            )
            crop_ids = tuple(record.filename for record in selection)
            prepared_sets[name] = ImageSet(
                images=torch.stack([experimental[i].image for i in range(len(experimental))]),
                sample_ids=crop_ids,
                source_ids=crop_ids,
                group_ids=tuple(record.raw_png for record in selection),
            )

    for name in derived_names:
        spec = image_sets.derived[name]
        prepared_sets[name] = derive_image_set(
            prepared_sets[spec.source], name=name, spec=spec, seed=config.seed
        )

    return EvaluationInputs(image_sets=prepared_sets, parameters_by_source=parameters)


def derive_image_set(
    parent: ImageSet, *, name: str, spec: DerivedImageSetConfig, seed: int
) -> ImageSet:
    """Apply ordered perturbations while preserving original sample and group identity."""
    images = parent.images
    for position, perturbation in enumerate(spec.transforms):
        if perturbation.type == "gaussian_blur":
            assert perturbation.sigma_px is not None
            images = gaussian_blur(images, sigma_px=perturbation.sigma_px)
            continue

        # Hold the random draws fixed when comparing strengths for the same source.
        seed_key = f"{seed}:{spec.source}:{position}".encode()
        noise_seed = int.from_bytes(hashlib.sha256(seed_key).digest()[:8], "big")

        if perturbation.type == "gaussian_noise":
            assert perturbation.sigma is not None
            images = gaussian_noise(images, sigma=perturbation.sigma, seed=noise_seed)
        elif perturbation.type == "microscopic_noise":
            assert perturbation.strength is not None
            images = microscopic_noise(images, strength=perturbation.strength, seed=noise_seed)
        else:
            raise ValueError(f"Unknown perturbation: {perturbation.type}")

    return ImageSet(
        images=images,
        sample_ids=tuple(f"{name}:{sample_id}" for sample_id in parent.sample_ids),
        source_ids=parent.source_ids,
        group_ids=parent.group_ids,
    )
