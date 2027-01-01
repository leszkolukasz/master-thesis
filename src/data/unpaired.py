"""Independently shuffled SPIRE projections and TEM crops."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import torch
from jaxtyping import Float32
from lightning.pytorch import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler, Sampler

from src.data.datasets.experimental import ExperimentalDataset
from src.data.datasets.synthetic import SyntheticDataset
from src.data.manifests import Manifest, load_experimental_splits, load_synthetic_dataset
from src.integrations.plb.transforms import (
    evaluation_transform,
    experimental_train_transform,
    synthetic_train_transform,
)
from src.schema import TrainConfig
from src.schema.data import Split
from src.utils.seeding import derive_seed


class UnpairedBatch(NamedTuple):
    """A batch of SPIRE projections and unrelated TEM crops, both scaled to [0, 1]."""

    synthetic: Float32[Tensor, "batch 1 h w"]
    experimental: Float32[Tensor, "batch 1 h w"]


@dataclass(frozen=True)
class UnpairedIndex:
    """Identify two independent images and the crop to draw from each."""

    synthetic: int
    experimental: int
    synthetic_seed: int
    experimental_seed: int


class UnpairedImages(Dataset[UnpairedBatch]):
    """Load the SPIRE projection and TEM crop selected by the sampler."""

    def __init__(self, *, synthetic: SyntheticDataset, experimental: ExperimentalDataset) -> None:
        self.synthetic = synthetic
        self.experimental = experimental

    def __len__(self) -> int:
        return min(len(self.synthetic), len(self.experimental))

    def __getitem__(self, index: UnpairedIndex) -> UnpairedBatch:
        return UnpairedBatch(
            synthetic=self.synthetic.sample(
                index.synthetic, augmentation_seed=index.synthetic_seed
            ).image,
            experimental=self.experimental.sample(
                index.experimental, augmentation_seed=index.experimental_seed
            ).image,
        )


class UnpairedSampler(Sampler[UnpairedIndex]):
    """Shuffle each domain independently and select crops in the main process.

    Lightning supplies the training epoch. Validation keeps the same seed on every pass.
    """

    def __init__(self, *, dataset: UnpairedImages, seed: int, training: bool, epoch: int) -> None:
        self.dataset = dataset
        self.seed = seed
        self.training = training
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.dataset)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[UnpairedIndex]:
        seed = derive_seed(self.seed, "epoch", self.epoch) if self.training else self.seed

        synthetic = RandomSampler(
            self.dataset.synthetic,
            num_samples=len(self),
            generator=torch.Generator().manual_seed(derive_seed(seed, "sampling", "synthetic")),
        )
        experimental = RandomSampler(
            self.dataset.experimental,
            num_samples=len(self),
            generator=torch.Generator().manual_seed(derive_seed(seed, "sampling", "experimental")),
        )

        for position, (projection, crop) in enumerate(zip(synthetic, experimental, strict=True)):
            yield UnpairedIndex(
                synthetic=projection,
                experimental=crop,
                synthetic_seed=derive_seed(seed, "augmentation", "synthetic", position),
                experimental_seed=derive_seed(seed, "augmentation", "experimental", position),
            )


class UnpairedDataModule(LightningDataModule):
    """Build training and validation batches from the splits in a PLB manifest.

    Training reshuffles both datasets each epoch. Validation uses the same
    images and center crops so scores can be compared across epochs.
    """

    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self.config = config
        directory = config.manifest_directory
        self.manifest = Manifest.load(directory)
        if self.manifest.min_size_nm != config.preprocessing.image_size_nm:
            raise ValueError("Field of view differs from the manifest")

        self.experimental_splits = load_experimental_splits(directory, config.dataset)

    def _loader(self, *, training: bool, seed: int, epoch: int = 0) -> DataLoader:
        config = self.config
        split: Split = "train" if training else "validation"
        preprocessing = config.preprocessing
        synthetic = load_synthetic_dataset(
            self.manifest,
            root=config.dataset.root,
            split=split,
            transform=(synthetic_train_transform if training else evaluation_transform)(
                preprocessing
            ),
        )
        experimental = ExperimentalDataset(
            directory=config.dataset.root / config.dataset.experimental_images,
            records=self.experimental_splits[split],
            transform=(experimental_train_transform if training else evaluation_transform)(
                preprocessing
            ),
        )

        dataset = UnpairedImages(synthetic=synthetic, experimental=experimental)
        sampler = UnpairedSampler(dataset=dataset, seed=seed, training=training, epoch=epoch)

        return DataLoader(
            dataset,
            sampler=sampler,
            persistent_workers=config.train.num_workers > 0,
            batch_size=config.train.batch_size,
            num_workers=config.train.num_workers,
            generator=torch.Generator().manual_seed(derive_seed(seed, "dataloader_workers")),
        )

    def train_dataloader(self) -> DataLoader:
        if self.trainer is None:
            raise RuntimeError("Training requires an attached Trainer")

        # Lightning prefetches before updating current_epoch on resume. Use the same
        # counter that the fit loop passes to sampler.set_epoch.
        progress = self.trainer.fit_loop.epoch_progress.current
        epoch: int = getattr(progress, "processed", self.trainer.current_epoch)
        return self._loader(training=True, seed=self.config.train.seed, epoch=epoch)

    def val_dataloader(self) -> DataLoader:
        seed = derive_seed(self.config.evaluation.seed, "validation", "loss")
        return self._loader(training=False, seed=seed)
