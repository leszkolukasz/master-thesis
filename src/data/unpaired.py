"""Independently shuffled SPIRE projections and TEM crops."""

from typing import NamedTuple

import numpy as np
import torch
from jaxtyping import Float32
from lightning.pytorch import LightningDataModule
from torch import Tensor
from torch.utils.data import DataLoader, Dataset, RandomSampler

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


class UnpairedBatch(NamedTuple):
    """Independent grayscale batches in [0, 1]. Matching indices imply no correspondence."""

    synthetic: Float32[Tensor, "batch 1 h w"]
    experimental: Float32[Tensor, "batch 1 h w"]


class UnpairedImages(Dataset[UnpairedBatch]):
    """Draw independent permutations, reshuffling each domain when exhausted."""

    def __init__(
        self,
        *,
        synthetic: SyntheticDataset,
        experimental: ExperimentalDataset,
        n_images: int,
        seed: int,
    ) -> None:
        self.synthetic = synthetic
        self.experimental = experimental
        rng = torch.Generator().manual_seed(seed)
        self.synthetic_indices = list(RandomSampler(synthetic, num_samples=n_images, generator=rng))
        self.experimental_indices = list(
            RandomSampler(experimental, num_samples=n_images, generator=rng)
        )

    def __len__(self) -> int:
        return len(self.synthetic_indices)

    def __getitem__(self, index: int) -> UnpairedBatch:
        return UnpairedBatch(
            synthetic=self.synthetic[self.synthetic_indices[index]].image,
            experimental=self.experimental[self.experimental_indices[index]].image,
        )


class UnpairedDataModule(LightningDataModule):
    """Refresh training permutations each epoch and keep validation crops fixed."""

    def __init__(self, config: TrainConfig) -> None:
        super().__init__()
        self.config = config
        directory = config.manifest_directory
        self.manifest = Manifest.load(directory)
        if self.manifest.min_size_nm != config.preprocessing.image_size_nm:
            raise ValueError("Field of view differs from the manifest")

        self.experimental_splits = load_experimental_splits(directory, config.dataset)

    def _loader(self, *, training: bool, seed: int) -> DataLoader:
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

        settings = config.train
        batches = settings.batches_per_epoch if training else settings.validation_batches
        n_images = batches * settings.batch_size
        if not training and n_images > min(len(synthetic), len(experimental)):
            raise ValueError("Validation budget exceeds the available distinct images")

        dataset = UnpairedImages(
            synthetic=synthetic, experimental=experimental, n_images=n_images, seed=seed
        )
        return DataLoader(
            dataset,
            batch_size=settings.batch_size,
            num_workers=settings.num_workers,
            generator=torch.Generator().manual_seed(seed),
        )

    def train_dataloader(self) -> DataLoader:
        if self.trainer is None:
            raise RuntimeError("Training requires an attached Trainer")

        seed = self.config.seed + self.trainer.current_epoch
        if self.config.train.num_workers == 0:
            # PLB crop transforms draw from NumPy in the main process on resume.
            np.random.seed(seed)

        return self._loader(training=True, seed=seed)

    def val_dataloader(self) -> DataLoader:
        return self._loader(training=False, seed=self.config.seed)
