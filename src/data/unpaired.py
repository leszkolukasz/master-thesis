"""Independently shuffled SPIRE projections and TEM crops."""

from typing import NamedTuple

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
from src.utils.seeding import derive_seed


class UnpairedBatch(NamedTuple):
    """A batch of SPIRE projections and unrelated TEM crops, both scaled to [0, 1]."""

    synthetic: Float32[Tensor, "batch 1 h w"]
    experimental: Float32[Tensor, "batch 1 h w"]


class UnpairedImages(Dataset[UnpairedBatch]):
    """Draw synthetic and experimental images independently for unpaired training.

    Images at the same index do not represent the same specimen.
    """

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
        self.seed = seed

        synthetic_rng = torch.Generator().manual_seed(derive_seed(seed, "sampling", "synthetic"))
        experimental_rng = torch.Generator().manual_seed(
            derive_seed(seed, "sampling", "experimental")
        )
        self.synthetic_indices = list(
            RandomSampler(synthetic, num_samples=n_images, generator=synthetic_rng)
        )
        self.experimental_indices = list(
            RandomSampler(experimental, num_samples=n_images, generator=experimental_rng)
        )

    def __len__(self) -> int:
        return len(self.synthetic_indices)

    def __getitem__(self, index: int) -> UnpairedBatch:
        return UnpairedBatch(
            synthetic=self.synthetic.sample(
                self.synthetic_indices[index],
                augmentation_seed=derive_seed(self.seed, "crop", "synthetic", index),
            ).image,
            experimental=self.experimental.sample(
                self.experimental_indices[index],
                augmentation_seed=derive_seed(self.seed, "crop", "experimental", index),
            ).image,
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

        n_images = min(len(synthetic), len(experimental))
        dataset = UnpairedImages(
            synthetic=synthetic, experimental=experimental, n_images=n_images, seed=seed
        )
        return DataLoader(
            dataset,
            batch_size=config.train.batch_size,
            num_workers=config.train.num_workers,
            generator=torch.Generator().manual_seed(derive_seed(seed, "workers")),
        )

    def train_dataloader(self) -> DataLoader:
        if self.trainer is None:
            raise RuntimeError("Training requires an attached Trainer")

        seed = derive_seed(self.config.train.seed, "epoch", self.trainer.current_epoch)
        return self._loader(training=True, seed=seed)

    def val_dataloader(self) -> DataLoader:
        seed = derive_seed(self.config.evaluation.seed, "validation", "cycle")
        return self._loader(training=False, seed=seed)
