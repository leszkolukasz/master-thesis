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


def _seed_numpy(seed: int) -> None:
    np.random.seed(seed % 2**32)


def _seed_worker(worker_id: int) -> None:
    del worker_id  # DataLoader already derives a distinct torch seed per worker.
    _seed_numpy(torch.initial_seed())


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

        n_images = min(len(synthetic), len(experimental))
        dataset = UnpairedImages(
            synthetic=synthetic, experimental=experimental, n_images=n_images, seed=seed
        )
        return DataLoader(
            dataset,
            batch_size=config.train.batch_size,
            num_workers=config.train.num_workers,
            generator=torch.Generator().manual_seed(seed),
            worker_init_fn=_seed_worker,
        )

    def _epoch_seed(self, epoch: int) -> int:
        return self.config.seed + epoch

    def train_dataloader(self) -> DataLoader:
        if self.trainer is None:
            raise RuntimeError("Training requires an attached Trainer")

        seed: int = self._epoch_seed(self.trainer.current_epoch)
        # PLB crop transforms use the global NumPy RNG. With no workers they run in this
        # process; with workers, _seed_worker derives their seed from the DataLoader seed.
        # TODO: jakoś lepiej, trzeba ujdenolicić system RNG aby mieć pewność że w pełni go kontrolujemy
        _seed_numpy(seed)

        return self._loader(training=True, seed=seed)

    def val_dataloader(self) -> DataLoader:
        return self._loader(training=False, seed=self._epoch_seed(0))
