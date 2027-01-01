# Unpaired Image-to-Image Translation for Parameter Estimation in Plastid Crystalline Structures

My master's thesis extends the PLB project at the University of Warsaw.
I compare generative models that translate simulated prolamellar bodies (PLBs)
into realistic transmission electron microscopy (TEM) images.

See [PRODUCT.md](PRODUCT.md) for the research description and
[ARCHITECTURE.md](docs/ARCHITECTURE.md) for the data, training and evaluation pipelines.

## Setup

Install uv and Just. You need SSH access to the private PLB repository.

```bash
git submodule update --init --recursive
uv sync --locked
just install-hooks
```

## Data

Training and evaluation share the same data splits. Prepare them once for local development.

```bash
just download        # Download the PLB subset from ICM
just generate_spire  # Generate the missing synthetic test set
just prepare         # Freeze train, validation and test splits
```

- `download` copies TEM crops, backgrounds and a subset of synthetic images.
  It requires rsync and SSH access to ICM. Use `just download --help` for options. *Note*: This command does not use hydra hence CLI syntax is different.
- `generate_spire` builds SPIRE locally. Install CMake, C/C++ compilers and development
  files for Python, pybind11, libpng, GMP and OpenBLAS.
- `prepare` reads from `dataset.root` and writes the split manifest to `${storage.manifests}/${manifest_name}/`.

For a smaller subset, use a fresh directory and a separate manifest.

```bash
just download --output data/small --train 512 --validation 256
just generate_spire dataset.root=data/small
just prepare dataset.root=data/small manifest_name=small
```

Pass `dataset.root=data/small manifest_name=small` to training and evaluation as well.

## Configuration

Each Hydra command starts from its own YAML file in [configs/](configs/).
Follow its `defaults` list to find the settings it imports.

Use `group=option` to select a preset and `key.subkey=value` to override a setting.

```bash
just train --help                       # List config groups and options
just train tracker=none --cfg job       # Show the composed training config
just evaluate evaluation.num_samples=128 --cfg job
```

## Training

Choose a [task](configs/task/) to select the model, training objective, losses and optimizers.
[train.yaml](configs/train.yaml) defines the default training loop, validation scores and test comparisons.
The task can override these settings.

```bash
just train
just train tracker=wandb train.precision=16-mixed preview.every_n_epochs=2
```

### Example with UVCGAN

For a short [UVCGAN](configs/task/uvcgan_train.yaml) run, limit training to two epochs
and remove the `realism` comparison set to skip testing while tuning.

```bash
just train task=uvcgan_train train.max_epochs=2 tracker=none '~test.realism'
```

### Hydra multirun

Pass comma-separated values to run every combination of settings.

```bash
just train --multirun \
  train.seed=42,43,44 train.batch_size=8,16 \
  tracker.group=batch_sizes \
  tracker.group_description="Compare two batch sizes across three training seeds" \
  '~test.realism'
```

Set `tracker.group` to give the multirun a clear name in the tracker.
Use `tracker.group_description` to explain what you're comparing.

### Resuming training

You can resume an interrupted run from the last completed epoch or extend a finished run.
Pass `last.ckpt` to `train.resume_from` and keep the original training seed and tracker.

`train.max_epochs` sets the total number of epochs. If the run completed 12 epochs,
the command below trains for 8 more.

```bash
just train train.resume_from=artifacts/checkpoints/RUN_ID/last.ckpt train.max_epochs=20
```

### Initializing from pretrained weights

You can start a new run with weights from a previous checkpoint.
This example initializes only the forward generator in UVCGAN.

```bash
just train task=uvcgan_train +initialization@initialization.synthetic_to_tem=module \
  initialization.synthetic_to_tem.checkpoint=artifacts/checkpoints/RUN_ID/best.ckpt \
  initialization.synthetic_to_tem.source_module=synthetic_to_tem
```

## Evaluation

[Standalone evaluation](configs/evaluate.yaml) runs *comparision sets* on selected data split.
You can fully customize those sets and run many at once. Each comparision set defines a reference set, candidate sets and metrics for each feature extractor.

```bash
just evaluate
just evaluate split=validation evaluation.num_samples=128
```

### Example with TEM images

Compare real, noisy and blurred TEM images against a separate TEM reference.
Use Gaussian MMD² on DINOv2 features.

```bash
just evaluate 'comparisons.realism.candidates=[real,real_noisy,real_blurred]' \
  'comparisons.realism.metrics.dino=[gaussian_mmd]'
```

### Evaluating a trained model

You can compare a trained model's translations with real images and the original synthetic inputs.
Include the translated set (`generated` here) and provide a local run ID or checkpoint path.

```bash
just evaluate checkpoint.run_id=RUN_ID \
  'comparisons.realism.candidates=[real,synthetic,generated]'

just evaluate checkpoint.path=artifacts/checkpoints/RUN_ID/best.ckpt split=test \
  'comparisons.realism.candidates=[real,synthetic,generated]'
```

See [Evaluation](docs/ARCHITECTURE.md#evaluation) for custom image sets and comparisons.

## Outputs

Local runs share one directory, `artifacts/`. Set `storage.artifacts` to change it.
Hydra saves each run under `outputs/` and sweeps under `multirun/` within that directory.
Test and standalone evaluation write scores to `artifacts/results.csv` there.

Training saves `best.ckpt` and `last.ckpt` under `${storage.checkpoints}/<run_id>/`.
With tracking disabled, look in `checkpoints/` inside the run directory.

The tracker stores training curves, image previews and comparison plots.
Open the local MLflow UI with

```bash
uv run mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --default-artifact-root "$(pwd)/artifacts/mlruns"
```

## Development

```bash
just format
just check          # Type checks
just test           # Offline tests
just ci             # Lint, formatting, types and tests
just test-plb       # PLB parity on offline fixtures
just test-plb-real  # PLB parity on local data
```
