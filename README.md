# Unpaired Image-to-Image Translation for Parameter Estimation in Plastid Crystalline Structures

This is the repo for my master's thesis which extends an ongoing research project at University of Warsaw (PLB Project). In short, the goal is to evaluate different generative models for unpaired image-to-image translation problem between synthetic images and transmission electron microscopy (TEM) images of prolamellar body (PLB).
See `PRODUCT.md` for more details.


## Setup

Install uv and Just, then run these commands from the project root.

```bash
uv sync --locked
just install-hooks
```

To work with the upstream code (official PLB project code), initialize the pinned submodules.

```bash
git submodule update --init --recursive
```

## Data

Download the ICM data subset. As it lacks synthetic test dataset, generate it locally.
Then build the frozen manifest to guarantee reproducibility.

`just download` requires `rsync` and an authenticated SSH alias named `icm`.

```bash
just download
just generate_spire
just prepare
```

Preparation verifies the download checksums and writes the manifest (by default) under
`data/manifests/`. For a smaller local synthetic subset:

```bash
just download --output data/small --train 512 --validation 256
just generate_spire dataset.root=data/small
just prepare dataset.root=data/small
```

## Configuration

Experiments are configured with Hydra YAML files in `configs/`. Shared defaults live in
`base.yaml` and `base_evaluation.yaml`. Each script has its own root config, and the
configuration is validated against typed schemas in `src/schema/` before models are loaded.
See [Architecture](docs/ARCHITECTURE.md) for details.

Main config groups:

| Group | Options |
| --- | --- |
| `task` | `uvcgan_train` |
| `model` | `uvcgan` |
| `dataset` | `plb_dev` (default local subset), `plb` (full data) |
| `extractors` | `dinov2`, `cem` |
| `metrics` | `gaussian_mmd`, `polynomial_mmd` |
| `tracker` | `mlflow` (default), `wandb`, `none` |

Task group is most important for training as it defines a full training (or pretraining) loop.

## Running

### Single run

Any config value can be overridden from the command line. Use `tracker=none` for a quiet
local run without an experiment tracker.

```bash
just train
just train tracker=none train.max_epochs=2
just train tracker=wandb train.precision=16-mixed
just evaluate tracker=none
```

### Hydra multirun

Comma-separated values launch a grid of independent runs:

```bash
just train --multirun \
  task=uvcgan_train train.seed=42,43,44 \
  train.max_epochs=10 \
  tracker.group=uvcgan_seeds \
  tracker.group_description="Compare UVCGAN training seeds"
```

Vary `train.seed` to repeat training while keeping the evaluation samples and perturbations
fixed. Set `evaluation.seed` to change those draws. The data preparation commands use
`manifest.seed` for the split and `spire.seed` for synthetic test data.

Use `train.deterministic=true` to request deterministic PyTorch algorithms. To resume at
an epoch boundary, set `train.resume_from` to the path of `last.ckpt` and keep the original
`train.seed`. Older checkpoints without RNG state can still supply weights for inference
or initialization.

Pass `tracker.group` to set a clear group name. Resuming a run keeps its existing group.

### Evaluation

Evaluation is a customizable comparision pipeline. It can:

- compare two datasets using various metrics such as: $\text{MMD}^2$

```bash
just evaluate
just evaluate checkpoint.run_id=RUN_ID
just evaluate checkpoint.path=checkpoints/RUN_ID/best.ckpt
```


## Outputs

Every run writes to `outputs/<date>/<time>/` (Hydra config, logs and artifacts such as
`artifacts/results.csv`). Metrics and hyperparameters go to the selected tracker
(`mlflow` stores runs in `mlflow.db`). Checkpoints are saved as `best.ckpt` and `last.ckpt`
under `storage.checkpoints/<tracker run id>/`; with `tracker=none` they go to the run's
`checkpoints/` directory instead.

## Development

```bash
just format
just check
just test
just ci  # lint, format check, types and tests
```

Optional PLB parity checks:

```bash
just test-plb       # offline fixture parity tests
just test-plb-real  # parity against local real PLB data
```
