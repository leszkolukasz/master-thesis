# Architecture

See the [README](../README.md) for setup and commands.
To follow a run in code, start with [train.py](../src/scripts/train.py)
or [evaluate.py](../src/scripts/evaluate.py).

## Project structure

```text
src/
├── scripts/       # Just entry points
├── schema/        # Typed Hydra configs and validation
├── data/          # Datasets, splits and sampling
├── integrations/  # PLB adapters and SPIRE bindings
├── nn/            # Torch models
├── tasks/         # Lightning modules
├── training/      # Callbacks, checkpoints and other training loop stuff
├── evaluation/    # Image sets, evaluation pipeline
├── tracking/      # MLflow, W&B and disabled tracking
└── utils/
external/
├── PLB/           # Upstream models, transforms and evaluation library
└── SPIRE/         # Projection simulator
```

## Configuration

Each experiment starts with a YAML file named after the command.
For example, `just train` starts with [train.yaml](../configs/train.yaml).
Hydra combines it with the files listed under `defaults`, in order.

| File | What to change |
| --- | --- |
| [base.yaml](../configs/base.yaml) | Dataset, storage, manifest name and image resolution |
| [base_evaluation.yaml](../configs/base_evaluation.yaml) | Shared image sets, extractors, metrics and sampling budget |
| [train.yaml](../configs/train.yaml) | Trainer, validation scores, test comparisons and preview frequency |
| [task/...](../configs/task/) | Model choice, losses, optimizers, batch limits and preview rows |
| [evaluate.yaml](../configs/evaluate.yaml) | Standalone comparisons, perturbations and split |

The `_self_` entry applies the current file's settings. Training loads the task after
`_self_`, so it can override settings such as `train.batch_size`. CLI overrides come last.
Use `just train --cfg job` to inspect the result.

Each script checks the configuration against its [Python schema](../src/schema/__init__.py)
before starting the experiment.

## Data pipeline

SPIRE simulates projections of prolamellar bodies (PLBs). The experimental dataset
contains crops from transmission electron microscopy (TEM) images. We also use
background crops to test how adding real texture affects synthetic images.

We download the available images from ICM and generate a separate synthetic test set locally.

```text
ICM ─────► TEM crops, backgrounds, SPIRE train and validation ──┐
SPIRE ───► synthetic test images ───────────────────────────────┴──► prepare ──► manifest
```

[Generation](../src/integrations/spire/generation.py) reuses the parameter ranges
from the validation dataset's metadata. `spire.seed` controls the new draws.

### Splits

To compare models on the same data, we split the images once before training.
[`just prepare`](../configs/prepare.yaml) saves the assignments in a
[manifest](../src/data/manifests.py) without copying the images.

| Source | Split unit |
| --- | --- |
| Experimental TEM | Original micrograph (`raw_png`). All its crops stay together. |
| Backgrounds | Unique image (deduplicated), shuffled independently of TEM |
| Synthetic | One SPIRE directory per split |

The loaders check split files and source metadata against the manifest.
[SyntheticDataset](../src/data/datasets/synthetic.py) memory-maps NumPy shards and reads images on demand.

### Sampling and preprocessing

Training is *unpaired*. A SPIRE projection has no matching TEM image.
[UnpairedDataModule](../src/data/unpaired.py) shuffles each dataset independently each epoch.
The smaller dataset determines the epoch length unless `train.limit_train_batches` limits it further.

[PLB transforms](../src/integrations/plb/transforms.py) give all crops the same physical field of view.
`preprocessing.nm_per_pixel` sets the resolution and `preprocessing.image_size` sets the crop width
and height in pixels. Each batch contains one grayscale tensor per domain with values in `[0, 1]`.

| Phase | SPIRE | TEM |
| --- | --- | --- |
| Training | Random rotation and uniform shifts | Random rotation, normally distributed shifts and horizontal flips |
| Validation and test | Center crop | Center crop |

## Training

A *model* defines how to translate an image. A *task* defines how to train that model.
This separation lets us load a trained model for evaluation without its optimizers or discriminators.

| Component | Responsibility |
| --- | --- |
| [TranslationModel](../src/nn/translation.py) | Translate one batch in a supported direction. |
| [Task](../src/tasks/__init__.py) | Define losses, optimizers and Lightning steps. |
| [TranslationRunner](../src/evaluation/runner.py) | Run batched inference with the current model or a checkpoint. |

### Example with UVCGAN

[UVCGAN](../src/nn/uvcgan.py) owns two ViT-UNet generators.
The [training task](../src/tasks/uvcgan_train.py) adds two discriminators.
One Adam optimizer updates both generators. A second updates both discriminators.

```text
SPIRE ── forward ──► generated TEM   ── reverse ──► reconstructed SPIRE
TEM   ── reverse ──► generated SPIRE ── forward ──► reconstructed TEM
```

Each training step updates both generators using adversarial, cycle and identity losses.
The discriminators learn to distinguish real images from detached generator outputs.

### Validation and previews

Validation tracks both the training objective and the quality of the translated images.
Both use the validation split. You can set their sample limits independently.

1. The task measures a loss on validation batches, e.g. cycle loss for UVCGAN.
   `train.limit_val_batches` controls how many batches it sees.
2. [ValidationMetrics](../src/training/callbacks.py) runs the configured [comparisons](#comparisons)
   on fixed inputs. `evaluation.num_samples` controls the shared sample count.
3. [EpochMetricsLogger](../src/training/callbacks.py) sends Lightning's `callback_metrics` to the tracker.

[Image previews](../src/evaluation/reporting.py) show the same inputs across epochs.
Each entry in `preview.grids` lists the rows in display order.
For example, `[synthetic, generated, reconstructed]` shows the input, translation and round trip.

With tracking enabled, previews run on the first epoch, every `preview.every_n_epochs`
and the final configured epoch. Extra translations run only for the preview samples.

### Checkpoints

Training saves two checkpoints so you can test the best model and resume from the latest epoch.

- `best.ckpt` tracks the score named by `train.monitor`. Set `train.mode` to `min` or `max`.
- `last.ckpt` stores the state at the end of the latest completed epoch.

[TrainingState](../src/training/callbacks.py) adds run metadata and random generator states to both.
[Resuming](../src/training/checkpoints.py) keeps the original checkpoint directory and tracker run.
Initialization copies selected weights into a fresh run. The two options are mutually exclusive.

## Evaluation

Does translation bring synthetic images closer to real TEM images?
Since the projections and TEM images are unpaired, we compare their distributions.

### Image sets

An *image set* is a named collection of images used in a comparison or preview.
We can reuse the same images across metrics or transform them to create another set.

- A **sampled set** draws images from one dataset split.
- A **derived set** applies a sequence of transformations to an existing set.

To measure the effect of translation, we need the original projections, their translations
and real TEM images. A second TEM sample tells us how much two real samples differ.

Here are the four sets used in this example. Hydra combines the sampled sets from
[base_evaluation.yaml](../configs/base_evaluation.yaml) with the derived set from
[train.yaml](../configs/train.yaml).

```yaml
evaluation:
  image_sets:
    sampled:
      real_reference:
        dataset: experimental
        num_samples: ${evaluation.num_samples}
      real:
        dataset: experimental
        num_samples: ${evaluation.num_samples}
      synthetic:
        dataset: synthetic
        num_samples: ${evaluation.num_samples}
    derived:
      generated:
        source: synthetic
        transforms:
          - type: translate
            direction: forward
```

`real_reference` and `real` request the same number of crops from the same TEM split.
The [sampler](../src/evaluation/sampling.py) assigns each source micrograph to at most
one set, so the two samples share no micrographs.

`synthetic` contains SPIRE projections. The forward generator translates those same
projections into TEM-like images to create `generated`.

[Transforms](../src/schema/image_sets.py) run in the listed order. You can also add noise,
blur images or multiply them by backgrounds. A derived set can serve as the source for
another set, e.g. translate `generated` back to reconstruct the original projections.

### Extractors and metrics

A *feature extractor* maps each image to a vector of numbers called an *embedding*.
Applying the same extractor to both sets lets us compare the visual features it captures.

A *two-sample metric* compares the two collections of embeddings and returns one score.
For example, squared maximum mean discrepancy (MMD²) measures how far apart the two
feature distributions are. Its kernel defines how we measure similarity between embeddings.

Choose the [extractor](../configs/extractors/) and [metric](../configs/metrics/) independently.
For example, we can use DINOv2 as the extractor and compare Gaussian and polynomial kernels.

### Comparisons

A *comparison* specifies which sets to compare and how to score them.
We keep one set as the **reference** and measure each **candidate** against it.

In this example, we compare each of the other three sets against `real_reference`.

| Candidate | What does the score tell us? |
| --- | --- |
| `real` | How far apart are two samples of real TEM images? |
| `synthetic` | How far are the original SPIRE projections from real TEM images? |
| `generated` | How much of that gap remains after translation? |

The [pipeline](../src/evaluation/pipeline.py) prepares the images and loads the requested
extractors. The PLB evaluator in `external/PLB/evaluation/` computes the scores.

### Validation

During training we track individual scores over time. Each entry under `validation`
in [train.yaml](../configs/train.yaml) produces one tracker curve named `val/<name>`.

```yaml
validation:
  dino_mmd:
    type: two_sample
    reference: real_reference
    candidate: generated
    extractor: dino
    metric: gaussian_mmd
```

```text
synthetic ── forward ──► generated ──► DINOv2 ──┐
                                                ├── Gaussian MMD² ──► val/dino_mmd
real_reference ──────────────────────► DINOv2 ──┘
```

[ImageSetPlan](../src/evaluation/image_sets.py) works backwards from the comparisons and
preview rows to find which sets to load or build. The sampler draws metric inputs first.
Adding a preview leaves those samples unchanged.

[ImageSetProvider](../src/evaluation/image_sets.py) keeps the sampled images and any
transformations that do not depend on the model. In this example, each epoch produces
a fresh `generated` set. The metric and preview share that translation. If the preview
also shows a reconstruction, only the displayed examples need a reverse pass.

The evaluator reuses the reference embeddings across epochs and recomputes the
embeddings of `generated` each time.

To select the checkpoint with the lowest score in this example, set
`train.monitor=val/dino_mmd train.mode=min`.

### Test and standalone evaluation

After training, the best checkpoint is evaluated on the test split using the comparisons
under `test` in [train.yaml](../configs/train.yaml). To run comparisons separately, use `comparisons` in
[evaluate.yaml](../configs/evaluate.yaml) and choose a `split`.

Both accept multiple candidates and metrics. Under `metrics`, each key names an extractor
and its list specifies which metrics to compute on those embeddings.

```yaml
test:
  realism:
    type: two_sample
    reference: real_reference
    candidates: [real, synthetic, generated]
    metrics:
      dino: [gaussian_mmd, polynomial_mmd]
```

This example produces six scores, one per candidate and kernel.
Compare `synthetic` with `generated` using the same extractor and kernel.
A lower MMD² after translation indicates a smaller gap in that feature space.

[Reporting](../src/evaluation/reporting.py) writes one CSV row per score.
With tracking enabled, each plot groups bars by candidate and uses one color per extractor.

## Reproducibility

Each stage has its own seed. For example, changing only `train.seed` lets us repeat
training with different initial weights while evaluating on the same images.

| Seed | Controls |
| --- | --- |
| `spire.seed` | Synthetic test projections |
| `manifest.seed` | TEM and background splits |
| `train.seed` | Initialization, training order and augmentation |
| `evaluation.seed` | Validation batches, image sets, perturbations and translation draws |

Keep the manifest, evaluation config and sampling budget fixed when comparing training runs.
Set `train.deterministic=true` to request deterministic PyTorch algorithms.

## Extending the project

You can add a translation method or a way to evaluate it independently.
Choose the component that matches what you want to change.

| Add | Start here |
| --- | --- |
| Model | Implement `TranslationModel.translate_batch` and declare supported directions. Add a [model preset](../configs/model/). |
| Task | Implement Lightning steps and optimizers in [tasks/](../src/tasks/). Choose the model in a [task preset](../configs/task/). |
| Two-sample metric | Implement PLB's `TwoSampleMetric`, add a metric preset and include it in [base_evaluation.yaml](../configs/base_evaluation.yaml). |
| Perturbation | Add a typed transform to [image_sets.py](../src/schema/image_sets.py) and point it to the implementation. |

Register new Hydra schemas in [register_configs()](../src/schema/__init__.py).
Use [training tests](../tests/test_train.py) and [evaluation tests](../tests/test_evaluate.py)
as examples of small offline runs.
