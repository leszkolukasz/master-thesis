# Thesis experiment architecture

**Status** Proposed design. The commands and package layout below describe the intended implementation. The current research question is how well unpaired methods translate SPIRE projections into realistic TEM images while retaining the source structure. Training a new regressor is optional.

## Decision

The thesis repository pins PLB and SPIRE as Git submodules under `external/`. Keep data, weights, local paths, runs, tracker databases and virtual environments out of Git. A clean checkout must run its offline tests without either external repository.

Keep PLB as an executable reference. First reproduce one published or team-selected run, then use a shared evaluator for every method. Add training support for a method when an experiment requires it.

| Option | Benefit | Cost and decision |
| --- | --- | --- |
| Develop everything on a PLB branch | Easy access to training internals | Couples the thesis to the team's layout, environment and changes. Use a short branch for fixes useful upstream. |
| Install the existing PLB checkout as a library | Fast initial imports | Only `regression/` is packaged. Imports mix `plbregression`, `regression.src.plbregression`, `models` and `uvcgan`. Avoid a persistent PYTHONPATH dependency. |
| Copy PLB into the thesis | Self-contained snapshot | Inherits several training and evaluation paths. Changes become difficult to compare with the original. |
| **Pinned external run plus a small native evaluator** | Independent environments, comparable outputs, a runnable reference | Requires a versioned exchange format and parity tests. Recommended first step. |
| Extract a small package from PLB | Useful if both projects need live inference | Consider after the first real reproduction. Pin an immutable revision and document the public API. |

## What to reuse

Reference checkout: PLB `9a2da4973b6e7b134816db1623a53e4857d5d0e8`. Record the actual training revision separately for every checkpoint.

| Component | Action |
| --- | --- |
| SPIRE and dataset generation | Use existing arrays and metadata. Keep simulation outside training. |
| [PLB generator loading](../external/PLB/uvcgan/train/compare_checkpoints.py#L397) | Initially call an isolated adapter in the PLB environment. Load only `generator_synthetic2experimental.` for forward translation. |
| [Generator](../external/PLB/uvcgan/models/generator/vitunet.py) | For frequent inference, extract the model and its four dependencies listed below, or use a tested exported model. |
| [Realism callback](../external/PLB/uvcgan/metrics/realism_validation.py#L41) | Preserve numerical semantics. Implement pure typed evaluation functions independently of Lightning callbacks. Compare against PLB outputs. |
| [Feature extractors](../external/PLB/uvcgan/metrics/feature_extractors.py) | Preserve exact weights, normalization, resizing and feature selection. Verify embedding parity before using caches. |
| [Data loaders](../external/PLB/regression/src/plbregression/experimental_dataset.py#L46) | Reimplement the small readers and transformations with explicit physical scale, crop provenance and tests. |
| [Regression](../external/PLB/regression/README.md), [NCC and TTA](../external/PLB/uvcgan/train/COMPARE_CHECKPOINTS.md) | Keep external until a stated experiment needs them. Save raw predictions separately from simulation-refined results. |
| UVCGAN pretraining and optimization | Keep upstream. Retrain there if the common data split or budget requires a fresh baseline. |

The generator's local dependencies are `uvcgan/torch/select.py` and `uvcgan/torch/layers/{cnn,unet,transformer}.py`. These files and the generator identify LS4GAN as their source. If vendored, keep attribution and [license](../external/PLB/uvcgan/base/LICENSE), record the source revision, limit changes to packaging and test against the original. Keep team-authored code separate and check reuse terms before redistribution. The current checkout has no root license file.

## First deliverable — an offline comparison

1. Obtain one matching team run with its selected checkpoint, resolved `experiment_config.yaml`, `realism_validation_images.pt`, encoder weights or exact identifiers, and logged validation metrics for that epoch. Record the selection rule, background mode, training revision and checksums. The [runner](../external/PLB/uvcgan/train/cyclegan_synthetic2real.py#L514) saves inputs and indices separately from model weights. A copied shorter run may lack the input cache.
2. Run an adapter owned by the thesis in a separate process with the PLB interpreter and explicit checkout directory. Verify the revision and record local modifications. Load only trusted legacy checkpoints there. The thesis process reads plain arrays and JSON. Keep the adapter thin and test it separately from the training package.
3. Export the exact synthetic inputs, experimental references and generated images as contiguous float32 arrays in NCHW order. For this PLB profile use [N, 1, 96, 96], intensities in [0, 1] and 2 nm/px. Keep generated rows aligned with source IDs. Real reference rows are independent. Never infer pairs by zipping them together. Store version, shapes, hashes, ordered IDs, units, preprocessing, split membership and seeds in the manifest. PNG previews are for inspection.
4. Calculate PLB scores in both implementations on the same tensors. Compare intermediate resized images, embeddings and final values before debugging model quality. Start on CPU with deterministic fixtures. Set tolerances from repeated runs on the chosen hardware and record them in the tests.
5. Score a trivial identity translation and the team checkpoint with the same command. Verify a fresh process can repeat the comparison without PLB or a tracker. This is the first acceptance test.

If the original inputs are missing, create a named new protocol and recompute all methods on it. Historical validation results remain context. A checkpoint that saw the new test images during training or selection can only serve as a historical comparison until retrained.

## Repository layout

Proposed target layout. Create each module with its first use.

```text
magisterka-ml/
├── configs/
│   ├── base.yaml     # shared defaults
│   ├── prepare.yaml
│   ├── train.yaml
│   ├── translate.yaml
│   ├── evaluate.yaml
│   ├── trainer/      # Lightning Trainer settings
│   ├── optimizer/
│   ├── scheduler/
│   ├── dataset/      # plb, fixture, later benchmark datasets
│   ├── method/       # identity, imported, later trainable methods
│   ├── evaluation/   # plb_replay, thesis_v1
│   ├── tracker/      # mlflow, disabled
│   └── experiment/   # named combinations and ablations
├── src/
│   ├── scripts/      # prepare.py, train.py, translate.py, evaluate.py
│   ├── schema/       # typed roots and shared group schemas
│   ├── data/         # manifests, splits, readers, transforms
│   ├── methods/      # inference contract and method-specific training
│   ├── evaluation/   # features, distribution metrics, reports
│   ├── training/     # Lightning modules and Trainer construction
│   │   └── callbacks/ # progress, previews and evaluation
│   ├── utils/        # shared Rich display, logging and seeding
│   └── tracking/     # tracker protocol and backends
├── external/         # PLB and SPIRE submodules
├── integrations/plb/ # external adapter and parity checks
├── tests/
├── Justfile
├── pyproject.toml
└── uv.lock
```

Each script composes its own configuration and wires the components for one operation. Metrics consume tensors or persisted outputs and stay independent of model classes, MLflow, Hydra and file naming conventions. Only the integration directory knows PLB's module names.

### Contracts

- A dataset supplies independent source and target streams. Keep sample IDs, group IDs and simulation labels available for evaluation. Pass labels to training only for an explicitly declared supervised objective.
- A translator maps a typed batch of images and explicit sampling randomness to an output batch in the same row order. Derive stochastic sample seeds from the run seed, stable sample ID and draw number. A reverse map and cycle losses are optional capabilities. Imported predictions are an evaluation input, not a trainable network.
- A method owns its PyTorch networks, objective and sampler. Keep them usable in tests, notebooks and standalone inference without constructing a Trainer.
- An evaluator consumes a fixed evaluation set and generated outputs. Check shapes, IDs, finite values, ranges and physical units before scoring. Cache reference features by input hash, encoder weights, preprocessing and precision.
- Use named dataclasses for batches and results, Protocols for interchangeable components and concrete functions for small calculations. Type tensor boundaries with jaxtyping. Check nested fields and physical units explicitly.

## Training with PyTorch Lightning

Use Lightning `Trainer` for the training loop, device placement, precision, validation scheduling and checkpointing. Keep `LightningModule` thin. It passes batches to the method, logs metrics and configures optimizers. Prefer automatic optimization for a single objective. Use manual optimization for algorithms that alternate optimizer updates.

A validation callback calls the same evaluator as the standalone evaluation script. Configure preview and full evaluation intervals independently. Run checkpoint selection only when the monitored score is fresh. Save the resolved model configuration with the weights so translation can reconstruct the architecture without repeating training overrides.

### Nested Rich progress

Adapt `src/utils/progress.py` from PAG-SAGE. Share a single Rich console and active progress session across `log_step()`, `track()`, metric postfixes and Loguru output. Preparation, translation and offline evaluation use these helpers directly.

Set `Trainer(enable_progress_bar=False)` and register a regular Lightning `Callback` in `src/training/callbacks/progress.py`. Use the training and validation hooks to update tasks in the same display. Nested work such as sampling or feature extraction can then add child tasks without starting a second display.

Only the global rank zero process renders progress. Keep sanity checks separate from training counters and close tasks on completion, interruption or error. Disable live rendering in non-interactive runs while retaining ordinary logs.

## Scripts and typed Hydra configuration

The Justfile provides the shared command interface. Each recipe invokes its own Python module and forwards arguments unchanged to Hydra. No Python dispatcher is needed.

```just
set positional-arguments

prepare *args:
    uv run python -m src.scripts.prepare "$@"

train *args:
    uv run python -m src.scripts.train "$@"

translate *args:
    uv run python -m src.scripts.translate "$@"

evaluate *args:
    uv run python -m src.scripts.evaluate "$@"
```

| Command | Hydra root | Typed configuration |
| --- | --- | --- |
| `just prepare` | `configs/prepare.yaml` | `PrepareConfig` |
| `just train` | `configs/train.yaml` | `TrainConfig` |
| `just translate` | `configs/translate.yaml` | `TranslateConfig` |
| `just evaluate` | `configs/evaluate.yaml` | `EvaluateConfig` |

```bash
just prepare dataset=plb
just train method=flow experiment=plb_flow seed=42
just train -m method=flow seed=41,42,43
just translate checkpoint=/runs/flow/best.ckpt
just evaluate method=identity evaluation=plb_replay
just evaluate method=imported method.manifest=/data/uvcgan/run.json
```

Give each script its own `@hydra.main` entry point. Register the dataclass schemas before composition and convert the composed config to the script's typed root with `OmegaConf.to_object`. Validate required assets, image geometry and method compatibility before allocating a GPU. Pass each component only its relevant typed settings.

The four schemas inherit shared fields from `BaseConfig`. Put common values such as `seed`, `typecheck` and `hydra.job.chdir: false` in `configs/base.yaml`. Reuse YAML groups across scripts. Only training needs the optimizer, scheduler and Trainer groups. For example, `configs/train.yaml` composes the following defaults.

```yaml
defaults:
  - /train_template@_here_
  - base
  - dataset: plb
  - method: flow
  - optimizer: adamw
  - scheduler: cosine
  - trainer: default
  - evaluation: plb_replay
  - tracker: mlflow
  - _self_
  - optional experiment: null
```

Follow PAG-SAGE's `schema/<group>` registration pattern. Each group YAML loads its schema into `@_here_` before applying values. Use `MISSING` for required fields and keep behavioral defaults in YAML. Experiment presets contain only overrides. Keep machine-specific roots in local YAML or environment variables. Resolve paths once, avoid an `eval` resolver and save the resolved configuration with each run.

## Evaluation policy

Keep two versioned profiles. **PLB replay** answers whether we reproduce a specific run. **Thesis v1** compares all methods on a common protocol. Changes to preprocessing, splits or estimators require a new protocol ID.

- PLB training uses a fixed holdout after filtering images by physical size. Its standalone [benchmark](../external/PLB/uvcgan/metrics/benchmark_data.py#L116) resamples domains and can use 160 px inputs cropped to 96 px. Confirm the protocol before comparing scores. Preserve the cached order for replay.
- The [PLB MMD² estimator](../external/PLB/uvcgan/metrics/distribution_metrics.py#L17) averages four Gaussian kernels with bandwidths 0.1, 0.2, 0.5 and 1.0. In replay, split 512 embeddings per domain into halves of 256 and average the four cross-split estimates. Do not substitute pooled MMD², FID or KID. Match the encoder and preprocessing separately for DINOv2 and CEM.
- For new experiments, group related crops by original micrograph or specimen where IDs exist. Split before augmentation. Check backgrounds and expert-annotated images for overlap. Preserve exact manifests. Keep validation for checkpoint selection separate from final reporting. If provenance is missing, document the limitation.
- Keep output diversity and image panels alongside distribution scores. A generator can ignore the source and still match the target distribution. Include a shuffled-output control to expose this limitation. Add a source-sensitive assessment or blinded expert review of structure alongside realism. Reverse translation, cycle RMSE and downstream regression are optional diagnostics.
- Define one comparable validation selection policy before comparing models. PLB's bounded MMD ranking depends on a reverse generator and regressor. Record that policy for historical runs. For a common ranking, rescore eligible checkpoints with the same forward-only rule and checkpoint budget. Report training cost, sampling cost, seeds and variability. For stochastic methods, freeze draws per source and use the same sample count.

## Tracking, tests and milestones

Start with local MLflow and a disabled tracker for tests. Keep results readable from a run directory. Store the resolved YAML, revisions, dirty state, lockfile hash, split and checkpoint identifiers, sampling settings, per-seed scores and previews. Keep private datasets and large weights outside the tracker by default. Add W&B when a shared dashboard is needed. Separate inference weights from resumable state, including optimizers, schedulers, EMA, RNGs and sampler state.

| Milestone | Acceptance test |
| --- | --- |
| 1. Skeleton | `uv sync --locked` and `just ci` work without PLB, SPIRE, GPU or dataset downloads. Compose all four typed roots and their presets. Test Just argument forwarding and rejection of unknown keys, incorrect types and incompatible methods. |
| 2. Evaluation | Compare identity and imported outputs on tiny fixtures. Test split MMD², constant-output diversity, sample order and units. Compare the real PLB run when assets are available. |
| 3. Data | Reproduce fixed crops and scale. Assert group disjointness and stable evaluation manifests across worker counts. |
| 4. First model | Test nested progress cleanup on success and interruption. Overfit a tiny CPU batch with Lightning Trainer, restore training at an epoch boundary, and compare the next update against uninterrupted training. Verify translation and scoring in separate processes. |
| 5. Study | Lock the common protocol, add a second model, run multiple seeds and export a blinded expert evaluation set. |

Use Ruff, ty and pytest in `just ci`. Keep external parity tests opt-in. Adapt PAG-SAGE's tracker protocol, typed YAML composition, test fixtures and checkpoint patterns. Include NumPy and data-worker randomness alongside Python and PyTorch. Avoid graph-specific loaders and assumptions about the number of optimizers.
