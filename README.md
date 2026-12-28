# Unpaired Image-to-Image Translation for Parameter Estimation in Plastid Crystalline Structures

This is the repo for my master's thesis which will extend an ongoing research project at University of Warsaw (PLB Project).
The goal of the project is to learn a regressor that predicts some underlying parameters of object depicted on image.
In our case those are images done using transmission electron microscopy (TEM) of prolamellar body (PLB).

We consider the following scenario:
- we have lots of true data without true labels;
- we have a few true data samples (< 20) with manually determined "true" labels;
- we can create unlimited synthetic samples for which we know true labels.

The problem is that those synthetic samples do not look like real sample. Thus the goal
is to apply unpaired image-to-image translation between the true data and synthetic data domains.

Then we can (synth-to-real):

1) Generate synthetic samples for which we know true labels.
2) Translate them to real domain.
3) Learn regressor on such dataset.

There also exists alternative flow (real-to-synth):

1) Learn regressor on synthetic images.
2) Given real image as input to regressor:
    a) translate it to synthetic domain;
    b) run regressor on it.

The PLB project already tested this approach using CycleGAN and obtained good results.

My goal is to extend this approach by using more modern generative models such as: diffusion, normalizing flows,
flow matching, Schrodinger bridges.

To be more precise, the scope of my master's thesis does not include the regressor training itself, its inclusion
is optional and up to me. My goal is to find a way to translate synthetic to real images to produce the most
"realistic" images. The choice of this measure of realism is also to be part of my thesis though PLB project
already proposes some FID/KID-like measures as a starting point.

## Setup

Install uv and Just, then run these commands from the project root.

```bash
uv sync --locked
just install-hooks
```

To work with the upstream code, initialize the pinned submodules.

```bash
git submodule update --init --recursive
```

## Development data

`just download` requires rsync and an authenticated SSH alias named `icm`. The default
subset occupies about 3.2 GB. Run the same command to resume a transfer.

```bash
just download
just prepare --cfg job
just prepare
```

Preparation verifies the files listed in `data/raw/plb/download_manifest.json` against their SHA-256
checksums. Use `just prepare verify_checksums=false` for a faster existence check.
For a smaller synthetic subset, use a separate directory.

```bash
just download --output data/small --train 512 --validation 256
just prepare dataset.root=data/small
```

## Project layout

- [Architecture](docs/ARCHITECTURE.md) describes the planned training and evaluation workflow.
- [PLB guide](docs/PLB-GUIDE.md) walks through the research team's code.
- `external/PLB/` contains the reference implementation.
- `external/SPIRE/` contains the simulator, treated as a black box.
- `src/scripts/` contains all CLI entry points. Experiment scripts use typed Hydra schemas in `src/schema/`.
- `configs/` holds shared groups and one root YAML file per script.
