# AGENTS.md

## Start of a session

1. Read [README.md](README.md) for the project overview and repository layout.
2. Read [PRODUCT.md](PRODUCT.md) for the thesis scope.

## Research notes in Obsidian

For additional context on GRANA project, SPIRE and model architectures you can:

- Find project notes in the [thesis folder](</media/whistleroosh/Universal/30-39 Wiedza/31 Notatki/Obsidian/02 - Projekty/Praca magisterska/>)
- Start literature searches with the [paper index by topic](</media/whistleroosh/Universal/30-39 Wiedza/31 Notatki/Obsidian/02 - Projekty/Praca magisterska/Papery.md>)

`Papery.md` uses Dataview. When reading from disk, search [source notes](</media/whistleroosh/Universal/30-39 Wiedza/31 Notatki/Obsidian/04 - Źródła/>) for
`goal/thesis/masters` and follow the topic filters in the index.

## Execution rules

- Use the user's language in chat. Write code, documentation, and commit messages in English.
- **Never commit or push without explicit approval.**

## PAG-SAGE is the implementation standard

- Before implementing or changing a component, inspect the corresponding code, call sites,
  configuration and tests in [PAG-SAGE](../pag-sage/). Read its [agent rules](../pag-sage/AGENTS.md).
- Treat existing design choices as intentional. Reuse matching implementations and preserve
  their behavior, module boundaries and public APIs. Do not silently simplify them.
- Follow explicit thesis decisions such as Lightning Trainer and separate Hydra entry points.
  If a pattern cannot transfer directly, explain the constraint and the necessary adaptation.

## Reusing PLB code

- In thesis code and tests, import PLB modules through `external.PLB.*` consistently, including
  installed workspace packages. For example, use
  `from external.PLB.evaluation.src.plbevaluation.perturbations import gaussian_blur, gaussian_noise`.
  Avoid mixing import paths for the same module. Python can load separate copies of its classes
  and module-level state. Inside PLB itself, keep package-local imports independent of the thesis.
- Prefer importing self-contained PLB implementations. If useful logic is embedded in a
  dataset or training loop, you may extract it into a reusable function on the user's PLB
  branch. Check the active branch first and keep shared branches such as `main` untouched.
- Keep PLB changes minimal and backward compatible. Preserve existing defaults and verify
  behavior before and after extraction, including random draws and numerical conventions.
- Use a thin typed adapter in `src/integrations/plb/` when the interfaces differ. Keep independent
  implementations where the thesis studies the method itself or needs different behavior.
- Preserve local submodule edits. The rule against committing or pushing without explicit
  approval also applies to PLB and updates to the parent repository's submodule pointer.

## Development

- Read [the architecture plan](docs/ARCHITECTURE.md) when working on infrastructure.
- Keep upstream code in `external/` separate from thesis code. Preserve local submodule edits.
- Use Python 3.12, uv and Just. Keep `uv.lock` in sync with `pyproject.toml`.
- Check the standard library and installed packages before writing a utility. Ask before adding
  a dependency to `pyproject.toml`.

## Code quality

- Separate logical blocks with a blank line. Keep related statements together and leave visual
  space between setup, validation, processing and output.
- Use Loguru for status messages, warnings and diagnostics in all scripts. Prefer
  `logger.info("Checked {} files", count)` over `print()`. Route logs through the shared Rich
  console when a progress display is active.
- Type function signatures, class attributes and complex assignments. Use Python 3.12 generics
  to preserve types. Isolate unavoidable `Any` at library boundaries and explain it inline.
- Annotate direct tensor inputs and outputs with `jaxtyping` and apply `@runtime_check` from
  `src.utils.typecheck`. Enable checks through `configure_runtime_typecheck(config.typecheck)`.
  Validate critical shapes and dtypes inside containers explicitly, especially when assembling
  images and labels.
- For multiple distinct return values, use a dataclass or `TypedDict` with named fields.
  Use protocols to describe interfaces shared by implementations.
- Use keyword arguments when constructing project classes with multiple arguments. Always
  name fields when constructing dataclasses and Pydantic models. Keep third-party calls
  idiomatic. Apply this at call sites without changing constructor signatures.
- For ordinary functions, pass obvious inputs positionally and name options at the call site.
- For functions with more than three parameters, make options keyword-only with `*` or group
  related settings in a typed dataclass. Avoid forwarding untyped `**kwargs`.
- Choose names that make sense at the point of use. Include units for physical quantities
  and specify what a count or index refers to. Prefer `pixels_per_nm`, `n_files` and
  `n_images_per_file` over `density`, `count` and `rows`. Keep clear metadata field names
  instead of introducing shorter, ambiguous aliases.
- Keep related functions and classes in one module. Split it into separate files only when
  its size makes it difficult to read or navigate. For example, keep cropping and normalization
  as separate functions in `transforms.py` while the module is small.
- Reserve comments for non-obvious decisions and constraints.

## Documentation and docstrings

- Write for someone reading the project for the first time. Open each section or docstring
  with what the reader can do or what the component does and why. A heading or class name
  alone rarely explains its purpose.
- Introduce concepts in the order the reader needs them. Define an image set before describing
  sampled and derived sets. Show where the sets in an example come from before comparing them.
- Explain the general behavior first, then show a concrete example. Keep the same example
  across related sections so the reader can follow the data from input to result.
- Keep the README focused on using the project and ARCHITECTURE.md on how the parts fit
  together. Link to the YAML or name the setting that controls a behavior. Keep configurable
  values and model-specific choices in examples. Use `--help` and `--cfg job` for current options.
- Use short sentences and plain language. Cut repetition while keeping the context needed
  to understand the next step. Use tables for comparisons and commands for actions.
- Make docstrings useful at the call site. Explain what goes in, what comes out and any
  behavior a caller might miss. For example, describe which samples a dataset filters out
  and which transforms it applies before returning an image.
- Write concise Google-style docstrings for public APIs, protocols, models and subtle contracts.
  Document public parameters in signature order and explain relevant shapes, units, ordering,
  mutations and failure modes. Skip obvious helpers and self-explanatory config schemas.

## Experiments and configuration

- Keep all CLI entry points in `src/scripts/` and run them via `uv run python -m src.scripts.<module>` in the Justfile.
- Give each experiment script its own typed Hydra root and Just recipe. Keep behavioral defaults
  in `configs/*.yaml` and mark required schema fields with `MISSING`. Only structural defaults
  such as empty containers and optional fields belong in schemas. Keep constants in code.
- Keep `register_configs()` idempotent so tests can rebuild Hydra's config store.
  Pass components only their own typed settings.
- Keep models and metrics independent of Lightning. Use Lightning Trainer for training and
  share the nested Rich display across scripts and callbacks.

## Verification

- Use `uv sync` to install dependencies. Run `just format` and `just ci` before presenting code
  changes. Use `just check` for ty and `just test` for pytest during development.
- Keep tests deterministic and offline. Seed random sampling and use tiny local fixtures.
  Run ICM downloads and full dataset validation separately.
- If a change makes documentation stale, flag the affected files and suggest corrections.
  Ask before editing documentation outside the requested scope.
- If a project-specific misunderstanding causes a mistake, ask whether to record the lesson here.
