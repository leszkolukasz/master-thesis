set positional-arguments

format:
    uv run ruff check --fix . external/PLB/evaluation
    uv run ruff format . external/PLB/evaluation

check:
    uv run ty check

test:
    uv run python -m pytest

# GitHub runners have no access to the private PLB submodule.
ci-public:
    uv lock --check
    uv run --locked --only-group dev ruff check .
    uv run --locked --only-group dev ruff format --check .

ci:
    uv run ruff check . external/PLB/evaluation
    uv run ruff format --check . external/PLB/evaluation
    just check
    just test

install-hooks:
    git config core.hooksPath .githooks

download *args:
    uv run python -m src.scripts.download_plb "$@"

generate_spire *args:
    uv run python -m src.scripts.generate_spire "$@"

# Prepare a frozen split for train and evaluate. All three accept manifest_name=...
prepare *args:
    uv run python -m src.scripts.prepare "$@"

# Evaluate a preset, e.g. just evaluate preset=checkpoint checkpoint.run_id=RUN_ID
evaluate *args:
    uv run python -m src.scripts.evaluate "$@"

test-plb:
    PLB_PARITY=fixture uv run python -m pytest -s tests/data/test_plb_parity.py tests/test_mmd_parity.py tests/test_plb_extractors.py -m integration

test-plb-real:
    PLB_PARITY=real uv run python -m pytest -s tests/data/test_plb_parity.py tests/test_mmd_parity.py tests/test_plb_extractors.py -m integration

# Train a task, e.g. just train task=uvcgan tracker=mlflow
train *args:
    uv run python -m src.scripts.train "$@"
