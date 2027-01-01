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

prepare *args:
    uv run python -m src.scripts.prepare "$@"

train *args:
    uv run python -m src.scripts.train "$@"

evaluate *args:
    uv run python -m src.scripts.evaluate "$@"

test-plb:
    PLB_PARITY=fixture uv run python -m pytest -s -m integration

test-plb-real:
    PLB_PARITY=real uv run python -m pytest -s -m integration
