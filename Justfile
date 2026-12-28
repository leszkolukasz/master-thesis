set positional-arguments

# Expose the pinned source without installing PLB’s conflicting torch requirements.
export PYTHONPATH := justfile_directory() / "external/PLB/regression/src" + ":" + env("PYTHONPATH", "")

format:
    uv run ruff check --fix .
    uv run ruff format .

check:
    uv run ty check

test:
    uv run python -m pytest

ci:
    uv run ruff check .
    uv run ruff format --check .
    just check
    just test

install-hooks:
    git config core.hooksPath .githooks

download *args:
    uv run python -m src.scripts.download_plb "$@"

prepare *args:
    uv run python -m src.scripts.prepare "$@"

test-plb:
    PLB_PARITY=fixture uv run python -m pytest -s tests/data/test_plb_parity.py -m integration

test-plb-real:
    PLB_PARITY=real uv run python -m pytest -s tests/data/test_plb_parity.py -m integration
