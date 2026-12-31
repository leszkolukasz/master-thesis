set positional-arguments

format:
    uv run ruff check --fix . external/PLB/evaluation
    uv run ruff format . external/PLB/evaluation

check:
    uv run ty check

test:
    uv run python -m pytest

ci:
    uv run ruff check . external/PLB/evaluation
    uv run ruff format --check . external/PLB/evaluation
    just check
    just test

install-hooks:
    git config core.hooksPath .githooks

download *args:
    uv run python -m src.scripts.download_plb "$@"

prepare *args:
    uv run python -m src.scripts.prepare "$@"

evaluate *args:
    uv run python -m src.scripts.evaluate "$@"

test-plb:
    PLB_PARITY=fixture uv run python -m pytest -s tests/data/test_plb_parity.py tests/test_mmd_parity.py tests/test_plb_extractors.py -m integration

test-plb-real:
    PLB_PARITY=real uv run python -m pytest -s tests/data/test_plb_parity.py tests/test_mmd_parity.py tests/test_plb_extractors.py -m integration
