"""Build the native SPIRE bindings and render projections in worker processes."""

import importlib
import multiprocessing
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.utils.progress import track

SPIRE = Path("external/SPIRE")


def build_spire(build_dir: Path, *, workers: int) -> None:
    """Compile the pinned Python bindings without a GUI or HTTP server."""
    subprocess.run(
        [
            "cmake",
            "-S",
            str(Path(__file__).parent),
            "-B",
            str(build_dir),
            f"-DPython_EXECUTABLE={sys.executable}",
            "-DCMAKE_BUILD_TYPE=Release",
        ],
        check=True,
    )
    subprocess.run(["cmake", "--build", str(build_dir), "--parallel", str(workers)], check=True)


def _setup_worker(build_dir: Path) -> None:
    # SPIRE reads global_settings.conf relative to the process working directory.
    sys.path.insert(0, str(build_dir.resolve()))
    os.chdir(SPIRE)


def _render(parameters: dict[str, float]) -> NDArray[np.uint8]:
    """Pass the same buffer and membrane arguments as the SPIRE HTTP endpoint."""
    spirepy = importlib.import_module("spirepy")
    options = parameters.copy()
    width = int(options.pop("W"))
    height = spirepy.compute_height(options["slice_height"], options["slice_width"], width)
    membrane = [options.pop("membrane_distance"), options.pop("membrane_thickness")]

    image = np.empty((height, width), dtype=np.uint8)
    spirepy.generate_spire_image(
        image, **options, membrane=membrane, image_height=height, image_width=width, filename=""
    )

    if image.min() == image.max():
        raise ValueError("SPIRE returned a constant projection")

    return image


def render_shard(
    path: Path, *, build_dir: Path, draws: list[dict[str, float]], size: int, workers: int
) -> None:
    """Write uint8 projections to a NumPy shard in the order of the parameter draws."""
    images = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.uint8, shape=(len(draws), size, size)
    )
    # SPIRE holds the GIL during rendering. map preserves parameter order across workers.
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_setup_worker,
        initargs=(build_dir,),
    ) as pool:
        for index, image in enumerate(
            track(pool.map(_render, draws), "Generating SPIRE images", total=len(draws))
        ):
            images[index] = image
    images.flush()
    del images
