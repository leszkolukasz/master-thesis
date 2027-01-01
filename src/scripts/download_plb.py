"""Download the PLB development set from ICM.

Run from the thesis root with an authenticated SSH alias:
    just download
    just download --output data/small --train 512 --validation 256

Both sizes select the first N rows of shard 0 in separate SPIRE datasets.
All experimental images and backgrounds are copied with their original CSVs.
Repeat the same command to resume. Use another output path to change sizes.
"""

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from hydra import compose, initialize
from loguru import logger

from src.schema import register_configs
from src.schema.data import DatasetConfig
from src.utils.files import write_json
from src.utils.hydra import typed_config


def dataset_config(name: str) -> DatasetConfig:
    """Read the paths for a local or remote PLB dataset from its Hydra preset."""
    register_configs()
    with initialize(config_path="../../configs"):
        config = compose(config_name="prepare", overrides=[f"dataset={name}"])
        return typed_config(config.dataset, DatasetConfig)


SSH = ["ssh", "-o", "BatchMode=yes"]


def fetch_array(
    host: str,
    *,
    root: Path,
    source: str,
    path: Path,
    count: int,
    shape: tuple[int, ...],
    dtype: str,
) -> None:
    """Download the first count rows of a remote NumPy array, resuming partial transfers."""
    expected = (count, *shape)

    if path.exists():
        array = np.load(path, mmap_mode="r")
        if array.shape == expected and array.dtype == dtype:
            return

        raise ValueError(f"{path} has a different layout. Use a fresh --output directory.")

    logger.info("Downloading {}/{} ({} rows)", source, path.name, count)
    remote = f"{root}/{source}/{path.name}"

    # Both ICM datasets use NumPy v1 files with 128-byte headers.
    size = count * int(np.prod(shape)) * np.dtype(dtype).itemsize
    temp = path.with_suffix(".npy.part")

    header = io.BytesIO(subprocess.check_output([*SSH, host, f"head -c 128 {remote}"]))
    if np.lib.format.read_magic(header) != (1, 0):
        raise ValueError(f"Unexpected NPY version in {remote}")

    original, fortran, kind = np.lib.format.read_array_header_1_0(header)
    if original != (100_000, *shape) or fortran or kind != dtype or header.tell() != 128:
        raise ValueError(f"Unexpected NPY format in {remote}")

    local = io.BytesIO()
    np.lib.format.write_array_header_1_0(
        local, {"shape": expected, "descr": dtype, "fortran_order": False}
    )

    if not temp.exists():
        temp.write_bytes(local.getvalue())

    with temp.open("rb+") as out:
        if out.read(local.tell()) != local.getvalue():
            raise ValueError(f"Different partial file {temp}. Use a fresh --output directory.")

        done = out.seek(0, 2) - local.tell()
        if not 0 <= done <= size:
            raise ValueError(f"Invalid partial file {temp}")

        if done < size:
            cmd = (
                f"dd if={remote} bs=1M iflag=skip_bytes,count_bytes "
                f"skip={128 + done} count={size - done} status=none"
            )
            subprocess.run([*SSH, host, cmd], stdout=out, check=True)

    if temp.stat().st_size != local.tell() + size:
        raise OSError(f"Incomplete transfer from {remote}")
    temp.replace(path)


def synthetic(host: str, *, root: Path, source: str, dest: Path, count: int) -> None:
    """Download matching SPIRE projections and labels and write metadata for the subset."""
    dest.mkdir(parents=True, exist_ok=True)
    meta = json.loads(subprocess.check_output([*SSH, host, f"cat {root}/{source}/metadata.json"]))

    fetch_array(
        host,
        root=root,
        source=source,
        path=dest / "images_0.npy",
        count=count,
        shape=(400, 400),
        dtype="|u1",
    )
    fetch_array(
        host,
        root=root,
        source=source,
        path=dest / "params_0.npy",
        count=count,
        shape=(6,),
        dtype="<f4",
    )

    meta.update(n_files=1, n_images_per_file=count)
    write_json(dest / "metadata.json", meta)


def photos(host: str, dest: Path, *, root: Path, folder: str, images: str, csv_name: str) -> int:
    """Download TEM crops or backgrounds and verify that the files match the metadata."""
    dest.mkdir(parents=True, exist_ok=True)
    remote = f"{host}:{root}/{folder}"

    for source, target in [(images + "/", "images/"), (csv_name, "metadata.csv")]:
        subprocess.run(
            [
                "rsync",
                "-rt",
                "--partial-dir=.rsync-partial",
                "-e",
                " ".join(SSH),
                f"{remote}/{source}",
                f"{dest}/{target}",
            ],
            check=True,
        )

    with (dest / "metadata.csv").open(newline="", encoding="utf-8-sig") as file:
        names = [row["filename"] for row in csv.DictReader(file)]

    actual = {p.name for p in (dest / "images").iterdir() if p.is_file()}
    if not names or len(names) != len(actual) or set(names) != actual:
        raise ValueError(f"{folder}: images and metadata.csv disagree")

    return len(names)


def main() -> None:
    remote = dataset_config("plb")
    local = dataset_config("plb_dev")

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="icm", help="SSH alias (default: icm)")
    parser.add_argument("--output", type=Path, default=local.root)
    parser.add_argument("--train", type=int, default=10_000)
    parser.add_argument("--validation", type=int, default=2048)
    args = parser.parse_args()

    if not all(1 <= n <= 100_000 for n in (args.train, args.validation)):
        parser.error("Choose between 1 and 100000 rows per source (first shard).")

    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=True)

    # Preserve the original CLI aliases without assigning experimental splits.
    sizes = {
        "dataset_03_20260706_N1000000": args.train,
        "dataset_03_20260703_N100000": args.validation,
    }
    sources = {
        "experimental": (
            str(remote.experimental_images.parent),
            remote.experimental_images.name,
            remote.experimental_metadata.name,
        ),
        "backgrounds": (
            str(remote.background_images.parent),
            remote.background_images.name,
            remote.background_metadata.name,
        ),
    }

    for name, count in sizes.items():
        source = str(remote.synthetic_root / name)
        path = local.synthetic_root / name
        synthetic(args.host, root=remote.root, source=source, dest=dest / path, count=count)

    for name, (folder, images, csv_name) in sources.items():
        logger.info("Syncing {}...", name)
        count = photos(
            args.host,
            dest / name,
            root=remote.root,
            folder=folder,
            images=images,
            csv_name=csv_name,
        )
        logger.info("{} images verified", count)

    logger.info("PLB development data ready in {}", dest)


if __name__ == "__main__":
    main()
