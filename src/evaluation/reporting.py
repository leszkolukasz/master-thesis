"""Save evaluation results and plot comparisons for the experiment tracker."""

from collections.abc import Mapping, Sequence
from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import pandas as pd
from loguru import logger
from matplotlib.figure import Figure
from PIL import Image, ImageDraw, ImageFont
from torchvision.transforms.functional import to_pil_image

from external.PLB.evaluation.src.plbevaluation.evaluator import EvaluationResult
from external.PLB.evaluation.src.plbevaluation.image_set import ImageSet
from src.schema.training import PreviewConfig
from src.tracking.protocol import ExperimentTracker


def preview_grid(
    image_sets: Mapping[str, ImageSet], *, rows: Sequence[str], num_samples: int
) -> Image.Image:
    """Label each row by image set and each column by position within that set.

    Unrelated sets can show different source images in the same column.
    """
    columns = min(num_samples, *(len(image_sets[row].images) for row in rows))
    height, width = image_sets[rows[0]].images.shape[-2:]
    font = ImageFont.load_default(size=14)
    labels = [row.replace("_", " ") for row in rows]
    gap = 4
    left = round(max(font.getlength(label) for label in labels)) + 24
    top = 30
    grid = Image.new(
        "RGB",
        (left + columns * (width + gap), top + len(rows) * (height + gap)),
        "white",
    )
    draw = ImageDraw.Draw(grid)

    for column in range(columns):
        center = left + column * (width + gap) + width // 2
        draw.text((center, top // 2), f"#{column + 1}", fill="black", font=font, anchor="mm")

    for index, row in enumerate(rows):
        y = top + index * (height + gap)
        draw.text((10, y + height // 2), labels[index], fill="black", font=font, anchor="lm")
        for column, image in enumerate(image_sets[row].images[:columns]):
            grid.paste(to_pil_image(image), (left + column * (width + gap), y))

    return grid


def log_previews(
    image_sets: Mapping[str, ImageSet],
    *,
    preview: PreviewConfig,
    tracker: ExperimentTracker,
    step: int,
) -> None:
    """Log one labeled image grid per configured view of the current epoch."""
    for name, rows in preview.grids.items():
        grid = preview_grid(image_sets, rows=rows, num_samples=preview.num_samples)
        tracker.log_image(grid, name=f"preview/{name}", step=step)


def log_results(
    results: list[EvaluationResult], *, tracker: ExperimentTracker, artifacts_dir: Path
) -> None:
    """Write one CSV row per score and send the table and plots to the active tracker."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_path = artifacts_dir / "results.csv"
    scores = pd.DataFrame([asdict(result) for result in results])
    scores.to_csv(results_path, index=False)
    logger.info("Saved {} scores to {}", len(scores), results_path)
    tracker.log_artifact(str(results_path))

    if tracker.run_id is None:
        return

    comparisons = scores.groupby(["evaluation", "reference", "metric"], sort=False)
    for index, (_, comparison) in enumerate(comparisons, start=1):
        tracker.log_image(plot_comparison(comparison), name=f"comparison_{index:02d}")


def plot_comparison(comparison: pd.DataFrame) -> Image.Image:
    """Plot one metric with bars grouped by candidate and colored by extractor."""
    first = comparison.iloc[0]
    scores = comparison.pivot(index="candidate", columns="extractor", values="value")
    scores = scores.loc[comparison["candidate"].unique(), comparison["extractor"].unique()]

    n_extractors = len(scores.columns)
    group_height = 0.25 + 0.32 * n_extractors
    figure = Figure(figsize=(10, 1.4 + group_height * len(scores)), layout="constrained")
    metric = first["metric"].replace("_", " ").capitalize().replace("mmd", "MMD²")
    reference = first["reference"].replace("_", " ")
    figure.suptitle(
        f"{metric}   ·   {first['evaluation']}   /   reference: {reference}",
        color="#203349",
        fontweight="bold",
    )
    axis = figure.subplots()
    axis.set_yticks(range(len(scores)), labels=scores.index.str.replace("_", " "))
    axis.invert_yaxis()

    axis.set_prop_cycle(color=["#24658B", "#D77934", "#278579", "#8960A3", "#B74961", "#817542"])
    bar_spacing = 0.67 / n_extractors
    for index, (extractor, values) in enumerate(scores.items()):
        offset = (index - (n_extractors - 1) / 2) * bar_spacing
        positions = [row + offset for row in range(len(scores))]
        bars = axis.barh(positions, values, height=0.82 * bar_spacing, label=extractor)
        axis.bar_label(bars, fmt="%.4g", padding=5, fontsize=9)

    axis.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1), ncols=min(n_extractors, 5), frameon=False
    )
    axis.set_axisbelow(True)
    axis.grid(axis="x", color="#E4EAF0", linewidth=0.8)
    axis.axvline(0, color="#64748B", linewidth=0.8)
    axis.margins(x=0.18, y=0.03)
    axis.spines[:].set_visible(False)
    axis.tick_params(length=0, pad=6, colors="#364A60")

    with BytesIO() as buffer:
        figure.savefig(buffer, format="png", dpi=140)
        with Image.open(buffer) as image:
            return image.convert("RGB")
