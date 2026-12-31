"""Publish full evaluation results and compact comparisons."""

from dataclasses import asdict
from io import BytesIO
from pathlib import Path

import pandas as pd
from loguru import logger
from matplotlib.figure import Figure
from PIL import Image

from external.PLB.evaluation.src.plbevaluation.evaluator import EvaluationResult
from src.tracking.protocol import ExperimentTracker


def log_results(
    results: list[EvaluationResult], *, tracker: ExperimentTracker, artifacts_dir: Path
) -> None:
    """Save all scores in evaluation order and plot candidates on comparable scales."""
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
    """Group extractor scores by candidate on a shared scale for one metric."""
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
