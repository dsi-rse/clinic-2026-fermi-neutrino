"""Tables and figures for the optical + instance vs. charge-only comparison.

The numbers come from small CSV files in ``output/optical_comparison/``. They
were collected from the saved checkpoints, TensorBoard logs and evaluation
JSON files on the cluster, so the notebook can be re-run without GPU access.

Typical use in a notebook::

    from utils import optical_comparison as oc
    results = oc.load_results()
    oc.plot_test_scores(results)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.figure import Figure

RESULTS_DIR = Path(__file__).resolve().parents[2] / "output" / "optical_comparison"
EPOCH_STEPS = 6208  # training steps per epoch
LAST_EPOCHS = 10  # window for "average of the last 10 epochs"
SPIKE_STEP = 223_949  # loss spike on the discarded segment (see plot_instability)
KILL_STEP = 225_799  # last logged step before node k003 was killed
RESTART_STEP = 186_249  # checkpoint we restarted from
SPIKE_YMAX = 36.0  # leaves room for the spike label above the peak
NORMAL_LOSS = -3.0  # typical training loss away from the spike
LOW_QUANTILE = 0.02  # trims early-epoch outliers from the validation y-axis

INK = "#0b0b0b"
MUTED = "#52514e"
BLUE = "#2a78d6"
RED = "#d33c2f"
GREY = "#8d8c85"
ORANGE = "#e08a00"
GROUP_COLORS = {"charge only": GREY, "charge + light": ORANGE}

_FILES = {
    "scores": "test_scores.csv",
    "curves": "validation_curves.csv",
    "loss": "training_loss.csv",
    "agreement": "test_score_agreement.csv",
    "ablation": "light_ablation.csv",
}
_METRICS = [
    ("semantic_acc", "Labeling accuracy", "higher is better"),
    ("ari_all_hits", "Grouping (adjusted Rand, 0-1)", "higher is better"),
    ("filter_acc", "Filter accuracy", "higher is better"),
    ("event_acc", "Event accuracy", "higher is better"),
]


def load_results(results_dir: Path | None = None) -> dict[str, pd.DataFrame]:
    """Load every results table behind the figures.

    Args:
        results_dir: Folder with the CSV files. Defaults to
            ``output/optical_comparison``.

    Returns:
        Dict of DataFrames keyed ``scores``, ``curves``, ``loss``,
        ``agreement`` and ``ablation``.
    """
    root = Path(results_dir) if results_dir is not None else RESULTS_DIR
    return {key: pd.read_csv(root / name) for key, name in _FILES.items()}


def run_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """List each scored checkpoint with the settings that matter.

    Args:
        results: Output of ``load_results``.

    Returns:
        One row per checkpoint file: owner, light on/off, neighbor setting K,
        number of input features and checkpoint path.
    """
    cols = ["label", "owner", "light", "k_pmt", "in_features", "checkpoint"]
    table = results["scores"][cols].copy()
    table["light"] = table["light"].map({True: "on", False: "off"})
    return table.rename(columns={"k_pmt": "K", "in_features": "features"})


def score_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Test-split scores per checkpoint, in percent (grouping on a 0-1 scale).

    Args:
        results: Output of ``load_results``.

    Returns:
        Table with labeling, filter and event accuracy and the adjusted Rand
        score of the grouping head.
    """
    cols = ["label", "semantic_acc", "ari_all_hits", "filter_acc", "event_acc"]
    table = results["scores"][cols].set_index("label")
    for col in ("semantic_acc", "filter_acc", "event_acc"):
        table[col] = (table[col] * 100).round(2)
    table["ari_all_hits"] = table["ari_all_hits"].round(3)
    return table.rename(
        columns={
            "semantic_acc": "labeling acc %",
            "ari_all_hits": "grouping ARI",
            "filter_acc": "filter acc %",
            "event_acc": "event acc %",
        }
    )


def baseline_range(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Min and max of each metric over all charge-only checkpoint files.

    Args:
        results: Output of ``load_results``.

    Returns:
        Table with the charge-only minimum and maximum, plus our light run.
    """
    scores = results["scores"]
    base = scores[scores["group"] == "charge only"]
    ours = scores[scores["label"].str.startswith("our light run")].iloc[0]
    keys = [key for key, _, _ in _METRICS]
    return pd.DataFrame(
        {
            "charge-only min": base[keys].min(),
            "charge-only max": base[keys].max(),
            "our light run": ours[keys].astype(float),
        }
    )


def plot_test_scores(results: dict[str, pd.DataFrame]) -> Figure:
    """Dot plot of test scores, one panel per question the model answers.

    Args:
        results: Output of ``load_results``.

    Returns:
        Figure with one panel per metric; rows are checkpoint files.
    """
    scores = results["scores"].iloc[::-1].reset_index(drop=True)
    fig, axes = plt.subplots(1, len(_METRICS), figsize=(15, 5), sharey=True)
    for ax, (key, title, _) in zip(axes, _METRICS, strict=True):
        colors = scores["group"].map(GROUP_COLORS)
        ax.scatter(scores[key], scores.index, c=colors, s=70, edgecolor=INK, zorder=3)
        ax.set_title(title, fontsize=11, color=INK)
        ax.grid(axis="x", alpha=0.3)
        ax.tick_params(labelsize=9)
    axes[0].set_yticks(scores.index, scores["label"])
    fig.suptitle(
        "Test split, one dot per checkpoint file (each panel has its own x-axis range). "
        "Grey = charge only, orange = charge + light.",
        x=0.01,
        ha="left",
        fontsize=12,
        color=INK,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def last10_summary(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Average +/- std over the last 10 validation epochs for each run.

    Args:
        results: Output of ``load_results``.

    Returns:
        Table of mean and std for labeling accuracy and grouping score.
    """
    curves = results["curves"]
    rows = []
    for run, grp in curves.groupby("run"):
        tail = grp.sort_values("epoch").tail(LAST_EPOCHS)
        rows.append(
            {
                "run": run,
                "epochs logged": len(grp),
                "labeling acc % (last 10)": f"{tail.semantic_acc.mean() * 100:.1f}"
                f" +/- {tail.semantic_acc.std(ddof=0) * 100:.1f}",
                "grouping ARI (last 10)": f"{tail.ari.mean():.3f}"
                f" +/- {tail.ari.std(ddof=0):.3f}",
            }
        )
    return pd.DataFrame(rows).set_index("run")


def plot_validation_curves(results: dict[str, pd.DataFrame]) -> Figure:
    """Validation score per epoch for labeling and grouping.

    Args:
        results: Output of ``load_results``.

    Returns:
        Two-panel figure. Light runs are orange, charge-only runs grey, and
        our two runs are drawn thicker.
    """
    curves = results["curves"]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (key, title) in zip(
        axes,
        [("semantic_acc", "Labeling accuracy"), ("ari", "Grouping (adjusted Rand)")],
        strict=True,
    ):
        for run, grp in curves.groupby("run"):
            light = "light" in run
            ours = run.startswith("our")
            ax.plot(
                grp.epoch,
                grp[key],
                color=ORANGE if light else GREY,
                lw=2.4 if ours else 1.1,
                alpha=1.0 if ours else 0.7,
                label=run if ours else None,
            )
        ax.set_title(f"Validation {title.lower()}", fontsize=11, color=INK)
        ax.set_xlabel("epoch", color=MUTED)
        ax.grid(alpha=0.3)
        ax.set_ylim(curves[key].quantile(LOW_QUANTILE), None)
    axes[0].plot([], [], color=GREY, lw=1.1, label="other people's charge-only runs")
    axes[0].plot([], [], color=ORANGE, lw=1.1, label="other people's light runs")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.text(
        0.01,
        0.0,
        "Lines that leave the bottom of a panel are epochs where a run's score "
        "collapsed (Mehwish and Mia runs); the axis is cut to keep the usual range visible.",
        fontsize=8.5,
        color=MUTED,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    return fig


def plot_instability(results: dict[str, pd.DataFrame]) -> Figure:
    """Training loss of our light run, including the discarded spiking segment.

    Args:
        results: Output of ``load_results``.

    Returns:
        Figure with the kept run in blue and the discarded segment in red.
    """
    loss = results["loss"]
    kept = loss[~loss["discarded_segment"]].sort_values("step")
    dropped = loss[loss["discarded_segment"]].sort_values("step")
    fig, ax = plt.subplots(figsize=(13, 5.5))
    ax.plot(kept.step / EPOCH_STEPS, kept.loss, color=BLUE, lw=0.8, alpha=0.6)
    ax.plot(dropped.step / EPOCH_STEPS, dropped.loss, color=RED, lw=1.3)
    notes = [
        (SPIKE_STEP, dropped.loss.max(), "Loss spikes (normal level is about -3)"),
        (KILL_STEP, dropped.loss.iloc[-1], "Node k003 killed about 17 min later"),
        (RESTART_STEP, NORMAL_LOSS, "Restarted from this checkpoint"),
    ]
    for step, height, text in notes:
        ax.annotate(
            text,
            xy=(step / EPOCH_STEPS, height),
            xytext=(step / EPOCH_STEPS - 12, height + 3),
            fontsize=10,
            color=INK,
            arrowprops={"arrowstyle": "->", "color": INK},
        )
    ax.set_xlabel("epoch", color=MUTED)
    ax.set_ylabel("training loss (lower is better)", color=MUTED)
    ax.set_title(
        "Blue: run we kept. Red: segment we discarded after the kill.",
        loc="left",
        fontsize=11,
        color=INK,
    )
    ax.set_ylim(None, SPIKE_YMAX)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def ablation_table(results: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Labeling accuracy of light-trained checkpoints with the light removed.

    Args:
        results: Output of ``load_results``.

    Returns:
        Accuracy per checkpoint and condition, from 40 test batches.
    """
    table = results["ablation"].pivot_table(
        index="checkpoint", columns="condition", values="semantic_acc_pct"
    )
    return table[["normal", "zero_pmt_ophit", "skip_optical"]].rename(
        columns={
            "normal": "normal",
            "zero_pmt_ophit": "light inputs zeroed",
            "skip_optical": "optical branch skipped",
        }
    )
