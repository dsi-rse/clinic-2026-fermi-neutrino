"""Per-hit performance of NuGraph3 from an inference dump.

These helpers back ``notebooks/evaluate_inference_dump.ipynb``. They read the
HDF5 table written by ``scripts/test.py`` (run through ``slurm/test.sbatch``) and
compute and draw the semantic and filter metrics. The plotting functions return
the figure without closing it, so a notebook displays it.

Typical use in a notebook::

    from utils import inference_metrics as im
    pred = im.load_hits(INFER_H5)
    classes = im.semantic_classes(pred)
    pred = im.add_derived_columns(pred, classes)
    sig = pred[pred["signal"]]
    im.per_class_summary(sig, classes)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn import metrics

BACKGROUND = "background"  # semantic label of hits the filter removes
FILTER_THRESHOLD = 0.5
MIN_OUTCOMES = 2  # a ROC curve needs both correct and incorrect hits
BINS = np.linspace(0, 1, 11)


def load_hits(path: Path | str) -> pd.DataFrame:
    """Read the per-hit table of an inference dump.

    ``test.py`` concatenates one table per event, so the row index repeats; it
    is reset to be unique.

    Args:
        path: The HDF5 file written by ``scripts/test.py``.

    Returns:
        One row per hit.
    """
    return pd.read_hdf(path, key="hits").reset_index(drop=True)


def semantic_classes(pred: pd.DataFrame) -> list[str]:
    """Return the semantic classes in NuGraph's order, without background."""
    return [c for c in pred["y_semantic"].cat.categories if c != BACKGROUND]


def add_derived_columns(pred: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Add the columns the metrics are computed from.

    ``signal`` marks hits with a real semantic label (everything semantic is
    restricted to those), ``isgood`` a correct prediction, ``conf`` the
    probability of the predicted class, ``true_prob`` the probability of the
    true class (NaN for background) and ``ratio_2nd`` the second-best over the
    best probability.

    Args:
        pred: The table from :func:`load_hits`; modified in place.
        classes: Semantic classes from :func:`semantic_classes`.

    Returns:
        The same table with the extra columns.
    """
    truth = pred["y_semantic"].astype(str)
    guess = pred["x_semantic"].astype(str)
    pred["signal"] = truth != BACKGROUND
    pred["isgood"] = (truth == guess) & pred["signal"]

    probs = pred[classes].to_numpy()
    pred["conf"] = probs.max(axis=1)
    true_idx = (
        truth.map({c: i for i, c in enumerate(classes)})
        .fillna(0)
        .astype(int)
        .to_numpy()
    )
    pred["true_prob"] = np.where(
        pred["signal"], probs[np.arange(len(pred)), true_idx], np.nan
    )
    ordered = np.sort(probs, axis=1)
    pred["ratio_2nd"] = ordered[:, -2] / ordered[:, -1]
    return pred


def per_class_summary(sig: pd.DataFrame, classes: list[str]) -> pd.DataFrame:
    """Return true hits, predicted hits, efficiency and purity per class.

    Efficiency is the fraction of true hits of a class that were labelled with
    it; purity the fraction of hits labelled with it that really are of it.
    Classes with no hits give NaN.
    """
    truth = sig["y_semantic"].astype(str)
    guess = sig["x_semantic"].astype(str)
    rows = []
    for c in classes:
        n_true = (truth == c).sum()
        n_pred = (guess == c).sum()
        n_both = ((truth == c) & (guess == c)).sum()
        rows.append(
            {
                "class": c,
                "true hits": n_true,
                "predicted hits": n_pred,
                "efficiency": n_both / n_true if n_true else np.nan,
                "purity": n_both / n_pred if n_pred else np.nan,
            }
        )
    return pd.DataFrame(rows).set_index("class")


def plot_abundance(sig: pd.DataFrame, classes: list[str]) -> Figure:
    """Bar chart of the true and predicted share of each class."""
    true_frac = (
        sig["y_semantic"]
        .astype(str)
        .value_counts(normalize=True)
        .reindex(classes)
        .fillna(0)
    )
    pred_frac = (
        sig["x_semantic"]
        .astype(str)
        .value_counts(normalize=True)
        .reindex(classes)
        .fillna(0)
    )
    pos = np.arange(len(classes))
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(pos - 0.2, true_frac, width=0.4, label="true")
    ax.bar(pos + 0.2, pred_frac, width=0.4, label="predicted")
    ax.set_xticks(pos, classes)
    ax.set_ylabel("fraction of signal hits")
    ax.set_title("abundance of categories in dataset")
    ax.legend()
    return fig


def _step_hist(ax: Axes, values: pd.Series, label: str, normalise: bool = True) -> None:
    """Draw one outline histogram on ``ax``, skipping an empty series."""
    if len(values):
        weights = np.full(len(values), 1 / len(values)) if normalise else None
        ax.hist(values, bins=BINS, weights=weights, histtype="step", label=label)


def plot_confidence_by_class(sig: pd.DataFrame, classes: list[str]) -> Figure:
    """Histogram of the confidence of the predicted class, one line per class."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in classes:
        _step_hist(ax, sig.loc[sig["x_semantic"].astype(str) == c, "conf"], c)
    ax.set_xlabel("confidence (probability of predicted class)")
    ax.set_ylabel("fraction of entries")
    ax.set_title("predicted score per hit, by predicted class")
    ax.legend()
    return fig


def plot_score_distributions(sig: pd.DataFrame) -> Figure:
    """Probability of the true and predicted class for right and wrong hits.

    The left panel is a count on a log axis, the right a normalised fraction.
    """
    good, bad = sig[sig["isgood"]], sig[~sig["isgood"]]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, log in zip(axes, (True, False)):
        for values, label in (
            (good["true_prob"], "correct"),
            (bad["true_prob"], "incorrect, true class"),
            (bad["conf"], "incorrect, predicted class"),
        ):
            _step_hist(ax, values, label, normalise=not log)
        ax.set_xlabel("probability")
        ax.set_ylabel("hit count" if log else "fraction of entries")
        if log:
            ax.set_yscale("log")
        ax.legend()
    axes[0].set_title("score per hit")
    return fig


def plot_ratio_second_best(sig: pd.DataFrame) -> Figure:
    """Histogram of p(2nd best) / p(best) for correct and incorrect hits."""
    fig, ax = plt.subplots(figsize=(8, 4))
    _step_hist(ax, sig.loc[sig["isgood"], "ratio_2nd"], "correct")
    _step_hist(ax, sig.loc[~sig["isgood"], "ratio_2nd"], "incorrect")
    ax.set_xlabel("p(2nd best) / p(best)")
    ax.set_ylabel("fraction of entries")
    ax.set_title("ratio of score for top 2 categories per hit")
    ax.legend()
    return fig


def _plot_roc(ax: Axes, frame: pd.DataFrame, label: str) -> None:
    """Add one ROC curve of correctness against confidence to ``ax``."""
    if frame["isgood"].nunique() < MIN_OUTCOMES:
        print(f"skipping ROC for {label}: needs both correct and incorrect hits")
        return
    fpr, tpr, _ = metrics.roc_curve(frame["isgood"], frame["conf"])
    ax.plot(fpr, tpr, label=f"{label} (AUC {metrics.auc(fpr, tpr):.2f})")


def plot_roc_by_class(sig: pd.DataFrame, classes: list[str]) -> Figure:
    """ROC of "is the prediction correct" against confidence, overall and per class."""
    fig, ax = plt.subplots(figsize=(6, 5))
    _plot_roc(ax, sig, "all")
    for c in classes:
        _plot_roc(ax, sig[sig["y_semantic"].astype(str) == c], c)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC of correctness vs. confidence")
    ax.legend(loc="lower right")
    return fig


def confusion_matrices(
    sig: pd.DataFrame, classes: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the efficiency and purity confusion matrices by hit.

    Efficiency normalises each true class (row) to 1, purity each assigned
    label (column) to 1. Classes with no hits give NaN.
    """
    counts = pd.crosstab(sig["y_semantic"].astype(str), sig["x_semantic"].astype(str))
    counts = counts.reindex(index=classes, columns=classes, fill_value=0)
    efficiency = counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0)
    purity = counts.div(counts.sum(axis=0).replace(0, np.nan), axis=1)
    return efficiency, purity


def plot_confusion_matrices(
    efficiency: pd.DataFrame, purity: pd.DataFrame, classes: list[str]
) -> Figure:
    """Draw the efficiency and purity matrices side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for ax, mat, title in (
        (axes[0], efficiency, "efficiency (by hit)"),
        (axes[1], purity, "purity (by hit)"),
    ):
        image = ax.imshow(mat.to_numpy(), cmap="copper", vmin=0, vmax=1)
        for i in range(len(classes)):
            for j in range(len(classes)):
                value = mat.iloc[i, j]
                ax.text(
                    j,
                    i,
                    "-" if np.isnan(value) else f"{value:.2f}",
                    ha="center",
                    va="center",
                    color="w",
                )
        ax.set_xticks(range(len(classes)), classes, rotation=45)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("assigned label")
        ax.set_ylabel("true label")
        ax.set_title(title)
        fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    return fig


def plot_filter_roc(pred: pd.DataFrame) -> tuple[Figure, float]:
    """Draw the filter decoder's ROC curve and return it with the accuracy.

    Args:
        pred: The full hit table (background hits included).

    Returns:
        The figure and the filter accuracy at a score threshold of 0.5.
    """
    fpr, tpr, _ = metrics.roc_curve(pred["y_filter"], pred["x_filter"])
    accuracy = ((pred["x_filter"] > FILTER_THRESHOLD) == pred["y_filter"]).mean()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, label=f"AUC {metrics.auc(fpr, tpr):.3f}")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("filter decoder ROC")
    ax.legend(loc="lower right")
    return fig, float(accuracy)
