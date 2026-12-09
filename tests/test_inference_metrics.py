"""Check the metrics behind the inference-dump notebook.

These tests use a tiny made-up hit table, so they need no inference file.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("sklearn")

from utils import inference_metrics as im  # noqa: E402

CLASSES = ["a", "b"]
N_HITS = 4
N_SIGNAL = 3
TOL = 1e-9


def _hits() -> pd.DataFrame:
    """Four hits: one background, then a, a, b with one wrong guess."""
    categories = [im.BACKGROUND, *CLASSES]
    return pd.DataFrame(
        {
            "y_semantic": pd.Categorical(
                [im.BACKGROUND, "a", "a", "b"], categories=categories
            ),
            "x_semantic": pd.Categorical(["a", "a", "b", "b"], categories=categories),
            "a": [0.6, 0.9, 0.4, 0.2],
            "b": [0.4, 0.1, 0.6, 0.8],
            "y_filter": [0, 1, 1, 1],
            "x_filter": [0.2, 0.9, 0.8, 0.4],
        }
    )


def _derived() -> pd.DataFrame:
    """The hit table with the derived columns added."""
    return im.add_derived_columns(_hits(), CLASSES)


def test_semantic_classes_drop_background() -> None:
    """Background is not a class."""
    assert im.semantic_classes(_hits()) == CLASSES


def test_derived_columns_mark_signal_and_correct_hits() -> None:
    """Background is not signal; only the first two signal hits are right."""
    pred = _derived()
    assert pred["signal"].tolist() == [False, True, True, True]
    assert pred["isgood"].tolist() == [False, True, False, True]
    assert np.isnan(pred["true_prob"].iloc[0])
    assert pred["true_prob"].iloc[2] == pytest.approx(0.4)
    assert pred["conf"].tolist() == pytest.approx([0.6, 0.9, 0.6, 0.8])


def test_per_class_summary_efficiency_and_purity() -> None:
    """Class a: 2 true, 1 predicted, 1 both; class b: 1 true, 2 predicted, 1 both."""
    pred = _derived()
    summary = im.per_class_summary(pred[pred["signal"]], CLASSES)
    assert summary.loc["a", "efficiency"] == pytest.approx(0.5)
    assert summary.loc["a", "purity"] == pytest.approx(1.0)
    assert summary.loc["b", "efficiency"] == pytest.approx(1.0)
    assert summary.loc["b", "purity"] == pytest.approx(0.5)


def test_confusion_matrices_rows_and_columns_sum_to_one() -> None:
    """Efficiency rows and purity columns are normalised."""
    pred = _derived()
    efficiency, purity = im.confusion_matrices(pred[pred["signal"]], CLASSES)
    assert efficiency.sum(axis=1).tolist() == pytest.approx([1.0, 1.0])
    assert purity.sum(axis=0).tolist() == pytest.approx([1.0, 1.0])


def test_plots_return_figures_and_filter_accuracy() -> None:
    """Every plot function returns a figure; filter accuracy uses a 0.5 threshold."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    pred = _derived()
    sig = pred[pred["signal"]]
    for fig in (
        im.plot_abundance(sig, CLASSES),
        im.plot_confidence_by_class(sig, CLASSES),
        im.plot_score_distributions(sig),
        im.plot_ratio_second_best(sig),
        im.plot_roc_by_class(sig, CLASSES),
        im.plot_confusion_matrices(*im.confusion_matrices(sig, CLASSES), CLASSES),
    ):
        assert fig.axes
    _, accuracy = im.plot_filter_roc(pred)
    assert accuracy == pytest.approx(0.75, abs=TOL)
