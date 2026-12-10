"""Check the tables and figures behind notebooks/optical_comparison.ipynb.

These tests read the small CSV files in output/optical_comparison/ and do not
need the GPU stack, so they run in CI.
"""

import pandas as pd
import pytest

mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")

from matplotlib import pyplot as plt  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from utils import optical_comparison as oc  # noqa: E402

PERCENT_MAX = 100.0


@pytest.fixture(scope="module")
def results() -> dict[str, pd.DataFrame]:
    """Load the saved results once for all tests."""
    return oc.load_results()


def test_all_tables_load(results: dict[str, pd.DataFrame]) -> None:
    """Every table is present and non-empty."""
    assert set(results) == {"scores", "curves", "loss", "agreement", "ablation"}
    assert all(len(table) > 0 for table in results.values())


def test_scores_are_fractions(results: dict[str, pd.DataFrame]) -> None:
    """Test scores are stored as 0-1 fractions, never percent."""
    scores = results["scores"]
    for col in ("semantic_acc", "filter_acc", "ari_all_hits"):
        assert scores[col].dropna().between(0, 1).all()


def test_score_table_is_in_percent(results: dict[str, pd.DataFrame]) -> None:
    """The display table converts accuracies to percent but keeps ARI 0-1."""
    table = oc.score_table(results)
    assert table["labeling acc %"].max() <= PERCENT_MAX
    assert table["labeling acc %"].min() > 1
    assert table["grouping ARI"].max() <= 1


def test_run_table_labels_light(results: dict[str, pd.DataFrame]) -> None:
    """The run table shows light as on or off, and has both kinds of run."""
    table = oc.run_table(results)
    assert set(table["light"]) == {"on", "off"}


def test_baseline_range_orders_min_and_max(results: dict[str, pd.DataFrame]) -> None:
    """The charge-only minimum never exceeds the maximum."""
    rng = oc.baseline_range(results)
    assert (rng["charge-only min"] <= rng["charge-only max"]).all()


@pytest.mark.parametrize(
    "plotter",
    [oc.plot_test_scores, oc.plot_validation_curves, oc.plot_instability],
)
def test_plots_return_figures(results: dict[str, pd.DataFrame], plotter) -> None:  # noqa: ANN001
    """Each plotting function returns a matplotlib Figure."""
    fig = plotter(results)
    assert isinstance(fig, Figure)
    plt.close(fig)
