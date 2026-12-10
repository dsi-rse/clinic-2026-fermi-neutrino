"""Check the event scoring helpers behind the event-display notebook.

These tests use a tiny made-up event, so they need PyTorch but no GPU, no
checkpoint and no dataset. They are skipped when PyTorch is not installed.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from utils import event_display as ed  # noqa: E402

N_HITS = 4
N_SIGNAL = 2
FILTER_ACC = 75.0
LABEL_ACC = 50.0


def _fake_event() -> dict[str, SimpleNamespace]:
    """One event: 4 hits, 2 true signal, 1 wrong filter call, 1 wrong label."""
    hit = SimpleNamespace(
        y_semantic=torch.tensor([0, 1, ed.NO_LABEL, ed.NO_LABEL]),
        x_filter=torch.tensor([0.9, 0.8, 0.7, 0.1]),
        x_semantic=torch.tensor([[2.0, 0], [2.0, 0], [0, 2.0], [0, 2.0]]),
    )
    return {"hit": hit, "metadata": SimpleNamespace(run=1, subrun=2, event=3)}


def test_event_name() -> None:
    """The name combines run, subrun and event number."""
    assert ed.event_name(_fake_event()) == "r1_sr2_e3"


def test_event_scores_counts_and_accuracy() -> None:
    """Counts and both accuracies match the hand-made event."""
    scores = ed.event_scores(_fake_event())
    assert scores["hits"] == N_HITS
    assert scores["signal hits"] == N_SIGNAL
    assert scores["filter acc %"] == FILTER_ACC
    assert scores["labeling acc % (signal hits)"] == LABEL_ACC
