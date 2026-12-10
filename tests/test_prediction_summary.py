"""Check the error report on a tiny made-up event."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from utils import prediction_summary as ps  # noqa: E402

CLASSES = ["a", "b"]


def _hit() -> SimpleNamespace:
    """Four hits: one background called signal, two right, one signal hit mislabelled."""
    return SimpleNamespace(
        y_semantic=torch.tensor([ps.NO_LABEL, 0, 0, 1]),
        x_filter=torch.tensor([0.9, 0.9, 0.9, 0.1]),
        x_semantic=torch.tensor([[2.0, 0], [2.0, 0], [0, 2.0], [0, 2.0]]),
    )


def test_describe_errors_counts_filter_and_semantic_mistakes() -> None:
    """One false positive and one false negative; one a-hit was labelled b."""
    text = ps.describe_errors(_hit(), CLASSES)
    assert "2 hits were classified wrong" in text
    assert "1 are false positives" in text
    assert "1 are false negatives" in text
    assert "- 1 a hits were misclassified." in text
    assert "  - 1 as b" in text
