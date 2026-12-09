"""Plain-text summary of how a model got one event wrong.

Backs the "Print model performance" cell of ``notebooks/plot_knn5.ipynb``.

Typical use in a notebook::

    from utils import prediction_summary as ps
    print(ps.describe_errors(data["hit"], nudata.semantic_classes))
"""

NO_LABEL = -1  # y_semantic value of a hit that is not signal


def describe_errors(hit: object, classes: list[str]) -> str:
    """Describe the filter and semantic mistakes on one predicted event.

    Args:
        hit: The ``hit`` node store of an event the model has run on.
        classes: Semantic class names, in label order.

    Returns:
        A multi-line report: filter errors, then semantic confusions per class.
    """
    signal = hit.y_semantic != NO_LABEL
    pred_signal = hit.x_filter.round()
    true_sem = hit.y_semantic[signal]
    pred_sem = hit.x_semantic.argmax(dim=1)[signal]

    lines = [
        f"there are {signal.size(0)} hits overall, of which {signal.sum()} are signal."
    ]

    wrong_filter = signal != pred_signal
    lines += [
        "\n### Filter\n",
        f"{wrong_filter.sum()} hits were classified wrong. of those, "
        f"{(signal[wrong_filter] == 0).sum()} are false positives, "
        f"and {(signal[wrong_filter] == 1).sum()} are false negatives.",
        "\n### Semantic\n",
        f"of the {signal.sum()} signal hits, {(pred_sem == true_sem).sum()} are correctly classified.",
    ]

    wrong = true_sem != pred_sem
    lines.append(f"of the {wrong.sum()} misclassified hits:")
    for i, name in enumerate(classes):
        is_class = true_sem[wrong] == i
        if is_class.sum() == 0:
            continue
        lines.append(f"- {is_class.sum()} {name} hits were misclassified.")
        for j, other in enumerate(classes):
            as_other = pred_sem[wrong][is_class] == j
            if as_other.sum() == 0:
                continue
            lines.append(f"  - {as_other.sum()} as {other}")
    return "\n".join(lines)
