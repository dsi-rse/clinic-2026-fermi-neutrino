"""Event displays and graph connectivity for one trained NuGraph checkpoint.

These helpers back ``notebooks/optical_baseline_knn3_event_displays.ipynb``.
They follow the upstream ``plot.ipynb``: load a checkpoint, run it on a few
test events, draw the truth and the prediction, and draw the PMT graph.

Typical use in a notebook::

    from utils import event_display as ed
    nudata, model = ed.load_run(ed.CHECKPOINT)
    data = ed.predict_event(nudata, model, ed.EVENTS["event 1"])
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from matplotlib.figure import Figure

DATA_PATH = "/net/spaces/clinic/fermi2526/data/nugraph3-dsi.optical.fix.renamed.gnn.h5"
CHECKPOINT = (
    "/net/spaces/clinic/fermi2526/logs/charlieyang/optical-instance-40ep/"
    "main/v1/checkpoints/epoch=39-step=248321.ckpt"
)
# Test-set indices of the five NuGraph2-paper example events used by the team.
EVENTS = {
    "event 1": 64,  # run 5189, subrun 225, event 11300
    "event 2": 36,  # run 6999, subrun 11, event 595
    "event 3": 11,  # run 7048, subrun 177, event 8858
    "event 4": 91,  # run 5459, subrun 94, event 4738
    "event 5": 27,  # run 6780, subrun 200, event 10006
}
SUMPE_COL = 3  # column of the PMT feature matrix holding summed light
NO_LABEL = -1  # y_semantic value for hits that are background
FEATURES_6 = "0"  # NUGRAPH_HIT_POS value that gives the 6-feature hit input
INK = "#0b0b0b"
BLUE = "#2a78d6"
RED = "#d33c2f"
ORANGE = "#e08a00"
OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output" / "optical_baseline_knn3"
PMT_SIZE = 70
SP_SIZE = 8


def configure_environment() -> None:
    """Select the 6-feature input this checkpoint was trained with.

    Must run before the data module is built, because the graph transform
    reads this variable when it creates each event.
    """
    os.environ.setdefault("NUGRAPH_HIT_POS", FEATURES_6)


def load_run(
    ckpt: str = CHECKPOINT, data_path: str = DATA_PATH
) -> tuple[object, object]:
    """Build the data module and load the trained model.

    Args:
        ckpt: Path to the checkpoint file.
        data_path: Path to the NuGraph3 HDF5 dataset.

    Returns:
        The NuGraph data module and the frozen model on the CPU.
    """
    import nugraph as ng  # noqa: PLC0415  (slow import, only needed here)

    configure_environment()
    nudata = ng.data.NuGraphDataModule(
        model=ng.models.NuGraph3, data_path=data_path, num_workers=0
    )
    model = ng.models.NuGraph3.load_from_checkpoint(
        ckpt, map_location="cpu", strict=False
    )
    model.freeze()
    return nudata, model


def predict_event(nudata: object, model: object, index: int) -> object:
    """Run the model on one test event and keep the predictions on the graph.

    Args:
        nudata: Data module from ``load_run``.
        model: Model from ``load_run``.
        index: Position of the event in the test dataset.

    Returns:
        The event graph with ``x_semantic`` and ``x_filter`` filled in.
    """
    data = nudata.test_dataset[index]
    model.predict_step(data)
    return data


def event_name(data: object) -> str:
    """Return ``r<run>_sr<subrun>_e<event>`` for an event graph."""
    meta = data["metadata"]
    return f"r{meta.run}_sr{meta.subrun}_e{meta.event}"


def event_scores(data: object) -> dict[str, float | int | str]:
    """Count hits and score the filter and labeling for one predicted event.

    Args:
        data: Event graph after ``predict_event``.

    Returns:
        Hit counts, filter accuracy over all hits and labeling accuracy over
        the true signal hits.
    """
    hit = data["hit"]
    truth_signal = hit.y_semantic != NO_LABEL
    pred_signal = hit.x_filter.round().bool()
    labels_ok = hit.x_semantic.argmax(dim=1) == hit.y_semantic
    return {
        "event": event_name(data),
        "hits": int(truth_signal.numel()),
        "signal hits": int(truth_signal.sum()),
        "filter acc %": round(
            float((truth_signal == pred_signal).float().mean()) * 100, 1
        ),
        "labeling acc % (signal hits)": round(
            float(labels_ok[truth_signal].float().mean()) * 100, 1
        ),
    }


def score_table(rows: list[dict[str, float | int | str]]) -> pd.DataFrame:
    """Turn per-event score dicts into a table indexed by event label."""
    return pd.DataFrame(rows).set_index("event")


def save_display(
    plot: object, data: object, outdir: Path, target: str = "semantic"
) -> tuple[Path, Path]:
    """Save the truth and prediction event displays as PNG files.

    Args:
        plot: A ``pynuml.plot.GraphPlot`` instance.
        data: Event graph after ``predict_event``.
        outdir: Folder for the images (created if needed).
        target: ``"semantic"`` or ``"filter"``.

    Returns:
        Paths of the truth and prediction images.
    """
    outdir.mkdir(parents=True, exist_ok=True)
    name = event_name(data)
    paths = []
    for how in ("true", "pred"):
        fig = plot.plot(
            data,
            target=target,
            how=how,
            filter="show" if target == "semantic" else "none",
        )
        path = outdir / f"{name}_{target}_{how}.png"
        fig.write_image(str(path))
        paths.append(path)
    return paths[0], paths[1]


def plot_pair(truth: Path, pred: Path, title: str) -> Figure:
    """Show a saved truth image and prediction image side by side.

    Args:
        truth: Image of the true labels.
        pred: Image of the predicted labels.
        title: Heading for the figure.

    Returns:
        Figure with truth on the left and prediction on the right.
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, path, kind in zip(
        axes, (truth, pred), ("truth", "prediction"), strict=True
    ):
        ax.imshow(plt.imread(path))
        ax.set_title(kind, fontsize=11, color=INK)
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    return fig


def plot_connectivity(data: object, ax: plt.Axes | None = None) -> Figure:
    """Draw spacepoints, PMTs and the graph edges that touch the PMTs.

    Args:
        data: Event graph (the data module already built the edges).
        ax: Axes to draw on; a new figure is made when omitted.

    Returns:
        The figure. PMT-PMT edges are red, spacepoint-to-PMT edges are grey,
        and PMTs are coloured by their summed light (PE).
    """
    fig = ax.figure if ax is not None else plt.subplots(figsize=(9, 7))[0]
    ax = ax if ax is not None else fig.axes[0]
    pmt = data["pmt"].pos.cpu()  # (y, z)
    sp = data["sp"].pos.cpu()  # (x, y, z)
    sumpe = (
        data["pmt"].x[:, SUMPE_COL].cpu()
        if data["pmt"].x.size(1) > SUMPE_COL
        else torch.zeros(len(pmt))
    )
    for src, tgt in data["sp", "knn", "pmt"].edge_index.t().tolist():
        ax.plot(
            [sp[src, 2], pmt[tgt, 1]],
            [sp[src, 1], pmt[tgt, 0]],
            color="grey",
            lw=0.35,
            alpha=0.3,
        )
    seen = set()
    for a, b in data["pmt", "knn", "pmt"].edge_index.t().tolist():
        if (b, a) not in seen:
            seen.add((a, b))
            ax.plot(
                [pmt[a, 1], pmt[b, 1]],
                [pmt[a, 0], pmt[b, 0]],
                color=RED,
                lw=1.0,
                alpha=0.7,
            )
    ax.scatter(
        sp[:, 2], sp[:, 1], s=SP_SIZE, color=BLUE, alpha=0.45, label="spacepoints"
    )
    shown = ax.scatter(
        pmt[:, 1], pmt[:, 0], s=PMT_SIZE, c=sumpe, cmap="viridis", marker="x", zorder=3
    )
    fig.colorbar(shown, ax=ax, pad=0.02).set_label("PMT summed light (PE)")
    ax.plot([], [], color=RED, label="PMT-PMT edges (3 nearest PMTs)")
    ax.plot([], [], color="grey", label="spacepoint-PMT edges (2 nearest PMTs)")
    ax.set_xlabel("z (cm)")
    ax.set_ylabel("y (cm)")
    ax.set_title(f"Graph around the light sensors, {event_name(data)}", color=INK)
    ax.legend(loc="best", fontsize=8)
    return fig
