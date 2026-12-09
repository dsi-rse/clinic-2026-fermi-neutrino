"""Visualize and evaluate NuGraph3 baseline predictions for one trained checkpoint.

These functions support ``baseline_plot.ipynb``, which visualizes our baseline
model: NuGraph3 trained for 40 epochs with a fixed learning rate
(``fixed-lr-40ep``), used as the benchmark for our other training runs.

The workflow loads the baseline checkpoint, runs it on a few test events,
scores how well it filters and labels the hits, draws the true labels next
to the predicted ones, and plots how the PMTs connect to each other and to
the spacepoints.
"""

import io
import warnings
from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import nugraph as ng
import pandas as pd
import plotly.graph_objects as go
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from pynuml.plot import GraphPlot
from torch_geometric.data import HeteroData

CHECKPOINT = Path(
    "/net/spaces/clinic/fermi2526/logs/mehwishwaheed/main/fixed-lr-40ep/"
    "checkpoints/epoch=39-step=248320.ckpt"
)
DATA_PATH = Path(
    "/net/spaces/clinic/fermi2526/data/nugraph3-dsi.optical.fix.renamed.gnn.h5"
)

# Test-set positions of the five events the team uses for example displays.
EVENTS = {
    "event 1": 64,
    "event 2": 36,
    "event 3": 11,
    "event 4": 91,
    "event 5": 27,
}

# Optical graph edges, as built in transform.py.
PMT_PMT_KNN = 3  # nearest PMTs joined to each PMT
SP_PMT_KNN = 2  # nearest PMTs joined to each spacepoint

SUMPE_COLUMN = 3  # column of the PMT feature matrix holding summed light (sumPE)
NO_LABEL = -1  # y_semantic value for background hits
FEATEXT_EXTRA_FEATURES = 4  # hit features added when featext=True
FILTER_THRESHOLD = 0.5  # x_filter above this counts as signal


def load_run(
    checkpoint: str | Path = CHECKPOINT, data_path: str | Path = DATA_PATH
) -> tuple[ng.data.NuGraphDataModule, ng.models.NuGraph3]:
    """Load a NuGraph3 checkpoint and a data module whose features match it.

    The checkpoint is loaded on the CPU and frozen. If the checkpoint was
    trained with the extended hit features (``featext=True``), the data module
    is rebuilt with them so the input size matches the model.

    Args:
        checkpoint (str or Path): Path to a Lightning ``.ckpt`` file trained
            with the NuGraph3 code currently on ``sys.path``.
        data_path (str or Path): Path to the NuGraph3 ``.gnn.h5`` dataset.

    Returns:
        tuple: ``(nudata, model)``, a ``NuGraphDataModule`` and a frozen
        ``NuGraph3`` model.

    Raises:
        FileNotFoundError: If the checkpoint or the dataset does not exist.
        RuntimeError: If the checkpoint does not fit the current NuGraph3 code
            (for example, tensor shape mismatches).
        ValueError: If the checkpoint expects a number of input features
            that neither data module configuration provides.
    """
    checkpoint, data_path = Path(checkpoint), Path(data_path)
    for path in (checkpoint, data_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} does not exist.")

    try:
        # strict=False tolerates missing or unexpected keys, not shape mismatches.
        model = ng.models.NuGraph3.load_from_checkpoint(
            checkpoint, map_location="cpu", strict=False
        )
    except RuntimeError as err:
        raise RuntimeError(
            f"Could not load {checkpoint} with the current NuGraph3 code; it was "
            "probably trained with a different model architecture."
        ) from err
    model.freeze()

    nudata = _make_data_module(data_path, featext=False)
    expected = int(
        getattr(model, "in_features", 0) or model.hparams.get("in_features", 0) or 0
    )
    found = nudata.train_dataset[0]["hit"].x.size(1)
    if expected and found != expected:
        if found + FEATEXT_EXTRA_FEATURES != expected:
            raise ValueError(
                f"Checkpoint expects {expected} hit features but the data "
                f"provides {found} (or {found + FEATEXT_EXTRA_FEATURES} with "
                "featext=True)."
            )
        nudata = _make_data_module(data_path, featext=True)
    return nudata, model


def _make_data_module(data_path: Path, featext: bool) -> ng.data.NuGraphDataModule:
    """Build a NuGraph3 data module for evaluation.

    Args:
        data_path (Path): Path to the NuGraph3 ``.gnn.h5`` dataset.
        featext (bool): Whether to add the extended hit features.

    Returns:
        NuGraphDataModule: Data module with no worker processes.
    """
    kwargs = {"featext": True} if featext else {}
    return ng.data.NuGraphDataModule(
        model=ng.models.NuGraph3, data_path=str(data_path), num_workers=0, **kwargs
    )


def event_name(data: HeteroData) -> str:
    """Return a file-safe name built from an event's run, subrun and event.

    Args:
        data (HeteroData): One event from a NuGraph data module; must have a
            ``metadata`` store with ``run``, ``subrun`` and ``event``.

    Returns:
        str: A name such as ``r7010_sr1630_e81549``.
    """
    md = data["metadata"]
    return f"r{int(md.run)}_sr{int(md.subrun)}_e{int(md.event)}"


def predict_event(
    nudata: ng.data.NuGraphDataModule, model: ng.models.NuGraph3, index: int
) -> HeteroData:
    """Run the model on one test event and keep the PMT light for plotting.

    ``model.predict_step`` writes its outputs (``x_filter``, ``x_semantic``)
    onto the event and replaces node features with embeddings, so the PMT
    summed photoelectrons (sumPE) are copied first and attached afterwards as
    ``data["pmt"].sumpe``.

    Args:
        nudata (NuGraphDataModule): Data module returned by ``load_run``.
        model (NuGraph3): Frozen model returned by ``load_run``.
        index (int): Position of the event in ``nudata.test_dataset``.

    Returns:
        HeteroData: The event with model predictions attached.
    """
    data = nudata.test_dataset[index]
    pmt_x = data["pmt"].x
    if pmt_x.size(1) > SUMPE_COLUMN:
        sumpe = pmt_x[:, SUMPE_COLUMN].detach().cpu().clone()
    else:
        warnings.warn(
            f"PMT features have no sumPE column ({SUMPE_COLUMN}); PMTs will be "
            "drawn with zero light.",
            stacklevel=2,
        )
        sumpe = torch.zeros(data["pmt"].num_nodes)
    model.predict_step(data)
    data["pmt"].sumpe = sumpe
    return data


def _hit_values(data: HeteroData, attr: str) -> torch.Tensor:
    """Collect one hit attribute across the event as a flat tensor.

    Args:
        data (HeteroData): An event after ``predict_event``. Hits live in a
            single ``hit`` node store (NuGraph3) or one store per plane.
        attr (str): Attribute name, e.g. ``"y_semantic"`` or ``"x_filter"``.

    Returns:
        torch.Tensor: The attribute for every hit, on the CPU, with the first
        dimension equal to the number of hits.
    """
    if "hit" in data.node_types:
        values = data["hit"][attr]
    else:
        planes = [t for t in data.node_types if t in ("u", "v", "y")]
        values = torch.cat([data[p][attr] for p in planes])
    return values.detach().cpu()


def event_scores(data: HeteroData) -> dict[str, float | int]:
    """Score the model's filter and semantic predictions on one event.

    Signal hits are those whose true semantic label is not ``NO_LABEL``. The filter is
    counted as predicting signal when ``x_filter`` is above ``FILTER_THRESHOLD``. Labeling
    accuracy is measured on true signal hits only.

    Args:
        data (HeteroData): An event after ``predict_event``.

    Returns:
        dict: Hit counts, filter accuracy, false positives (background called
        signal), false negatives (signal called background) and labeling
        accuracy, with percentages rounded to one decimal.
    """
    y_semantic = _hit_values(data, "y_semantic")
    is_signal = y_semantic != NO_LABEL
    # x_filter is a probability; above the threshold means signal
    pred_signal = _hit_values(data, "x_filter").reshape(-1) > FILTER_THRESHOLD
    pred_label = _hit_values(data, "x_semantic").argmax(dim=1)
    n_signal = int(is_signal.sum())
    labeled_right = (pred_label[is_signal] == y_semantic[is_signal]).sum()
    return {
        "hits": int(is_signal.numel()),
        "signal hits": n_signal,
        "filter acc %": round(
            100 * (pred_signal == is_signal).float().mean().item(), 1
        ),
        "false positives": int((pred_signal & ~is_signal).sum()),
        "false negatives": int((~pred_signal & is_signal).sum()),
        "labeling acc % (signal hits)": round(
            100 * labeled_right.item() / max(n_signal, 1), 1
        ),
    }


def score_table(data_by_event: dict[str, HeteroData]) -> pd.DataFrame:
    """Build the per-event score table.

    Args:
        data_by_event (dict): Maps a display name (e.g. ``"event 1"``) to an
            event returned by ``predict_event``.

    Returns:
        pandas.DataFrame: One row per event, indexed by the display name and
        the run/subrun/event name, with the columns of ``event_scores``.
    """
    rows = {
        f"{name} ({event_name(data)})": event_scores(data)
        for name, data in data_by_event.items()
    }
    return pd.DataFrame.from_dict(rows, orient="index")


def label_confusion(events: Iterable[HeteroData], classes: list[str]) -> pd.DataFrame:
    """Show how true signal hits were labeled, pooled over several events.

    Args:
        events (iterable): Events returned by ``predict_event``.
        classes (list of str): Semantic class names in label order, e.g.
            ``nudata.semantic_classes``.

    Returns:
        pandas.DataFrame: Rows are true classes, columns are predicted
        classes; each row gives the percentage of that class's hits given each
        label (rounded to one decimal), plus a ``hits`` column with the count.
    """
    counts = torch.zeros(len(classes), len(classes), dtype=torch.long)
    for data in events:
        y_semantic = _hit_values(data, "y_semantic")
        is_signal = y_semantic != NO_LABEL
        pred = _hit_values(data, "x_semantic").argmax(dim=1)[is_signal]
        true = y_semantic[is_signal].long()
        counts += torch.bincount(
            true * len(classes) + pred, minlength=len(classes) ** 2
        ).reshape(len(classes), len(classes))
    table = pd.DataFrame(counts.numpy(), index=classes, columns=classes)
    hits = table.sum(axis=1)
    percent = table.div(hits.where(hits > 0, 1), axis=0).mul(100).round(1)
    percent.index.name, percent.columns.name = "true label", "predicted label"
    return percent.assign(hits=hits)


def event_displays(
    plot: GraphPlot, data: HeteroData, target: str = "semantic"
) -> tuple[go.Figure, go.Figure]:
    """Build the true and predicted pynuml displays of one event.

    Background hits are kept and drawn in grey (``filter="show"``) for the
    semantic target; the filter target shows every hit as signal or
    background. Each figure gets a short title such as "True semantic
    labels", and its legend sits below the planes so it cannot overlap the
    title.

    Args:
        plot (pynuml.plot.GraphPlot): Plotting utility for the data module's
            planes and semantic classes.
        data (HeteroData): An event after ``predict_event``.
        target (str): ``"semantic"`` or ``"filter"``.

    Returns:
        tuple: Plotly figures ``(truth, prediction)``.
    """
    figures = []
    for how, label in (("true", "True"), ("pred", "Predicted")):
        hidden = "show" if target == "semantic" else "none"
        fig = plot.plot(data, target=target, how=how, filter=hidden)
        fig.update_layout(
            title={"text": f"{label} {target} labels", "x": 0.02, "y": 0.97},
            legend={
                "orientation": "h",
                "x": 0.5,
                "xanchor": "center",
                "y": -0.2,
                "yanchor": "top",
            },
            margin={"t": 70, "b": 120},
        )
        figures.append(fig)
    return tuple(figures)


def plot_pair(truth: go.Figure, prediction: go.Figure, title: str) -> Figure:
    """Show an event's truth and prediction displays side by side.

    The pynuml figures are rendered to PNG in memory, so the pair shows as
    a static image in any notebook viewer (VS Code, JupyterLab, GitHub).
    Rendering needs the ``kaleido`` package.

    Args:
        truth (plotly.graph_objects.Figure): Truth display from
            ``event_displays``.
        prediction (plotly.graph_objects.Figure): Prediction display.
        title (str): Heading for the pair, e.g. ``"event 1: r7010_sr1630_e81549"``.

    Returns:
        matplotlib.figure.Figure: Closed figure with truth on the left and
        prediction on the right, ready for ``display``.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    panels = zip(axes, (truth, prediction), ("truth", "prediction"), strict=True)
    for ax, panel, label in panels:
        png = panel.to_image(format="png", width=1000, height=650)
        ax.imshow(plt.imread(io.BytesIO(png), format="png"))
        ax.set_title(label, fontsize=11)
        ax.axis("off")
    fig.suptitle(title, x=0.01, ha="left", fontsize=12)
    fig.tight_layout()
    plt.close(fig)
    return fig


def _knn_targets(dist: torch.Tensor, k: int) -> torch.Tensor:
    """Return the k nearest targets of each source and the matching sources.

    Args:
        dist (torch.Tensor): Distance matrix of shape (n_source, n_target).
        k (int): Number of neighbours per source.

    Returns:
        torch.Tensor: Edge index of shape (2, n_source * k).
    """
    _, nbr = torch.topk(dist, k, largest=False, dim=1)
    source = torch.arange(dist.size(0), dtype=torch.long).repeat_interleave(k)
    return torch.stack((source, nbr.flatten()), dim=0)


def pmt_pmt_edges(data: HeteroData, k: int = PMT_PMT_KNN) -> torch.Tensor:
    """Return PMT-PMT kNN edges, from the dataset or rebuilt like transform.py.

    Args:
        data (HeteroData): An event with a ``pmt`` node store holding ``pos``.
        k (int): Neighbours per PMT when the edges must be rebuilt.

    Returns:
        torch.Tensor: Edge index of shape (2, n_edges), in both directions.
    """
    if ("pmt", "knn", "pmt") in data.edge_types:
        return data["pmt", "knn", "pmt"].edge_index.detach().cpu().long()
    pos = data["pmt"].pos.detach().cpu().float()
    if pos.size(0) <= 1:
        return torch.empty((2, 0), dtype=torch.long)
    dist = torch.cdist(pos, pos)
    dist.fill_diagonal_(float("inf"))
    edges = _knn_targets(dist, min(k, pos.size(0) - 1))
    return torch.cat((edges, edges.flip(0)), dim=1)


def sp_pmt_edges(data: HeteroData, k: int = SP_PMT_KNN) -> tuple[torch.Tensor, bool]:
    """Return spacepoint-to-PMT kNN edges, from the dataset or rebuilt.

    When rebuilt, each spacepoint is joined to its k nearest PMTs, as in
    transform.py. PMT positions are (y, z) and spacepoint positions are
    (x, y, z), so distances use the shared trailing (y, z).

    Args:
        data (HeteroData): An event with ``pmt`` and ``sp`` node stores
            holding ``pos``.
        k (int): PMTs per spacepoint when the edges must be rebuilt.

    Returns:
        tuple: ``(edge_index, from_dataset)``; the edge index has shape
        (2, n_edges) with spacepoint sources and PMT targets, and
        ``from_dataset`` is False when the edges were rebuilt here.
    """
    if ("sp", "knn", "pmt") in data.edge_types:
        return data["sp", "knn", "pmt"].edge_index.detach().cpu().long(), True
    ppos = data["pmt"].pos.detach().cpu().float()
    spos = data["sp"].pos.detach().cpu().float()
    if ppos.size(0) == 0 or spos.size(0) == 0:
        return torch.empty((2, 0), dtype=torch.long), False
    dims = min(ppos.size(-1), spos.size(-1))
    dist = torch.cdist(spos[:, -dims:], ppos[:, -dims:])
    return _knn_targets(dist, min(k, ppos.size(0))), False


def plot_connectivity(
    data: HeteroData,
    ax: Axes,
    show_sp_edges: bool = True,
    show_pmt_edges: bool = True,
) -> dict[str, int | bool]:
    """Draw PMTs, spacepoints and their graph edges in the y-z plane.

    PMTs are crosses coloured by sumPE, spacepoints are blue dots, PMT-PMT
    edges are red, and spacepoint-PMT edges are grey when stored in the
    dataset or dashed orange when rebuilt here (the model never saw those).

    Args:
        data (HeteroData): An event returned by ``predict_event`` (it needs
            ``data["pmt"].sumpe``).
        ax (matplotlib.axes.Axes): Axes to draw on.
        show_sp_edges (bool): Whether to draw spacepoint-PMT edges.
        show_pmt_edges (bool): Whether to draw PMT-PMT edges.

    Returns:
        dict: Number of PMT-PMT and spacepoint-PMT edges, and whether the
        spacepoint-PMT edges came from the dataset.
    """
    pmt_pos, sp_pos = data["pmt"].pos.cpu(), data["sp"].pos.cpu()
    pmt_y, pmt_z = pmt_pos[:, 0], pmt_pos[:, -1]  # PMT pos is (y, z)
    sp_y, sp_z = sp_pos[:, -2], sp_pos[:, -1]  # spacepoint pos is (x, y, z)
    pp_edges = pmt_pmt_edges(data)
    sp_edges, from_dataset = sp_pmt_edges(data)

    ax.scatter(sp_z, sp_y, s=8, alpha=0.45, color="royalblue", label="spacepoints")
    if show_sp_edges:
        style = (
            {"color": "gray", "linewidth": 0.35, "alpha": 0.25}
            if from_dataset
            else {
                "color": "darkorange",
                "linewidth": 0.5,
                "alpha": 0.5,
                "linestyle": "--",
            }
        )
        for src, tgt in sp_edges.t().tolist():
            ax.plot([sp_z[src], pmt_z[tgt]], [sp_y[src], pmt_y[tgt]], **style)
        rule = f"each spacepoint to its {SP_PMT_KNN} nearest PMTs"
        if not from_dataset:
            rule += "; rebuilt, not in training data"
        ax.plot([], [], label=f"sp-pmt edges ({rule})", **{**style, "alpha": 1.0})
    if show_pmt_edges:
        pairs = {tuple(sorted(edge)) for edge in pp_edges.t().tolist()}
        for a, b in pairs:
            ax.plot(
                [pmt_z[a], pmt_z[b]],
                [pmt_y[a], pmt_y[b]],
                color="crimson",
                linewidth=1.0,
                alpha=0.7,
            )
        ax.plot([], [], color="crimson", linewidth=1.0, label="pmt-pmt edges")

    pmts = ax.scatter(
        pmt_z,
        pmt_y,
        s=70,
        c=data["pmt"].sumpe,
        cmap="viridis",
        marker="x",
        linewidths=1.6,
        label="pmts (sumPE)",
        zorder=3,
    )
    ax.figure.colorbar(pmts, ax=ax, pad=0.02).set_label(
        "PMT sumPE (summed photo-electron count)"
    )
    ax.set_xlabel("z position")
    ax.set_ylabel("y position")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
    return {
        "pmt-pmt edges": int(pp_edges.size(1)),
        "sp-pmt edges": int(sp_edges.size(1)),
        "sp-pmt edges from dataset": from_dataset,
    }
