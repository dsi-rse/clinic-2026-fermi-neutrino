"""PMT graph connectivity for one NuGraph event.

These helpers back ``notebooks/plot_knn5.ipynb``. They rebuild the pmt-pmt and
pmt-spacepoint nearest-neighbour edges the way the graph transform in
``external/nugraph`` does, and draw them over the spacepoints and the PMTs.

Typical use in a notebook::

    from utils import pmt_connectivity as conn
    fig = conn.plot_connectivity(data, name, knn_pmt_pmt=5)
"""

import matplotlib.pyplot as plt
import torch
from matplotlib.figure import Figure

PMT_PMT = ("pmt", "knn", "pmt")
PMT_SP = ("pmt", "knn", "sp")
DEFAULT_PMT_PMT_KNN = 5  # the dataset itself stores pmt-pmt edges built with knn = 3
DEFAULT_PMT_SP_KNN = 16
SUMPE_COL = 3  # column of the PMT feature matrix holding the summed light
SP_Y_COL = 1  # spacepoint position is (x, y, z)
SP_Z_COL = 2
PMT_SIZE = 70
SP_SIZE = 8


def pmt_sumpe(graph: object) -> torch.Tensor:
    """Return the summed light (sumPE) of every PMT, or zeros if it is absent.

    Call this before the model runs: prediction overwrites the node features
    with embeddings.

    Args:
        graph: One NuGraph3 event graph.

    Returns:
        A CPU tensor with one value per PMT.
    """
    x = graph["pmt"].x
    if x.size(1) > SUMPE_COL:
        return x[:, SUMPE_COL].detach().cpu()
    return torch.zeros(graph["pmt"].num_nodes)


def pmt_pmt_edges(
    graph: object, knn: int = DEFAULT_PMT_PMT_KNN, rebuild: bool = True
) -> torch.Tensor:
    """Return the pmt-pmt nearest-neighbour edges, in both directions.

    Args:
        graph: One NuGraph3 event graph.
        knn: Number of nearest PMTs each PMT is connected to (capped at the
            number of other PMTs).
        rebuild: If False and the graph already stores pmt-pmt edges, return
            those instead of building new ones.

    Returns:
        A ``(2, n_edges)`` long tensor of source and target PMT indices.
    """
    if not rebuild and PMT_PMT in graph.edge_types:
        return graph[PMT_PMT].edge_index.detach().cpu().long()
    pos = graph["pmt"].pos.detach().cpu().float()
    n_pmt = pos.size(0)
    if n_pmt <= 1:
        return torch.empty((2, 0), dtype=torch.long)
    distances = torch.cdist(pos, pos, p=2)
    distances.fill_diagonal_(float("inf"))
    knn = min(knn, n_pmt - 1)
    _, neighbours = torch.topk(distances, knn, largest=False, dim=1)
    source = torch.arange(n_pmt, dtype=torch.long).repeat_interleave(knn)
    edges = torch.stack((source, neighbours.flatten()), dim=0)
    return torch.cat((edges, edges.flip(0)), dim=1)


def pmt_sp_edges(graph: object, knn: int = DEFAULT_PMT_SP_KNN) -> torch.Tensor:
    """Return the pmt -> spacepoint edges (each PMT to its nearest spacepoints).

    PMT positions are ``(y, z)`` and spacepoint positions ``(x, y, z)``, so
    distances are taken over the trailing shared dimensions.

    Args:
        graph: One NuGraph3 event graph.
        knn: Number of nearest spacepoints per PMT (capped at the number of
            spacepoints). Edges stored in the graph are used when present.

    Returns:
        A ``(2, n_edges)`` long tensor of PMT and spacepoint indices.
    """
    if PMT_SP in graph.edge_types:
        return graph[PMT_SP].edge_index.detach().cpu().long()
    pmt_pos = graph["pmt"].pos.detach().cpu().float()
    sp_pos = graph["sp"].pos.detach().cpu().float()
    n_pmt, n_sp = pmt_pos.size(0), sp_pos.size(0)
    if n_pmt == 0 or n_sp == 0:
        return torch.empty((2, 0), dtype=torch.long)
    dims = min(pmt_pos.size(-1), sp_pos.size(-1))
    distances = torch.cdist(pmt_pos[:, -dims:], sp_pos[:, -dims:], p=2)
    knn = min(knn, n_sp)
    _, neighbours = torch.topk(distances, knn, largest=False, dim=1)
    source = torch.arange(n_pmt, dtype=torch.long).repeat_interleave(knn)
    return torch.stack((source, neighbours.flatten()), dim=0)


def _yz(pos: torch.Tensor, y_col: int, z_col: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Pick the y and z columns of a position matrix, tolerating fewer columns."""
    y = pos[:, y_col] if pos.size(1) > y_col else pos[:, 0]
    z = pos[:, z_col] if pos.size(1) > z_col else pos[:, -1]
    return y, z


def plot_connectivity(
    graph: object,
    name: str,
    sumpe: torch.Tensor | None = None,
    knn_pmt_pmt: int = DEFAULT_PMT_PMT_KNN,
    rebuild_pmt_pmt: bool = True,
    knn_pmt_sp: int = DEFAULT_PMT_SP_KNN,
    show_spacepoints: bool = True,
    show_pmts: bool = True,
    show_pmt_pmt_edges: bool = True,
    show_pmt_sp_edges: bool = True,
) -> Figure:
    """Draw the PMTs, spacepoints and their graph edges in the y-z plane.

    PMTs are coloured by sumPE. Edges not stored in the dataset were never seen
    in training, so they are drawn dashed orange.

    Args:
        graph: One NuGraph3 event graph.
        name: Event name for the title, e.g. ``r7023_sr514_e25707``.
        sumpe: Per-PMT summed light; taken from the graph if omitted.
        knn_pmt_pmt: Neighbours per PMT for the pmt-pmt edges.
        rebuild_pmt_pmt: Rebuild the pmt-pmt edges instead of using the stored ones.
        knn_pmt_sp: Spacepoint neighbours per PMT for the pmt-sp edges.
        show_spacepoints: Draw the spacepoints.
        show_pmts: Draw the PMTs.
        show_pmt_pmt_edges: Draw the pmt-pmt edges.
        show_pmt_sp_edges: Draw the pmt-sp edges.

    Returns:
        The matplotlib figure (not closed, so a notebook displays it).
    """
    pmt_pos = graph["pmt"].pos.cpu()
    sp_pos = graph["sp"].pos.cpu()
    if sumpe is None or sumpe.numel() != pmt_pos.size(0):
        sumpe = pmt_sumpe(graph)
    sp_y, sp_z = _yz(sp_pos, SP_Y_COL, SP_Z_COL)
    pmt_y = pmt_pos[:, 0]
    pmt_z = pmt_pos[:, 1] if pmt_pos.size(1) > 1 else pmt_pos[:, 0]

    pp_edges = pmt_pmt_edges(graph, knn_pmt_pmt, rebuild_pmt_pmt)
    ps_edges = pmt_sp_edges(graph, knn_pmt_sp)

    ps_from_dataset = PMT_SP in graph.edge_types
    if ps_from_dataset:
        ps_style = {"color": "gray", "linewidth": 0.35, "alpha": 0.25, "linestyle": "-"}
        ps_label = "pmt-sp edges (dataset)"
    else:
        ps_style = {
            "color": "darkorange",
            "linewidth": 0.5,
            "alpha": 0.5,
            "linestyle": "--",
        }
        ps_label = "pmt-sp edges (rebuilt, not in training data)"

    rebuilt = rebuild_pmt_pmt or PMT_PMT not in graph.edge_types
    print(
        f"PMT-PMT edges: {pp_edges.size(1)} "
        f"({'rebuilt' if rebuilt else 'dataset'}; knn={knn_pmt_pmt} if rebuilt)"
    )
    if not ps_from_dataset:
        print(
            "WARNING: no (pmt, knn, sp) edges in this dataset; drawing rebuilt edges (dashed orange)"
        )
    print(f"PMT-SP edges: {ps_edges.size(1)} (knn={knn_pmt_sp} per PMT)")

    fig, ax = plt.subplots(figsize=(9, 7))
    if show_spacepoints:
        ax.scatter(
            sp_z, sp_y, s=SP_SIZE, alpha=0.45, color="royalblue", label="spacepoints"
        )
    if show_pmt_sp_edges:
        for src, tgt in ps_edges.t().tolist():
            ax.plot([pmt_z[src], sp_z[tgt]], [pmt_y[src], sp_y[tgt]], **ps_style)

    if show_pmt_pmt_edges:
        seen = set()  # pmt-pmt edges are stored in both directions; draw each pair once
        for a, b in pp_edges.t().tolist():
            if (b, a) in seen:
                continue
            seen.add((a, b))
            ax.plot(
                [pmt_z[a], pmt_z[b]],
                [pmt_y[a], pmt_y[b]],
                color="crimson",
                linewidth=1.0,
                alpha=0.7,
            )
        ax.plot([], [], color="crimson", linewidth=1.0, label="pmt-pmt edges")
    if show_pmt_sp_edges:
        ax.plot([], [], label=ps_label, **{**ps_style, "linewidth": 1.0, "alpha": 1.0})

    if show_pmts:
        scatter = ax.scatter(
            pmt_z,
            pmt_y,
            s=PMT_SIZE,
            c=sumpe,
            cmap="viridis",
            marker="x",
            linewidths=1.6,
            label="pmts (sumPE)",
            zorder=3,
        )
        fig.colorbar(scatter, ax=ax, pad=0.02).set_label("PMT sumPE")

    ax.set_xlabel("z")
    ax.set_ylabel("y")
    ax.set_title(f"pmt-pmt / pmt-sp edges for {name}")
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="best")
    return fig
