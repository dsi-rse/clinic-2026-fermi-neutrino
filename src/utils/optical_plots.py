"""Edge helpers for the optical PMT graph used by the plotting notebook.

``notebooks/optical_knn7_plot.ipynb`` draws the PMT-PMT and PMT-spacepoint
edges of an event graph. The functions here return those edges: the ones stored
in the dataset when they exist, otherwise edges rebuilt from the positions.
"""

import torch
from torch_geometric.data import HeteroData

# k of the PMT-PMT edges built in transform.py for the checkpoint of the notebook
PMT_PMT_KNN = 7

# number of spacepoints per PMT when PMT-spacepoint edges have to be rebuilt
PMT_SP_KNN = 16


def pmt_pmt_edges(graph: HeteroData) -> torch.Tensor:
    """Return the PMT-PMT kNN edges of an event.

    The edges stored in the graph are used when present. Otherwise each PMT is
    connected to its ``PMT_PMT_KNN`` nearest PMTs, in both directions, as
    transform.py does.

    Args:
        graph: Graph of one event with ``pmt`` nodes that have a ``pos`` field.

    Returns:
        Edge index of shape (2, n_edges), rows (source PMT, target PMT).
    """
    if ("pmt", "knn", "pmt") in graph.edge_types:
        return graph["pmt", "knn", "pmt"].edge_index.detach().cpu().long()
    pos = graph["pmt"].pos.detach().cpu().float()
    n_pmt = pos.size(0)
    if n_pmt <= 1:
        return torch.empty((2, 0), dtype=torch.long)
    distances = torch.cdist(pos, pos, p=2)
    distances.fill_diagonal_(float("inf"))
    knn = min(PMT_PMT_KNN, n_pmt - 1)
    _, nbr = torch.topk(distances, knn, largest=False, dim=1)
    source = torch.arange(n_pmt, dtype=torch.long).repeat_interleave(knn)
    edges = torch.stack((source, nbr.flatten()), dim=0)
    return torch.cat((edges, edges.flip(0)), dim=1)  # both directions


def pmt_sp_edges(graph: HeteroData) -> torch.Tensor:
    """Return the PMT-spacepoint edges of an event as (PMT, spacepoint) pairs.

    The dataset stores these edges as ``('sp', 'knn', 'pmt')``: each spacepoint
    is linked to its 2 nearest PMTs. They are flipped here so that row 0 is the
    PMT. Only if the dataset has none, each PMT is linked to its ``PMT_SP_KNN``
    nearest spacepoints instead (edges the model never saw). PMT positions are
    (y, z) and spacepoint positions are (x, y, z), so distances are taken over
    the trailing shared dimensions (y, z).

    Args:
        graph: Graph of one event with ``pmt`` and ``sp`` nodes that have a
            ``pos`` field.

    Returns:
        Edge index of shape (2, n_edges), rows (PMT index, spacepoint index).
    """
    if ("sp", "knn", "pmt") in graph.edge_types:
        return graph["sp", "knn", "pmt"].edge_index.detach().cpu().long().flip(0)
    ppos = graph["pmt"].pos.detach().cpu().float()
    spos = graph["sp"].pos.detach().cpu().float()
    n_pmt, n_sp = ppos.size(0), spos.size(0)
    if n_pmt == 0 or n_sp == 0:
        return torch.empty((2, 0), dtype=torch.long)
    d = min(ppos.size(-1), spos.size(-1))
    distances = torch.cdist(ppos[:, -d:], spos[:, -d:], p=2)
    knn = min(PMT_SP_KNN, n_sp)
    _, nbr = torch.topk(distances, knn, largest=False, dim=1)
    source = torch.arange(n_pmt, dtype=torch.long).repeat_interleave(knn)
    return torch.stack((source, nbr.flatten()), dim=0)
