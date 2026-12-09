"""Check the PMT graph helpers behind the plot notebook.

These tests use a tiny made-up event, so they need PyTorch but no GPU, no
checkpoint and no dataset. They are skipped when PyTorch is not installed.
"""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("matplotlib")

from utils import pmt_connectivity as conn  # noqa: E402

N_PMT = 4
N_SP = 3
KNN = 2
PMT_FEATURES = 5


class _FakeGraph(dict):
    """Minimal stand-in for a PyG graph: node stores plus the edge types present."""

    def __init__(self, stores: dict, edge_types: list | None = None) -> None:
        super().__init__(stores)
        self.edge_types = edge_types or []


def _graph(edge_types: list | None = None) -> _FakeGraph:
    """Four PMTs on a line, three spacepoints, and a stored pmt-pmt edge."""
    pmt = SimpleNamespace(
        pos=torch.tensor([[0.0, 0.0], [0.0, 1.0], [0.0, 3.0], [0.0, 7.0]]),
        x=torch.arange(N_PMT * PMT_FEATURES, dtype=torch.float).reshape(N_PMT, PMT_FEATURES),
        num_nodes=N_PMT,
    )
    sp = SimpleNamespace(pos=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 7.0]]))
    stores = {"pmt": pmt, "sp": sp, conn.PMT_PMT: SimpleNamespace(edge_index=torch.tensor([[0], [1]]))}
    return _FakeGraph(stores, edge_types)


def test_pmt_pmt_edges_are_symmetric_and_have_knn_per_pmt() -> None:
    """Each PMT gets ``knn`` outgoing edges, and every edge is also stored reversed."""
    edges = conn.pmt_pmt_edges(_graph(), knn=KNN)
    assert edges.shape == (2, 2 * N_PMT * KNN)
    pairs = {tuple(e) for e in edges.t().tolist()}
    assert all((b, a) in pairs for a, b in pairs)


def test_pmt_pmt_edges_connect_nearest_neighbour() -> None:
    """PMT 0 is nearest to PMT 1, and PMT 3 to PMT 2."""
    edges = conn.pmt_pmt_edges(_graph(), knn=1)
    pairs = {tuple(e) for e in edges.t().tolist()}
    assert (0, 1) in pairs
    assert (3, 2) in pairs


def test_pmt_pmt_edges_cap_knn_at_other_pmts() -> None:
    """Asking for more neighbours than there are PMTs falls back to all of them."""
    edges = conn.pmt_pmt_edges(_graph(), knn=100)
    assert edges.shape == (2, 2 * N_PMT * (N_PMT - 1))


def test_pmt_pmt_edges_use_stored_edges_unless_rebuilding() -> None:
    """With ``rebuild=False`` the dataset's own edges are returned unchanged."""
    graph = _graph(edge_types=[conn.PMT_PMT])
    assert conn.pmt_pmt_edges(graph, rebuild=False).tolist() == [[0], [1]]
    assert conn.pmt_pmt_edges(graph, rebuild=True).size(1) > 1


def test_pmt_sp_edges_pick_nearest_spacepoint() -> None:
    """Each PMT is joined to its single nearest spacepoint in the y-z plane."""
    edges = conn.pmt_sp_edges(_graph(), knn=1)
    assert edges.shape == (2, N_PMT)
    assert edges[1].tolist() == [0, 0, 1, 2]


def test_pmt_sumpe_reads_column_or_falls_back_to_zeros() -> None:
    """The summed light is column 3 of the PMT features, or zeros without it."""
    graph = _graph()
    assert conn.pmt_sumpe(graph).tolist() == graph["pmt"].x[:, conn.SUMPE_COL].tolist()
    graph["pmt"].x = torch.ones(N_PMT, 2)
    assert conn.pmt_sumpe(graph).sum().item() == 0


def test_plot_connectivity_returns_a_figure() -> None:
    """The figure is returned open, with the event name in the title."""
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    fig = conn.plot_connectivity(_graph(), "r1_sr2_e3", knn_pmt_pmt=1, knn_pmt_sp=1)
    assert "r1_sr2_e3" in fig.axes[0].get_title()
