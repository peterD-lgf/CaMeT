"""Minimal ``dgl`` stand-in for the DrugOOD curator.

DrugOOD's ``SampleFilter`` always runs ``smile_legal`` (an empty list in the
config does *not* disable it: ``Filter.__init__`` binds the method regardless of
its value). That filter only asks whether the molecule produces a non-empty
graph::

    graph = smile2graph(smile)
    if graph is None or graph.num_edges() == 0 or graph.num_nodes() == 0: ...

``smile2graph`` builds the graph with ``dgl.graph((src, dst), num_nodes=n)`` and
then assigns ``ndata['x']`` / ``edata['x']``. Implementing those three calls is
therefore enough to reproduce the official filtering decision exactly, without
a DGL wheel (there is none for py3.13 here). Everything else stays unsupported
and raises, so no accidental silent use can slip through.

First attempt at this stub raised on ``graph()``, which made ``smile2graph``
return None for every molecule (it catches ``RuntimeError``) and the curator
reported "after noise filtering: 0".
"""
from __future__ import annotations


class DGLGraph:
    """Only the surface used by ``smile2graph`` and the legality filter."""

    def __init__(self, num_nodes: int = 0, num_edges: int = 0):
        self._n = int(num_nodes)
        self._e = int(num_edges)
        self.ndata = {}
        self.edata = {}

    def num_nodes(self):
        return self._n

    def num_edges(self):
        return self._e

    def __repr__(self):                                   # pragma: no cover
        return f"<dgl-stub graph n={self._n} e={self._e}>"


def graph(data=None, num_nodes=None, **_kw):
    if data is None:
        return DGLGraph(num_nodes or 0, 0)
    src, dst = data
    n = int(num_nodes) if num_nodes is not None else (
        int(max(src).max()) + 1 if len(src) else 0)
    return DGLGraph(n, len(src))


def heterograph(*_a, **_k):                                # pragma: no cover
    raise NotImplementedError("dgl stub: heterographs are not used by the "
                              "DrugOOD curator")


def from_networkx(*_a, **_k):                             # pragma: no cover
    raise NotImplementedError("dgl stub: networkx conversion is not used")
