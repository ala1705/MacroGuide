"""Version-tolerant scatter ops.

The base models were written against ``torch_scatter``, a separately compiled
C++ extension whose prebuilt wheels only exist for specific torch versions.

Everything the base models use has a pure-torch equivalent in
``torch_geometric.utils`` (PyG >= 2.3). These wrappers use that when it is
available and ``torch_scatter`` on older PyG, keeping ``torch_scatter``'s
signatures either way.

``torch_cluster`` is still required for ``knn`` / ``knn_graph`` /
``radius_graph``; PyG has no pure-torch fallback for those.
"""

from __future__ import annotations

import torch

__all__ = [
    "scatter_sum",
    "scatter_add",
    "scatter_mean",
    "scatter_max",
    "scatter_softmax",
]

try:  # PyG >= 2.3: pure torch, no compiled extension
    from torch_geometric.utils import scatter as _pyg_scatter
    from torch_geometric.utils import softmax as _pyg_softmax

    _HAVE_PYG_SCATTER = True
except ImportError:  # only on PyG < 2.3
    _HAVE_PYG_SCATTER = False


if _HAVE_PYG_SCATTER:

    def _scatter(src, index, dim=-1, dim_size=None, reduce="sum"):
        return _pyg_scatter(src, index, dim=dim, dim_size=dim_size, reduce=reduce)

    def scatter_sum(src, index, dim=-1, out=None, dim_size=None):
        result = _scatter(src, index, dim, dim_size, "sum")
        return result if out is None else out + result

    def scatter_mean(src, index, dim=-1, out=None, dim_size=None):
        result = _scatter(src, index, dim, dim_size, "mean")
        return result if out is None else out + result

    def scatter_max(src, index, dim=-1, out=None, dim_size=None):
        """Note: returns values only, not torch_scatter's (values, argmax) pair.

        The base models only ever use the values, and PyG's scatter does not
        expose the argmax.
        """
        return _scatter(src, index, dim, dim_size, "max")

    def scatter_softmax(src, index, dim=-1, dim_size=None):
        return _pyg_softmax(src, index, num_nodes=dim_size, dim=dim)

else:  # PyG < 2.3: use torch_scatter
    from torch_scatter import scatter_add as scatter_add  # noqa: F401
    from torch_scatter import scatter_max as _ts_scatter_max
    from torch_scatter import scatter_mean as scatter_mean  # noqa: F401
    from torch_scatter import scatter_softmax as scatter_softmax  # noqa: F401
    from torch_scatter import scatter_sum as scatter_sum  # noqa: F401

    def scatter_max(src, index, dim=-1, out=None, dim_size=None):
        values, _ = _ts_scatter_max(src, index, dim=dim, out=out, dim_size=dim_size)
        return values


if _HAVE_PYG_SCATTER:
    # torch_scatter exposes both names; scatter_add is an alias of scatter_sum
    scatter_add = scatter_sum
