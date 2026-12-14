"""Configuration-space surface shared by the planners.

A :class:`Cspace` is the layout-level object that A*, RRT* and the diffusion
scorer run on.  It bundles the occupancy mask, the cell width, a signed
distance field and its coarse (8x8 block) version, the flat indices of the
free cells and the 8-connected graph over those cells.  It is built once per
layout and shared by every task on that layout (see
:func:`env.task.cspace_for`), so building it never happens per episode.

Coordinates
-----------
``n x n`` cells with centres ``theta[i] = -pi + (i + 0.5) * (2 pi / n)`` along
both joint axes -- the same convention as :mod:`env.collision` and
:mod:`env.grid`.  ``occ[i, j]`` is the configuration
``(theta[i], theta[j])``.  ``config_to_index`` / ``index_to_config`` are the
single-configuration spellings of that mapping.

Distance field
--------------
``sdf[i, j]`` is the distance, in radians, from the cell centre to the nearest
occupied cell, clipped to :data:`SDF_CLIP`.  ``sdf45`` is the mean of
``sdf / SDF_CLIP`` over each 8x8 block, so both fields live on the same
``[0, 1]`` scale (0 = in collision, 1 = at least :data:`SDF_CLIP` away) and the
condition map of the diffusion scorer is ``sdf45.reshape(-1)``.

Graph
-----
8-connectivity with the corner rule of :func:`env.grid.astar`: a diagonal edge
exists only when both orthogonal cells between its ends are free, so the
straight segment between the two cell centres cannot cut an obstacle corner.
Orthogonal edges cost ``1``, diagonal edges ``sqrt(2)``; node ``i * n + j`` is
cell ``(i, j)``, i.e. the same flat index as :attr:`Cspace.free_idx`.

Everything is vectorised over the grid: the occupancy mask comes from
:func:`env.collision.cspace_occupancy`, the distance field from
:func:`env.grid.clearance_field` and the graph from edge masks built with
NumPy slicing.  Only the (small) loop over obstacle edges inside the
occupancy rasteriser remains in Python.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from . import collision, grid as grid_module

if TYPE_CHECKING:  # pragma: no cover - only for type checkers
    from scipy.sparse import csr_matrix

__all__ = [
    "SDF_CLIP",
    "BLOCK",
    "Cspace",
    "build_cspace",
    "config_to_index",
    "index_to_config",
]

#: Clearance cap of the distance field, in radians.
SDF_CLIP = 0.15

#: Edge length of the blocks used by :attr:`Cspace.sdf45`.
BLOCK = 8

_SQRT2 = float(np.sqrt(2.0))


def config_to_index(q, n: int = grid_module.GRID_N) -> tuple[int, int]:
    """Grid cell ``(i, j)`` that contains the configuration ``q``.

    ``q`` is a single configuration of shape ``(2,)``.  Values are clipped into
    ``[0, n - 1]``, exactly like :func:`env.grid.to_index`, so the result is a
    valid cell for every finite configuration.
    """
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.shape != (2,):
        raise ValueError("q must contain exactly two joint angles")
    idx = grid_module.to_index(q, int(n))
    return int(idx[0]), int(idx[1])


def index_to_config(i, j, n: int = grid_module.GRID_N) -> np.ndarray:
    """Cell-centre configuration of grid cell ``(i, j)``, shape ``(2,)``."""
    n = int(n)
    idx = grid_module.to_config(np.array([int(i), int(j)], dtype=float), n)
    return np.asarray(idx, dtype=float)


class _CallableGrid(dict):
    """A grid dict that can also be called: ``task.grid`` and ``task.grid()``.

    The published contract spells the planning grid ``task.grid()``; existing
    consumers (the reference planner, the scorer, the A* adapter) read it as an
    attribute.  Returning this dict makes both spellings the same object, so
    neither style can silently receive a different grid.
    """

    def __call__(self) -> "_CallableGrid":
        return self


@dataclass(frozen=True)
class Cspace:
    """The planning surface of one layout (immutable, shared per layout)."""

    occ: np.ndarray
    delta: float
    sdf: np.ndarray
    sdf45: np.ndarray
    free_idx: np.ndarray
    graph: "csr_matrix"

    @property
    def n(self) -> int:
        """Cells per joint axis."""
        return int(self.occ.shape[0])

    # -- geometry ---------------------------------------------------------
    def to_index(self, q):
        """Grid indices of one or many configurations (clipped to the grid)."""
        return grid_module.to_index(q, self.n)

    def to_config(self, idx):
        """Cell centres of one or many grid indices."""
        return grid_module.to_config(idx, self.n)

    def grid(self) -> dict:
        """The planner grid dict: ``occ``, ``delta``, ``to_index``,
        ``to_config`` and ``graph``.

        The result is a ``dict`` *and* callable, so ``task.grid`` and
        ``task.grid()`` both work and always return the same keys.
        """
        return _CallableGrid(
            occ=self.occ,
            delta=self.delta,
            to_index=self.to_index,
            to_config=self.to_config,
            graph=self.graph,
        )

    def cond_map(self) -> np.ndarray:
        """The diffusion condition, ``sdf45`` flattened to shape ``(2025,)``."""
        return self.sdf45.reshape(-1)

    def sample_free(self, rng=None) -> np.ndarray:
        """Cell centre of a uniformly random free cell, shape ``(2,)``.

        ``free_idx`` makes this a single flat draw plus one division, so it is
        the fast sampler the planning surface exposes; every returned
        configuration is free on the grid by construction.
        """
        if self.free_idx.size == 0:
            raise ValueError("the configuration space has no free cells")
        rng = np.random.default_rng() if rng is None else rng
        flat = int(self.free_idx[int(rng.integers(0, self.free_idx.size))])
        i, j = divmod(flat, self.n)
        return index_to_config(i, j, self.n)

    # -- construction -----------------------------------------------------
    @classmethod
    def from_occupancy(cls, occ, delta: float | None = None) -> "Cspace":
        """Build the derived arrays for an existing occupancy mask.

        The mask is used as-is (not copied), so a layout context that already
        rasterised its planning grid can share that exact array instead of
        rasterising the obstacles a second time.
        """
        occ = np.asarray(occ, dtype=bool)
        if occ.ndim != 2 or occ.shape[0] != occ.shape[1]:
            raise ValueError("occ must be a square (n, n) mask")
        n = int(occ.shape[0])
        if n % BLOCK != 0:
            raise ValueError(
                f"n must be a multiple of {BLOCK} for the block-mean sdf45"
            )
        delta = 2.0 * np.pi / n if delta is None else float(delta)
        if not np.isclose(delta, 2.0 * np.pi / n):
            raise ValueError("delta must equal 2*pi/n")

        clearance = grid_module.clearance_field({"occ": occ, "delta": delta})
        sdf = np.minimum(np.asarray(clearance, dtype=float), SDF_CLIP)
        sdf = sdf.astype(np.float32)

        blocks = sdf.reshape(n // BLOCK, BLOCK, n // BLOCK, BLOCK)
        sdf45 = blocks.mean(axis=(1, 3), dtype=np.float64) / SDF_CLIP
        sdf45 = sdf45.astype(np.float32)

        free_idx = np.flatnonzero(~occ.ravel()).astype(np.int64)
        graph = _build_graph(occ)
        return cls(
            occ=occ,
            delta=delta,
            sdf=sdf,
            sdf45=sdf45,
            free_idx=free_idx,
            graph=graph,
        )


def build_cspace(polygons, n: int = grid_module.GRID_N, margin: float = 0.0) -> Cspace:
    """Rasterise ``polygons`` and return their :class:`Cspace`.

    ``n`` is the number of cells per joint axis and ``margin`` inflates every
    obstacle by that workspace distance before rasterisation, exactly like
    :func:`env.grid.build_grid`.  The occupancy mask is computed in one
    vectorised pass over the grid (only the loop over obstacle edges is in
    Python); the distance field and the graph are then derived by
    :meth:`Cspace.from_occupancy`.
    """
    n = int(n)
    if n <= 0:
        raise ValueError("n must be a positive integer")
    if margin < 0.0:
        raise ValueError("margin must be non-negative")
    occ = collision.cspace_occupancy(polygons, n=n, margin=margin)
    return Cspace.from_occupancy(occ, 2.0 * np.pi / n)


def _build_graph(occ: np.ndarray) -> "csr_matrix":
    """8-connected graph of the free cells of ``occ`` (no corner cutting).

    Only four edge directions are generated and mirrored, so every edge
    appears once in each direction.  Node ``i * n + j`` is cell ``(i, j)``,
    which is the flat index used by :attr:`Cspace.free_idx`.
    """
    try:
        from scipy.sparse import coo_matrix
    except ImportError as exc:  # pragma: no cover - depends on the installation
        raise ImportError(
            "Cspace.graph requires scipy; install it with 'pip install scipy'"
        ) from exc

    occ = np.asarray(occ, dtype=bool)
    n = int(occ.shape[0])
    size = n * n
    free = ~occ
    node = np.arange(size, dtype=np.int64).reshape(n, n)

    # (source mask, source nodes, target offset, cost) for the four forward
    # directions.  A diagonal also needs the two orthogonal neighbours free.
    sources: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    costs: list[np.ndarray] = []

    # east: (i, j) -> (i, j + 1)
    ok = free[:, :-1] & free[:, 1:]
    u = node[:, :-1][ok]
    sources.append(u)
    targets.append(u + 1)
    costs.append(np.full(u.size, 1.0))

    # south: (i, j) -> (i + 1, j)
    ok = free[:-1, :] & free[1:, :]
    u = node[:-1, :][ok]
    sources.append(u)
    targets.append(u + n)
    costs.append(np.full(u.size, 1.0))

    # south-east: (i, j) -> (i + 1, j + 1), both corners free
    ok = free[:-1, :-1] & free[1:, 1:] & free[1:, :-1] & free[:-1, 1:]
    u = node[:-1, :-1][ok]
    sources.append(u)
    targets.append(u + n + 1)
    costs.append(np.full(u.size, _SQRT2))

    # south-west: (i, j) -> (i + 1, j - 1), both corners free
    ok = free[:-1, 1:] & free[1:, :-1] & free[1:, 1:] & free[:-1, :-1]
    u = node[:-1, 1:][ok]
    sources.append(u)
    targets.append(u + n - 1)
    costs.append(np.full(u.size, _SQRT2))

    u = np.concatenate(sources)
    v = np.concatenate(targets)
    w = np.concatenate(costs)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    data = np.concatenate([w, w])
    return coo_matrix((data, (rows, cols)), shape=(size, size)).tocsr()


