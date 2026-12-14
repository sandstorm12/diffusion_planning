"""Configuration-space grid, graph search and uniform free-space sampling.

The grid is the one used by :func:`env.collision.cspace_occupancy`: ``n x n``
cells with centres ``theta[i] = -pi + (i + 0.5) * (2 pi / n)`` along both joint
axes, and ``occ[i, j]`` describing the configuration ``(theta[i], theta[j])``.

Topology
--------
Both joint coordinates are periodic, but this testbed treats
``[-pi, pi) x [-pi, pi)`` as a *bounded* box, exactly like
:meth:`env.task.Task.bounds` and :meth:`env.task.Task.distance` (plain
Euclidean, no angular wrap).  The grid is therefore a flat lattice: there are
no wrap-around edges between ``i = n - 1`` and ``i = 0``.  Neighbour expansion
runs on a one-cell "occupied" border, so the search can never leave the box
and needs no bounds test in its inner loop.

Movement model
--------------
8-connectivity with the standard corner rule: a diagonal move is only allowed
when both orthogonal cells between the two cells are free, so the straight
segment between the two cell centres cannot slip through the corner of an
obstacle.  Step costs are ``1`` and ``sqrt(2)`` in cell units and the
heuristic is the admissible octile distance.
"""

from __future__ import annotations

import heapq

import numpy as np

from . import collision, layouts

__all__ = [
    "GRID_N",
    "cell_centers",
    "to_index",
    "to_config",
    "build_grid",
    "free_cells",
    "sample_free",
    "astar",
    "clearance_field",
    "min_clearance",
]

#: Number of cells per joint axis used by the planners.
GRID_N = 360

_SQRT2 = float(np.sqrt(2.0))


def _make_neighbour_table(width: int) -> list[tuple[int, float, int, int]]:
    """8-neighbour table for a padded grid row of width ``width``.

    Each entry is ``(flat offset, cost, corner offset a, corner offset b)``.
    The corner offsets are ``0`` for orthogonal moves.
    """
    table = []
    for dr, dc, cost in (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, _SQRT2),
        (-1, 1, _SQRT2),
        (1, -1, _SQRT2),
        (1, 1, _SQRT2),
    ):
        if dr != 0 and dc != 0:
            table.append((dr * width + dc, cost, dr * width, dc))
        else:
            table.append((dr * width + dc, cost, 0, 0))
    return table


class _GridCache:
    """Derived arrays for one occupancy mask, built once and reused."""

    __slots__ = (
        "occ",
        "n",
        "width",
        "free_flat",
        "theta",
        "padded",
        "neighbours",
        "clearance",
    )

    def __init__(self, occ: np.ndarray):
        self.occ = occ  # keeps the mask alive so id(occ) stays unique
        self.n = int(occ.shape[0])
        self.width = self.n + 2
        self.theta = cell_centers(self.n)
        padded = np.zeros((self.n + 2, self.n + 2), dtype=bool)
        padded[1:-1, 1:-1] = ~occ
        # ``bytes`` lookups are much faster than NumPy scalar indexing and the
        # search loop is nothing but lookups.
        self.padded = padded.tobytes()
        self.neighbours = _make_neighbour_table(self.width)
        self.free_flat = np.flatnonzero(~occ.ravel()).astype(np.int64)
        self.clearance = None


_CACHE: dict[int, _GridCache] = {}


def _cache_for(occ: np.ndarray) -> _GridCache:
    """Return the cached derived arrays for ``occ``, building them if needed."""
    key = id(occ)
    entry = _CACHE.get(key)
    if entry is None or entry.occ is not occ:
        entry = _GridCache(occ)
        _CACHE[key] = entry
    return entry


def cell_centers(n: int = GRID_N) -> np.ndarray:
    """Cell centres along one joint axis (identical to ``cspace_occupancy``)."""
    n = int(n)
    if n <= 0:
        raise ValueError("n must be a positive integer")
    return -np.pi + (np.arange(n, dtype=float) + 0.5) * (2.0 * np.pi / n)


def to_index(q, n: int = GRID_N):
    """Grid indices of one or more configurations.

    Returns an ``int`` array of shape ``(2,)`` for a single configuration and
    ``(..., 2)`` for a batch.  Values are clipped into ``[0, n - 1]``.
    """
    n = int(n)
    delta = 2.0 * np.pi / n
    q = np.asarray(q, dtype=float)
    idx = np.floor((q + np.pi) / delta).astype(np.int64)
    return np.clip(idx, 0, n - 1)


def to_config(idx, n: int = GRID_N):
    """Cell centres of one or more grid indices (inverse of :func:`to_index`)."""
    n = int(n)
    delta = 2.0 * np.pi / n
    return -np.pi + (np.asarray(idx).astype(float) + 0.5) * delta


def build_grid(name: str, n: int = GRID_N, margin: float = 0.0) -> dict:
    """Return the planner-facing description of the C-space grid.

    The result is a dict with exactly these keys:

    ``occ``
        ``bool[n, n]`` occupancy mask; ``occ[i, j]`` is the configuration
        ``(theta[i], theta[j])``.
    ``delta``
        Cell width in radians, ``2 pi / n``.
    ``to_index``
        ``f(q) -> np.ndarray`` of grid indices.
    ``to_config``
        ``f(idx) -> np.ndarray`` of cell-centre configurations.

    ``margin`` inflates every obstacle by that workspace distance before the
    mask is rasterised, which keeps grid paths away from obstacle boundaries.
    """
    polygons = layouts.get_layout(name)
    n = int(n)
    if n <= 0:
        raise ValueError("n must be a positive integer")
    if margin < 0.0:
        raise ValueError("margin must be non-negative")
    occ = collision.cspace_occupancy(polygons, n=n, margin=margin)

    def _index(q):
        return to_index(q, n)

    def _config(idx):
        return to_config(idx, n)

    return {"occ": occ, "delta": 2.0 * np.pi / n, "to_index": _index, "to_config": _config}


def free_cells(grid: dict) -> np.ndarray:
    """Flat indices of every free cell of ``grid`` (cached per mask)."""
    return _cache_for(np.asarray(grid["occ"])).free_flat


def sample_free(
    grid: dict,
    count: int = 1,
    rng: np.random.Generator | None = None,
    jitter: float = 0.5,
):
    """Draw uniform samples from the free part of the configuration space.

    A free cell is drawn uniformly at random and a point is then drawn
    uniformly inside that cell; ``jitter`` is the half-width of the offset in
    cell units (``jitter=0`` returns cell centres).  Proposals that land in an
    occupied cell are redrawn a few times and otherwise replaced by the cell
    centre, so every returned point lies in a free cell of the ``grid`` mask.

    Returns ``(2,)`` when ``count == 1`` and ``(count, 2)`` otherwise.
    """
    occ = np.asarray(grid["occ"])
    n = int(occ.shape[0])
    delta = float(grid["delta"])
    entry = _cache_for(occ)
    theta = entry.theta
    free = entry.free_flat
    if len(free) == 0:
        raise ValueError("the configuration space has no free cells")

    rng = np.random.default_rng() if rng is None else rng
    count = int(count)
    if count <= 0:
        raise ValueError("count must be positive")

    flat = free[rng.integers(0, len(free), size=count)]
    rows, cols = np.divmod(flat, n)
    base = np.stack([theta[rows], theta[cols]], axis=-1)
    if jitter <= 0.0:
        return base[0] if count == 1 else base

    q = base + rng.uniform(-0.5, 0.5, size=(count, 2)) * (jitter * delta)
    cells = to_index(q, n)
    retry = np.flatnonzero(occ[cells[:, 0], cells[:, 1]])
    for _ in range(3):
        if len(retry) == 0:
            break
        q[retry] = base[retry] + (
            rng.uniform(-0.5, 0.5, size=(len(retry), 2)) * (jitter * delta)
        )
        cells = to_index(q[retry], n)
        retry = retry[occ[cells[:, 0], cells[:, 1]]]
    if len(retry):
        q[retry] = base[retry]
    return q[0] if count == 1 else q


def astar(grid: dict, start, goal) -> list[tuple[int, int]]:
    """Shortest 8-connected grid path from ``start`` to ``goal``.

    ``start`` and ``goal`` are grid indices ``(i, j)``.  Returns the list of
    cells from start to goal inclusive, or an empty list when either end is
    occupied or no path exists.
    """
    occ = np.asarray(grid["occ"])
    entry = _cache_for(occ)
    width = entry.width
    free = entry.padded

    si = (int(start[0]) + 1) * width + (int(start[1]) + 1)
    gi = (int(goal[0]) + 1) * width + (int(goal[1]) + 1)
    if not free[si] or not free[gi]:
        return []
    if si == gi:
        return [(si // width - 1, si % width - 1)]

    neighbours = entry.neighbours
    gx, gy = gi // width, gi % width
    octile = _SQRT2 - 1.0

    size = width * width
    g_score = np.full(size, np.inf)
    came_from = np.full(size, -1, dtype=np.int64)
    closed = np.zeros(size, dtype=bool)
    g_score[si] = 0.0

    heap = [(0.0, 0.0, si)]
    push = heapq.heappush
    pop = heapq.heappop

    found = False
    while heap:
        _, _, current = pop(heap)
        if closed[current]:
            continue
        closed[current] = True
        if current == gi:
            found = True
            break
        current_g = g_score[current]
        for offset, cost, corner_a, corner_b in neighbours:
            nb = current + offset
            if not free[nb]:
                continue
            if corner_a and (
                not free[current + corner_a] or not free[current + corner_b]
            ):
                continue
            tentative = current_g + cost
            if tentative < g_score[nb]:
                g_score[nb] = tentative
                came_from[nb] = current
                dr = nb // width - gx
                dc = nb % width - gy
                if dr < 0:
                    dr = -dr
                if dc < 0:
                    dc = -dc
                h = (dr + dc) + octile * (dr if dr < dc else dc)
                # ``-tentative`` breaks ties towards deeper nodes.  With an
                # exact octile heuristic every cell of the start--goal
                # rectangle has the same f, and without the tie-break A*
                # would expand that whole rectangle before reaching the goal.
                push(heap, (tentative + h, -tentative, nb))

    if not found:
        return []

    path: list[tuple[int, int]] = []
    node = gi
    while node != -1:
        path.append((node // width - 1, node % width - 1))
        node = int(came_from[node])
    path.reverse()
    return path


def clearance_field(grid: dict) -> np.ndarray:
    """Distance, in radians, from every cell centre to the nearest obstacle.

    Occupied cells get ``0``; a layout without obstacles gets ``+inf``.
    Computed once per mask with a Euclidean distance transform (SciPy when
    available, otherwise a chessboard brushfire).
    """
    occ = np.asarray(grid["occ"])
    entry = _cache_for(occ)
    if entry.clearance is not None:
        return entry.clearance
    if not occ.any():
        field = np.full(occ.shape, np.inf)
    else:
        try:
            from scipy import ndimage

            field = ndimage.distance_transform_edt(~occ) * float(grid["delta"])
        except Exception:  # pragma: no cover - pure NumPy fallback
            field = _brushfire(occ) * float(grid["delta"])
    entry.clearance = np.asarray(field, dtype=float)
    return entry.clearance


def _brushfire(occ: np.ndarray) -> np.ndarray:
    """Chessboard distance (in cells) from free cells to the nearest obstacle."""
    distance = np.where(occ, 0.0, np.inf)
    step = 0.0
    limit = float(max(occ.shape))
    while np.isinf(distance).any() and step < limit:
        step += 1.0
        reached = np.where(distance <= (step - 1.0), step, np.inf)
        np.minimum(distance[1:, :], reached[:-1, :], out=distance[1:, :])
        np.minimum(distance[:-1, :], reached[1:, :], out=distance[:-1, :])
        np.minimum(distance[:, 1:], reached[:, :-1], out=distance[:, 1:])
        np.minimum(distance[:, :-1], reached[:, 1:], out=distance[:, :-1])
    return distance


def min_clearance(grid: dict, qs) -> float:
    """Smallest clearance (radians) over a configuration or a batch of them."""
    qs = np.asarray(qs, dtype=float)
    if qs.size == 0:
        return float("inf")
    field = clearance_field(grid)
    idx = to_index(qs.reshape(-1, 2), field.shape[0])
    return float(np.min(field[idx[:, 0], idx[:, 1]]))
