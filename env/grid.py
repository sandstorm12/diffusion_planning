import heapq
import numpy as np

from scipy import ndimage
from . import collision, layouts

GRID_N = 360
_SQRT2 = float(np.sqrt(2.0))

_DIRS = (
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, _SQRT2),
    (-1, 1, _SQRT2),
    (1, -1, _SQRT2),
    (1, 1, _SQRT2),
)


def _neighbour_table(width):
    table = []
    for dr, dc, cost in _DIRS:
        if dr != 0 and dc != 0:
            table.append((dr * width + dc, cost, dr * width, dc))
        else:
            table.append((dr * width + dc, cost, 0, 0))

    return table


def cell_centers(n=GRID_N):
    n = int(n)
    if n <= 0:
        raise ValueError('n must be a positive integer')

    return -np.pi + (np.arange(n, dtype=float) + 0.5) * (2.0 * np.pi / n)


class _GridCache:
    def __init__(self, occ):
        self.occ = occ
        self.n = int(occ.shape[0])
        self.width = self.n + 2
        self.theta = cell_centers(self.n)

        padded = np.zeros((self.n + 2, self.n + 2), dtype=bool)
        padded[1:-1, 1:-1] = ~occ
        self.padded = padded.tobytes()
        self.neighbours = _neighbour_table(self.width)
        self.free_flat = np.flatnonzero(~occ.ravel()).astype(np.int64)
        self.clearance = None


_CACHE = {}


def _cache_for(occ):
    key = id(occ)
    entry = _CACHE.get(key)
    if entry is None or entry.occ is not occ:
        entry = _GridCache(occ)
        _CACHE[key] = entry

    return entry


def to_index(q, n=GRID_N):
    n = int(n)
    delta = 2.0 * np.pi / n
    q = np.asarray(q, dtype=float)
    idx = np.floor((q + np.pi) / delta).astype(np.int64)

    return np.clip(idx, 0, n - 1)


def to_config(idx, n=GRID_N):
    n = int(n)
    delta = 2.0 * np.pi / n

    return -np.pi + (np.asarray(idx).astype(float) + 0.5) * delta


def build_grid(name, n=GRID_N, margin=0.0):
    polygons = layouts.get_layout(name)
    n = int(n)
    if n <= 0:
        raise ValueError('n must be a positive integer')
    if margin < 0.0:
        raise ValueError('margin must be non-negative')

    occ = collision.cspace_occupancy(polygons, n=n, margin=margin)

    def _index(q):
        return to_index(q, n)

    def _config(idx):
        return to_config(idx, n)

    return {'occ': occ, 'delta': 2.0 * np.pi / n, 'to_index': _index, 'to_config': _config}


def free_cells(grid):
    return _cache_for(np.asarray(grid['occ'])).free_flat


def _jitter(rng, count, scale):
    return rng.uniform(-0.5, 0.5, size=(count, 2)) * scale


def sample_free(grid, count=1, rng=None, jitter=0.5):
    occ = np.asarray(grid['occ'])
    n = int(occ.shape[0])
    delta = float(grid['delta'])
    entry = _cache_for(occ)
    free = entry.free_flat
    if len(free) == 0:
        raise ValueError('the configuration space has no free cells')

    rng = np.random.default_rng() if rng is None else rng
    count = int(count)
    if count <= 0:
        raise ValueError('count must be positive')

    flat = free[rng.integers(0, len(free), size=count)]
    rows, cols = np.divmod(flat, n)
    base = np.stack([entry.theta[rows], entry.theta[cols]], axis=-1)
    if jitter <= 0.0:
        return base[0] if count == 1 else base

    q = base + _jitter(rng, count, jitter * delta)
    cells = to_index(q, n)
    retry = np.flatnonzero(occ[cells[:, 0], cells[:, 1]])
    for _ in range(3):
        if len(retry) == 0:
            break
        q[retry] = base[retry] + _jitter(rng, len(retry), jitter * delta)
        cells = to_index(q[retry], n)
        retry = retry[occ[cells[:, 0], cells[:, 1]]]
    if len(retry):
        q[retry] = base[retry]

    return q[0] if count == 1 else q


def _octile(node, width, gx, gy, octile):
    dr = abs(node // width - gx)
    dc = abs(node % width - gy)

    return (dr + dc) + octile * min(dr, dc)


def _search(entry, si, gi):
    width = entry.width
    free = entry.padded

    g_score = np.full(width * width, np.inf)
    came_from = np.full(width * width, -1, dtype=np.int64)
    closed = np.zeros(width * width, dtype=bool)
    g_score[si] = 0.0

    gx, gy = gi // width, gi % width
    octile = _SQRT2 - 1.0

    heap = [(0.0, 0.0, si)]
    push = heapq.heappush
    pop = heapq.heappop

    while heap:
        _, _, current = pop(heap)
        if closed[current]:
            continue
        closed[current] = True
        if current == gi:
            return came_from, True

        current_g = g_score[current]
        for offset, cost, corner_a, corner_b in entry.neighbours:
            nb = current + offset
            if not free[nb]:
                continue
            if corner_a and (not free[current + corner_a] or not free[current + corner_b]):
                continue
            tentative = current_g + cost
            if tentative < g_score[nb]:
                g_score[nb] = tentative
                came_from[nb] = current
                push(heap, (tentative + _octile(nb, width, gx, gy, octile), -tentative, nb))

    return came_from, False


def _reconstruct(gi, came_from, width):
    path = []
    node = gi
    while node != -1:
        path.append((node // width - 1, node % width - 1))
        node = int(came_from[node])

    return path[::-1]


def astar(grid, start, goal):
    occ = np.asarray(grid['occ'])
    entry = _cache_for(occ)
    width = entry.width
    free = entry.padded

    si = (int(start[0]) + 1) * width + (int(start[1]) + 1)
    gi = (int(goal[0]) + 1) * width + (int(goal[1]) + 1)
    if not free[si] or not free[gi]:
        return []
    if si == gi:
        return [(si // width - 1, si % width - 1)]

    came_from, found = _search(entry, si, gi)
    if not found:
        return []

    return _reconstruct(gi, came_from, width)


def clearance_field(grid):
    occ = np.asarray(grid['occ'])
    entry = _cache_for(occ)
    if entry.clearance is not None:
        return entry.clearance

    if not occ.any():
        field = np.full(occ.shape, np.inf)
    else:
        field = ndimage.distance_transform_edt(~occ) * float(grid['delta'])

    entry.clearance = np.asarray(field, dtype=float)
    return entry.clearance


def min_clearance(grid, qs):
    qs = np.asarray(qs, dtype=float)
    if qs.size == 0:
        return float('inf')

    field = clearance_field(grid)
    idx = to_index(qs.reshape(-1, 2), field.shape[0])

    return float(np.min(field[idx[:, 0], idx[:, 1]]))
