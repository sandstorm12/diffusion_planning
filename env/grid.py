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


def cell_centers(n=GRID_N):
    n = int(n)
    if n <= 0:
        raise ValueError('n must be a positive integer')

    return -np.pi + (np.arange(n, dtype=float) + 0.5) * (2.0 * np.pi / n)


class _GridCache:
    def __init__(self, occ):
        self.occ = occ
        self.n = int(occ.shape[0])
        self.theta = cell_centers(self.n)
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


def wrap(q):
    return (np.asarray(q, dtype=float) + np.pi) % (2.0 * np.pi) - np.pi


def lift(q_start, q_goal):
    q_start = np.asarray(q_start, dtype=float)
    q_goal = np.asarray(q_goal, dtype=float)

    return q_start + wrap(q_goal - q_start)


def to_index(q, n=GRID_N):
    n = int(n)
    delta = 2.0 * np.pi / n
    q = np.asarray(q, dtype=float)
    idx = np.floor((wrap(q) + np.pi) / delta).astype(np.int64)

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


def _octile(node, goal, n, octile):
    dr = abs(int(node[0]) - int(goal[0]))
    dc = abs(int(node[1]) - int(goal[1]))
    dr = min(dr, n - dr)
    dc = min(dc, n - dc)

    return max(dr, dc) + octile * min(dr, dc)


def _search(occ, start, goal):
    n = int(occ.shape[0])
    free = ~occ
    g_score = np.full(n * n, np.inf)
    came_from = np.full(n * n, -1, dtype=np.int64)
    closed = np.zeros(n * n, dtype=bool)
    si = int(start[0]) * n + int(start[1])
    gi = int(goal[0]) * n + int(goal[1])
    g_score[si] = 0.0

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

        r, c = divmod(current, n)
        current_g = g_score[current]
        for dr, dc, cost in _DIRS:
            a = (r + dr) % n
            b = (c + dc) % n
            if not free[a, b]:
                continue
            if dr and dc:
                if not free[(r + dr) % n, c] or not free[r, (c + dc) % n]:
                    continue
            nb = a * n + b
            tentative = current_g + cost
            if tentative < g_score[nb]:
                g_score[nb] = tentative
                came_from[nb] = current
                h = _octile((a, b), goal, n, octile)
                push(heap, (tentative + h, -tentative, nb))

    return came_from, False


def astar(grid, start, goal):
    occ = np.asarray(grid['occ'])
    n = int(occ.shape[0])
    si = (int(start[0]) % n, int(start[1]) % n)
    gi = (int(goal[0]) % n, int(goal[1]) % n)
    if occ[si] or occ[gi]:
        return []
    if si == gi:
        return [si]

    came_from, found = _search(occ, si, gi)
    if not found:
        return []

    path = []
    node = gi[0] * n + gi[1]
    while node != -1:
        path.append((node // n, node % n))
        node = int(came_from[node])

    return path[::-1]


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
