import numpy as np

from scipy.sparse import coo_matrix
from . import collision, grid as grid_module

SDF_CLIP = 0.15
BLOCK = 8
_SQRT2 = float(np.sqrt(2.0))


def config_to_index(q, n=grid_module.GRID_N):
    q = np.asarray(q, dtype=float).reshape(-1)
    if q.shape != (2,):
        raise ValueError('q must contain exactly two joint angles')

    i, j = grid_module.to_index(q, int(n))
    return int(i), int(j)


def index_to_config(i, j, n=grid_module.GRID_N):
    idx = np.array([int(i), int(j)], dtype=float)

    return np.asarray(grid_module.to_config(idx, int(n)), dtype=float)


class _CallableGrid(dict):
    def __call__(self):
        return self


class Cspace:
    def __init__(self, occ, delta, sdf, sdf45, free_idx, graph):
        self.occ = occ
        self.delta = delta
        self.sdf = sdf
        self.sdf45 = sdf45
        self.free_idx = free_idx
        self.graph = graph

    @property
    def n(self):
        return int(self.occ.shape[0])

    def to_index(self, q):
        return grid_module.to_index(q, self.n)

    def to_config(self, idx):
        return grid_module.to_config(idx, self.n)

    def grid(self):
        return _CallableGrid(
            occ=self.occ,
            delta=self.delta,
            to_index=self.to_index,
            to_config=self.to_config,
            graph=self.graph,
        )

    def cond_map(self):
        return self.sdf45.reshape(-1)

    def sample_free(self, rng=None):
        if self.free_idx.size == 0:
            raise ValueError('the configuration space has no free cells')

        rng = np.random.default_rng() if rng is None else rng
        flat = int(self.free_idx[int(rng.integers(0, self.free_idx.size))])
        i, j = divmod(flat, self.n)
        return index_to_config(i, j, self.n)

    @classmethod
    def from_occupancy(cls, occ, delta=None):
        occ = np.asarray(occ, dtype=bool)
        if occ.ndim != 2 or occ.shape[0] != occ.shape[1]:
            raise ValueError('occ must be a square (n, n) mask')

        n = int(occ.shape[0])
        if n % BLOCK != 0:
            raise ValueError(f'n must be a multiple of {BLOCK} for the block-mean sdf45')

        delta = 2.0 * np.pi / n if delta is None else float(delta)
        if not np.isclose(delta, 2.0 * np.pi / n):
            raise ValueError('delta must equal 2*pi/n')

        clearance = grid_module.clearance_field({'occ': occ, 'delta': delta})
        sdf = np.minimum(np.asarray(clearance, dtype=float), SDF_CLIP)
        sdf = sdf.astype(np.float32)

        free_idx = np.flatnonzero(~occ.ravel()).astype(np.int64)
        return cls(occ, delta, sdf, _block_mean(sdf, n), free_idx, _build_graph(occ))


def _block_mean(sdf, n):
    blocks = sdf.reshape(n // BLOCK, BLOCK, n // BLOCK, BLOCK)
    sdf45 = blocks.mean(axis=(1, 3), dtype=np.float64) / SDF_CLIP

    return sdf45.astype(np.float32)


def build_cspace(polygons, n=grid_module.GRID_N, margin=0.0):
    n = int(n)
    if n <= 0:
        raise ValueError('n must be a positive integer')
    if margin < 0.0:
        raise ValueError('margin must be non-negative')

    occ = collision.cspace_occupancy(polygons, n=n, margin=margin)
    return Cspace.from_occupancy(occ, 2.0 * np.pi / n)


def _edge_sets(free, node, n):
    sources = []
    targets = []
    costs = []

    ok = free[:, :-1] & free[:, 1:]
    u = node[:, :-1][ok]
    sources.append(u)
    targets.append(u + 1)
    costs.append(np.full(u.size, 1.0))

    ok = free[:-1, :] & free[1:, :]
    u = node[:-1, :][ok]
    sources.append(u)
    targets.append(u + n)
    costs.append(np.full(u.size, 1.0))

    ok = free[:-1, :-1] & free[1:, 1:] & free[1:, :-1] & free[:-1, 1:]
    u = node[:-1, :-1][ok]
    sources.append(u)
    targets.append(u + n + 1)
    costs.append(np.full(u.size, _SQRT2))

    ok = free[:-1, 1:] & free[1:, :-1] & free[1:, 1:] & free[:-1, :-1]
    u = node[:-1, 1:][ok]
    sources.append(u)
    targets.append(u + n - 1)
    costs.append(np.full(u.size, _SQRT2))

    return sources, targets, costs


def _build_graph(occ):
    occ = np.asarray(occ, dtype=bool)
    n = int(occ.shape[0])
    size = n * n
    node = np.arange(size, dtype=np.int64).reshape(n, n)

    sources, targets, costs = _edge_sets(~occ, node, n)
    u = np.concatenate(sources)
    v = np.concatenate(targets)
    w = np.concatenate(costs)
    rows = np.concatenate([u, v])
    cols = np.concatenate([v, u])
    data = np.concatenate([w, w])

    return coo_matrix((data, (rows, cols)), shape=(size, size)).tocsr()
