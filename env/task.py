import numpy as np

from . import collision, cspace as cspace_module, grid as grid_module, kinematics, layouts, reference

GRID_MARGIN = 0.05
GOAL_TOL = 0.05
MOTION_STEP_DEG = 0.2

REFERENCE_COUNT = reference.RESAMPLE_COUNT


def _densify(qs, step):
    chunks = [qs[:1]]
    for a, b in zip(qs[:-1], qs[1:]):
        dq = grid_module.wrap(b - a)
        n = max(1, int(np.ceil(float(np.max(np.abs(dq))) / step)))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        chunks.append(a[None, :] + t * dq[None, :])

    return np.vstack(chunks)


def polyline_free(qs, polygons, step_deg=MOTION_STEP_DEG):
    qs = np.asarray(qs, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 2:
        raise ValueError('qs must have shape (N, 2)')
    if len(qs) == 0:
        return True

    step = np.deg2rad(float(step_deg))
    if step <= 0.0:
        raise ValueError('step_deg must be positive')

    q = _densify(qs, step)
    elbow, tip = kinematics.fk(q)
    base = np.zeros_like(elbow)
    starts = np.concatenate([base, elbow])
    ends = np.concatenate([elbow, tip])

    for poly in polygons:
        poly = np.asarray(poly, dtype=float)
        if len(poly) < 3:
            continue
        if np.any(collision._segments_hit_polygon(starts, ends, poly)):
            return False

    return True


class _LayoutContext:
    def __init__(self, name, polygons, grid):
        self.name = name
        self.polygons = polygons
        self.grid = grid
        self.reference_paths = {}
        self.cspace = None


_CONTEXTS = {}


def _context(name):
    if name not in layouts.LAYOUTS:
        raise KeyError(f'unknown layout {name!r}; choose from {sorted(layouts.LAYOUTS)}')

    ctx = _CONTEXTS.get(name)
    if ctx is None:
        ctx = _LayoutContext(
            name,
            layouts.get_layout(name),
            grid_module.build_grid(name, margin=GRID_MARGIN),
        )
        _CONTEXTS[name] = ctx

    return ctx


def polygons_for(name):
    return _context(name).polygons


def grid_for(name):
    return _context(name).grid


def cspace_for(name):
    ctx = _context(name)
    if ctx.cspace is None:
        ctx.cspace = cspace_module.Cspace.from_occupancy(ctx.grid['occ'], ctx.grid['delta'])

    return ctx.cspace


class Task:
    def __init__(self, q_start, q_goal, p_start, p_goal, layout, query_id):
        self.q_start = np.asarray(q_start, dtype=float).reshape(2)
        self.q_goal = np.asarray(q_goal, dtype=float).reshape(2)
        self.p_start = np.asarray(p_start, dtype=float).reshape(2)
        self.p_goal = np.asarray(p_goal, dtype=float).reshape(2)
        self.layout = layout
        self.query_id = query_id

    def is_state_valid(self, q):
        cs = cspace_for(self.layout)
        i, j = cspace_module.config_to_index(q, cs.n)

        return bool(not cs.occ[i, j])

    def is_motion_valid(self, qa, qb):
        qa = np.asarray(qa, dtype=float).reshape(2)
        qb = np.asarray(qb, dtype=float).reshape(2)

        return polyline_free(np.stack([qa, qb]), _context(self.layout).polygons, MOTION_STEP_DEG)

    def path_free(self, qs):
        return polyline_free(qs, _context(self.layout).polygons, MOTION_STEP_DEG)

    def sample_free(self, rng=None):
        return self.cspace.sample_free(rng)

    def sample_batch(self, count, rng=None):
        return grid_module.sample_free(grid_for(self.layout), count, rng)

    def steer(self, qa, qb, step=0.05):
        qa = np.asarray(qa, dtype=float).reshape(2)
        qb = np.asarray(qb, dtype=float).reshape(2)

        delta = grid_module.wrap(qb - qa)
        distance = float(np.linalg.norm(delta))
        if distance <= step or distance == 0.0:
            return qa + delta

        return qa + delta * (float(step) / distance)

    def distance(self, qa, qb):
        delta = grid_module.wrap(np.asarray(qb, float) - np.asarray(qa, float))

        return float(np.linalg.norm(delta))

    def goal_test(self, q):
        _, tip = kinematics.fk(np.asarray(q, dtype=float).reshape(2))

        return bool(float(np.linalg.norm(tip - self.p_goal)) <= GOAL_TOL)

    def reference_path(self):
        ctx = _context(self.layout)
        key = (self.query_id, self.q_start.tobytes(), self.q_goal.tobytes())

        path = ctx.reference_paths.get(key)
        if path is None:
            path = reference.plan_reference(self, REFERENCE_COUNT)
            ctx.reference_paths[key] = path

        return path.copy()

    def reference_length(self):
        return reference.polyline_length(self.reference_path())

    @property
    def bounds(self):
        return -np.pi * np.ones(2), np.pi * np.ones(2)

    @property
    def cspace(self):
        return cspace_for(self.layout)

    @property
    def grid(self):
        return self.cspace.grid()

    def cond_map(self):
        return self.cspace.cond_map()

    def with_start(self, q_start):
        q_start = np.asarray(q_start, dtype=float).reshape(2)
        _, tip = kinematics.fk(q_start)

        return Task(
            q_start=q_start,
            q_goal=self.q_goal,
            p_start=tip,
            p_goal=self.p_goal,
            layout=self.layout,
            query_id=self.query_id,
        )
