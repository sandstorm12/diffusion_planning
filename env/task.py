import numpy as np

from scipy import ndimage
from . import collision, cspace as cspace_module, grid as grid_module
from . import kinematics, layouts, reference

GRID_MARGIN = 0.05
GOAL_TOL = 0.05
MOTION_STEP_DEG = 0.2

REFERENCE_COUNT = reference.RESAMPLE_COUNT


def _densify(qs, step):
    chunks = [qs[:1]]
    for a, b in zip(qs[:-1], qs[1:]):
        dq = b - a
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


def free_configs(p, layout):
    grid = grid_for(layout)
    out = []
    for q in kinematics.ik(p):
        i, j = cspace_module.config_to_index(q, grid['occ'].shape[0])
        if not grid['occ'][i, j]:
            out.append(q)

    return out


_COMPONENTS = {}


def _largest_component(layout):
    flat = _COMPONENTS.get(layout)
    if flat is None:
        occ = grid_for(layout)['occ']
        labels, _ = ndimage.label(~occ, structure=np.ones((3, 3), dtype=int))
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        flat = np.flatnonzero(labels.ravel() == int(np.argmax(sizes)))
        _COMPONENTS[layout] = flat

    return flat


def sample_free_config(layout, rng=None):
    grid = grid_for(layout)
    rng = np.random.default_rng() if rng is None else rng
    flat = _largest_component(layout)
    pick = int(flat[rng.integers(0, len(flat))])
    n = grid['occ'].shape[0]

    return grid['to_config'](np.array(np.divmod(pick, n), dtype=float))


def goal_configs(p_goal, q_start, layout):
    q_start = np.asarray(q_start, dtype=float).reshape(2)
    p_start = kinematics.fk(q_start)[1]
    found = []
    for q_goal in free_configs(p_goal, layout):
        task = Task(q_start, q_goal, p_start, p_goal, layout, 0)
        if task.path_free(task.reference_path()):
            found.append((task.reference_length(), q_goal))

    return [q for _, q in sorted(found, key=lambda item: item[0])]


def task_from_points(p_start, p_goal, layout, query_id=0):
    p_start = np.asarray(p_start, dtype=float).reshape(2)
    p_goal = np.asarray(p_goal, dtype=float).reshape(2)
    starts = free_configs(p_start, layout)
    if not starts:
        raise ValueError(f'no collision-free configuration for start {p_start}')

    for q_start in starts:
        goals = goal_configs(p_goal, q_start, layout)
        if goals:
            return Task(q_start, goals[0], p_start, p_goal, layout, query_id)

    raise ValueError(f'no collision-free path to goal {p_goal}')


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

        delta = qb - qa
        distance = float(np.linalg.norm(delta))
        if distance <= step or distance == 0.0:
            return qb.copy()

        return qa + delta * (float(step) / distance)

    def distance(self, qa, qb):
        return float(np.linalg.norm(np.asarray(qa, float) - np.asarray(qb, float)))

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
