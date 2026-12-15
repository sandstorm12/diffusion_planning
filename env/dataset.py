import numpy as np

from scipy import ndimage
from . import grid as grid_module, kinematics
from .task import Task, grid_for, polyline_free, polygons_for

SPLIT_SIZES = {'train': 1000, 'val': 100, 'test': 200}

MIN_SEPARATION = 0.5
MAX_SEPARATION = 4.5
BRANCH_SEPARATION = 0.2

_CACHE = {}


def _code(name):
    return int.from_bytes(name.encode('utf-8'), 'little') % (1 << 32)


def seed_sequence(layout, split, seed):
    return np.random.SeedSequence([int(seed) & 0xFFFFFFFF, _code(split), _code(layout)])


def _largest_component(occ):
    occ = np.asarray(occ, dtype=bool)
    n = int(occ.shape[0])
    tiles = np.tile(occ, (3, 3))
    labels, _ = ndimage.label(~tiles, structure=np.ones((3, 3), dtype=int))
    labels = labels[n:2 * n, n:2 * n]
    count = int(labels.max())
    if count <= 1:
        return labels, None

    sizes = np.bincount(labels.ravel())
    return labels, int(np.argmax(sizes[1:])) + 1


def _in_component(grid, labels, biggest, q_start, q_goal):
    if labels is None or biggest is None:
        return True

    cells = grid['to_index'](np.stack([q_start, q_goal]))
    if labels[cells[0, 0], cells[0, 1]] != biggest:
        return False

    return labels[cells[1, 0], cells[1, 1]] == biggest


def _branch_ok(q_goal, p_goal):
    branches = kinematics.ik(p_goal)
    if not any(np.max(np.abs(b - q_goal)) <= 1e-6 for b in branches):
        return False

    for b in branches:
        distance = float(np.linalg.norm(b - q_goal))
        if 1e-6 < distance < BRANCH_SEPARATION:
            return False

    return True


def _connectors_free(grid, polygons, q_start, q_goal):
    start_centre = grid['to_config'](grid['to_index'](q_start))
    goal_centre = grid['to_config'](grid['to_index'](q_goal))

    if not polyline_free(np.stack([q_start, start_centre]), polygons):
        return False

    return polyline_free(np.stack([goal_centre, q_goal]), polygons)


def _admit(grid, polygons, labels, biggest, q_start, q_goal, query_id, layout):
    if not _in_component(grid, labels, biggest, q_start, q_goal):
        return None

    separation = float(np.linalg.norm(grid_module.wrap(q_goal - q_start)))
    if not MIN_SEPARATION <= separation <= MAX_SEPARATION:
        return None

    _, p_goal = kinematics.fk(q_goal)
    if not _branch_ok(q_goal, p_goal):
        return None
    if not _connectors_free(grid, polygons, q_start, q_goal):
        return None

    _, p_start = kinematics.fk(q_start)
    task = Task(q_start, q_goal, p_start, p_goal, layout, query_id)
    if not polyline_free(task.reference_path(), polygons):
        return None

    return task


def make_queries(layout, split='test', seed=0, count=None):
    if split not in SPLIT_SIZES:
        raise KeyError(f'unknown split {split!r}; choose from {sorted(SPLIT_SIZES)}')

    n = SPLIT_SIZES[split] if count is None else int(count)
    key = (layout, split, int(seed), int(n))
    cached = _CACHE.get(key)
    if cached is not None:
        return list(cached)

    grid = grid_for(layout)
    polygons = polygons_for(layout)
    labels, biggest = _largest_component(grid['occ'])
    rng = np.random.default_rng(seed_sequence(layout, split, seed))

    tasks = []
    attempts = 0
    max_attempts = 400 * n
    while len(tasks) < n and attempts < max_attempts:
        attempts += 1
        q_start = grid_module.sample_free(grid, 1, rng)
        q_goal = grid_module.sample_free(grid, 1, rng)

        task = _admit(grid, polygons, labels, biggest, q_start, q_goal, len(tasks), layout)
        if task is not None:
            tasks.append(task)

    if len(tasks) < n:
        raise RuntimeError(
            f'{layout}/{split}: only {len(tasks)} of {n} queries admitted after '
            f'{attempts} attempts; the free space is too fragmented for this layout'
        )

    _CACHE[key] = tuple(tasks)
    return list(_CACHE[key])
