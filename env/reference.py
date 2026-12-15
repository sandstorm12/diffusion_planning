import numpy as np

from . import grid as grid_module

RESAMPLE_COUNT = 32


def polyline_length(path):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or len(path) < 2:
        return 0.0

    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def _cumulative(path):
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)

    return np.concatenate([[0.0], np.cumsum(lengths)])


def resample(path, count=RESAMPLE_COUNT):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2:
        raise ValueError('path must have shape (M, 2)')

    count = int(count)
    if count < 2:
        raise ValueError('count must be at least 2')
    if len(path) == 0:
        raise ValueError('path must contain at least one point')
    if len(path) == 1:
        return np.repeat(path, count, axis=0)
    if len(path) == count:
        return path.copy()

    cumulative = _cumulative(path)
    total = float(cumulative[-1])
    if total <= 0.0:
        return np.repeat(path[:1], count, axis=0)

    target = np.linspace(0.0, total, count)
    return np.stack(
        [
            np.interp(target, cumulative, path[:, 0]),
            np.interp(target, cumulative, path[:, 1]),
        ],
        axis=-1,
    )


def _bisect(path, i, lo, hi, motion_valid):
    checks = 0
    while hi - lo > 1:
        mid = (lo + hi) // 2
        checks += 1
        if motion_valid(path[i], path[mid]):
            lo = mid
        else:
            hi = mid

    return lo, checks


def shortcut(path, motion_valid, max_checks=None):
    path = np.asarray(path, dtype=float)
    n = len(path)
    if n <= 2:
        return path.copy()

    out = [path[0]]
    checks = 0
    i = 0
    while i < n - 1:
        if max_checks is not None and checks >= max_checks:
            out.extend(path[i + 1 :])
            break

        best = i + 1
        step = 2
        while i + step < n:
            checks += 1
            if not motion_valid(path[i], path[i + step]):
                break
            best = i + step
            step *= 2
            if max_checks is not None and checks >= max_checks:
                break

        best, extra = _bisect(path, i, best, min(n - 1, i + step), motion_valid)
        checks += extra
        out.append(path[best])
        i = best

    return np.asarray(out, dtype=float)


def _grid_path(task, grid):
    start = grid['to_index'](task.q_start)
    goal = grid['to_index'](task.q_goal)
    cells = grid_module.astar(grid, start, goal)
    q_start = np.asarray(task.q_start, dtype=float)
    q_goal = np.asarray(task.q_goal, dtype=float)

    if not cells:
        return np.stack([q_start, q_goal])

    body = grid['to_config'](np.asarray(cells, dtype=float))
    path = np.vstack([q_start[None], body, q_goal[None]])

    return np.unwrap(path, axis=0, period=2.0 * np.pi)


def _drop_repeats(path):
    keep = np.ones(len(path), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12

    return path[keep]


def plan_reference(task, count=RESAMPLE_COUNT, shorten=False, max_checks=400):
    path = _drop_repeats(_grid_path(task, task.grid))

    if shorten:
        path = shortcut(path, task.is_motion_valid, max_checks=max_checks)

    return resample(path, count)
