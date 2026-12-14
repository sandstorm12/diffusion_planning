"""Path post-processing and the reference planner.

This module is pure geometry: everything works on ``(M, 2)`` arrays of joint
angles and needs no layout, no collision checker and no environment.  It is
imported by :mod:`env.task` (which supplies the grid search and the collision
checker) and by :mod:`env.scoring` (which uses :func:`resample` so that every
planner is measured on the same number of waypoints).

Reference path
--------------
The reference plan is the 8-connected grid path from the cell containing
``q_start`` to the cell containing ``q_goal``, pinned to the exact start and
goal configurations, and resampled to ``T = 32`` waypoints by arc length.

It deliberately does *not* shortcut.  Measurements on this testbed (see the
report in ``env/check_env_api.py``) show that shortening the grid path and then
resampling it to 32 points produces chords that cut obstacle corners: at the
1 degree C-space resolution the shortened 32-point path was collision-free for
only 20 of 34 sampled ``cluttered`` queries, which would make the *calibration*
planner itself score ``validity < 1``.  :func:`shortcut` is therefore available
but not used by default (``plan_reference(..., shorten=True)`` opts in).
"""

from __future__ import annotations

import numpy as np

from . import grid as grid_module

__all__ = [
    "RESAMPLE_COUNT",
    "polyline_length",
    "resample",
    "shortcut",
    "plan_reference",
]

#: Number of waypoints every plan is compared on.
RESAMPLE_COUNT = 32


def polyline_length(path) -> float:
    """Total Euclidean length of a polyline of joint configurations."""
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or len(path) < 2:
        return 0.0
    return float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))


def resample(path, count: int = RESAMPLE_COUNT) -> np.ndarray:
    """Resample a polyline to ``count`` points uniformly in arc length.

    The first and the last point are reproduced exactly, so resampling never
    moves a plan's end points.  A path that already has exactly ``count``
    points is returned unchanged: without that rule the metric would not be
    idempotent (re-cutting a polyline that is already at the target resolution
    shortens it by up to ~1.5% on a winding path), and the reference plan would
    not score exactly 1.  A path whose points all coincide is returned as
    ``count`` copies of the first point.
    """
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2:
        raise ValueError("path must have shape (M, 2)")
    count = int(count)
    if count < 2:
        raise ValueError("count must be at least 2")
    if len(path) == 0:
        raise ValueError("path must contain at least one point")
    if len(path) == 1:
        return np.repeat(path, count, axis=0)
    if len(path) == count:
        return path.copy()


    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(lengths)])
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


def shortcut(path, motion_valid, max_checks: int | None = None) -> np.ndarray:
    """Greedily replace sub-paths by straight segments that stay collision-free.

    ``motion_valid(a, b)`` must be the same segment test the planner and the
    environment use.  Every emitted segment is accepted only after it has been
    verified, so the returned polyline is collision-free whenever the input
    polyline was.

    ``max_checks`` bounds the number of calls to ``motion_valid``; when the
    budget is exhausted the remaining input path is appended unchanged.
    """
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
        lo, hi = best, min(n - 1, i + step)
        while hi - lo > 1:
            mid = (lo + hi) // 2
            checks += 1
            if motion_valid(path[i], path[mid]):
                lo = mid
            else:
                hi = mid
        best = lo
        out.append(path[best])
        i = best
    return np.asarray(out, dtype=float)


def plan_reference(
    task,
    count: int = RESAMPLE_COUNT,
    shorten: bool = False,
    max_checks: int | None = 400,
) -> np.ndarray:
    """Reference plan for ``task`` as a ``(count, 2)`` array of joint angles.

    The plan is the grid search of :func:`env.grid.astar` between the cells of
    ``q_start`` and ``q_goal``, with the exact endpoints prepended/appended,
    resampled to ``count`` waypoints.  When the grid search fails (either end
    occupied or the two configurations lie in different connected components)
    the plan degenerates to the straight segment ``q_start -> q_goal``.

    ``shorten=True`` additionally runs :func:`shortcut`, which is off by
    default -- see the module docstring.
    """
    grid = task.grid
    cell_start = grid["to_index"](task.q_start)
    cell_goal = grid["to_index"](task.q_goal)
    cells = grid_module.astar(grid, cell_start, cell_goal)

    if cells:
        body = grid["to_config"](np.asarray(cells, dtype=float))
        path = np.vstack(
            [
                np.asarray(task.q_start, float)[None],
                body,
                np.asarray(task.q_goal, float)[None],
            ]
        )
    else:
        path = np.stack(
            [np.asarray(task.q_start, float), np.asarray(task.q_goal, float)]
        )

    keep = np.ones(len(path), dtype=bool)
    keep[1:] = np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-12
    path = path[keep]

    if shorten:
        path = shortcut(path, task.is_motion_valid, max_checks=max_checks)
    return resample(path, count)
