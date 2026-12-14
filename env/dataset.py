"""Deterministic query sets ("datasets") of planning problems.

A query is a pair of collision-free configurations on one layout.  Both are
drawn uniformly from the free part of the configuration space, restricted to
the largest connected component of the planning grid so that a path is likely
to exist, and a candidate is only admitted when

* the two configurations are between ``MIN_SEPARATION`` and
  ``MAX_SEPARATION`` radians apart,
* the two inverse-kinematics branches of ``p_goal`` are at least
  ``BRANCH_SEPARATION`` apart, so "the other elbow solution" can never be
  mistaken for the goal,
* the straight segments from each configuration to its grid cell centre are
  collision-free (the reference path is pinned to the exact end points, and
  those two short connectors are the price of that),
* the reference plan is collision-free after resampling to 32 waypoints.

The last condition makes every admitted query solvable *at the scoring
resolution*: a plan that satisfies the reference baseline with 32 waypoints
exists by construction, which is what allows the calibration test to require
``validity == 1``.

Everything is a function of ``(layout, split, seed)`` only, so two processes
build byte-identical query sets.
"""

from __future__ import annotations

import numpy as np

from . import grid as grid_module
from . import kinematics
from .task import Task, grid_for, polyline_free, polygons_for

__all__ = ["SPLIT_SIZES", "make_queries", "seed_sequence"]

#: Number of queries per split.
SPLIT_SIZES = {"train": 1000, "val": 100, "test": 200}

#: Admitted joint-space separation of start and goal.
MIN_SEPARATION = 0.5
MAX_SEPARATION = 4.5

#: Minimum joint-space distance between the two IK branches of ``p_goal``.
BRANCH_SEPARATION = 0.2

_CACHE: dict[tuple[str, str, int, int], tuple] = {}


def _code(name: str) -> int:
    """A stable 32-bit code for a name (``hash()`` is salted per process)."""
    return int.from_bytes(name.encode("utf-8"), "little") % (1 << 32)


def seed_sequence(layout: str, split: str, seed: int) -> np.random.SeedSequence:
    """The seed sequence that defines the query set ``(layout, split, seed)``."""
    return np.random.SeedSequence([int(seed) & 0xFFFFFFFF, _code(split), _code(layout)])


def _largest_component(occ: np.ndarray):
    """Labels of the free space and the label of its largest component.

    Connectivity is 8-connected, i.e. slightly optimistic with respect to the
    corner rule of the grid search; the reference-plan admission test catches
    the rare configurations that only look connected.
    """
    try:
        from scipy import ndimage

        labels, count = ndimage.label(~occ, structure=np.ones((3, 3), dtype=int))
    except Exception:  # pragma: no cover - NumPy-only installations
        return None, None
    if count <= 1:
        return labels, None
    sizes = np.bincount(labels.ravel())
    return labels, int(np.argmax(sizes[1:])) + 1


def make_queries(
    layout: str, split: str = "test", seed: int = 0, count: int | None = None
) -> list[Task]:
    """Build (and cache) the query set of ``(layout, split, seed)``."""
    if split not in SPLIT_SIZES:
        raise KeyError(f"unknown split {split!r}; choose from {sorted(SPLIT_SIZES)}")
    n = SPLIT_SIZES[split] if count is None else int(count)
    key = (layout, split, int(seed), int(n))
    cached = _CACHE.get(key)
    if cached is not None:
        return list(cached)

    grid = grid_for(layout)
    polygons = polygons_for(layout)
    labels, biggest = _largest_component(grid["occ"])
    rng = np.random.default_rng(seed_sequence(layout, split, seed))

    tasks: list[Task] = []
    attempts = 0
    max_attempts = 400 * n
    while len(tasks) < n and attempts < max_attempts:
        attempts += 1
        q_start = grid_module.sample_free(grid, 1, rng)
        q_goal = grid_module.sample_free(grid, 1, rng)

        if labels is not None and biggest is not None:
            cells = grid["to_index"](np.stack([q_start, q_goal]))
            if labels[cells[0, 0], cells[0, 1]] != biggest:
                continue
            if labels[cells[1, 0], cells[1, 1]] != biggest:
                continue

        separation = float(np.linalg.norm(q_goal - q_start))
        if not MIN_SEPARATION <= separation <= MAX_SEPARATION:
            continue

        _, p_goal = kinematics.fk(q_goal)
        branches = kinematics.ik(p_goal)
        if not any(np.max(np.abs(b - q_goal)) <= 1e-6 for b in branches):
            continue
        if any(
            float(np.linalg.norm(b - q_goal)) < BRANCH_SEPARATION
            for b in branches
            if float(np.linalg.norm(b - q_goal)) > 1e-6
        ):
            continue

        # The reference path is pinned to the exact end points, so the two
        # connectors to the grid cells have to be collision-free.
        start_centre = grid["to_config"](grid["to_index"](q_start))
        goal_centre = grid["to_config"](grid["to_index"](q_goal))
        if not polyline_free(np.stack([q_start, start_centre]), polygons):
            continue
        if not polyline_free(np.stack([goal_centre, q_goal]), polygons):
            continue

        _, p_start = kinematics.fk(q_start)
        task = Task(
            q_start=q_start,
            q_goal=q_goal,
            p_start=p_start,
            p_goal=p_goal,
            layout=layout,
            query_id=len(tasks),
        )
        if not polyline_free(task.reference_path(), polygons):
            continue
        tasks.append(task)

    if len(tasks) < n:
        raise RuntimeError(
            f"{layout}/{split}: only {len(tasks)} of {n} queries admitted after "
            f"{attempts} attempts; the free space is too fragmented for this layout"
        )

    _CACHE[key] = tuple(tasks)
    return list(_CACHE[key])
