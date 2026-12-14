"""The planner-facing view of a planning problem.

A :class:`Task` is an immutable description of one start/goal problem on one
layout.  Everything a planner is allowed to use is reached through its methods:
validity checks, free-space sampling, steering, distances, the goal test and
the reference plan.  Nothing planner-specific (no tree, no roadmap, no
network input) lives here.

The layout resources a task needs -- obstacle polygons, the C-space grid and
its :class:`env.cspace.Cspace`, and the cache of reference plans -- are built
once per layout and shared by every task on that layout, so :class:`Task`
carries only the six fields the contract asks for.

Batched motion check
--------------------
:func:`polyline_free` is the segment test used by the environment, the planners
and the scorer.  It is exactly ``env.collision.path_free(qs, polygons, 0.2)``
-- same 0.2 degree supersampling, same closed-obstacle kernel -- but it hands
*both* links of all samples to ``env.collision._segments_hit_polygon`` in a
single call per polygon.  The published kernel spends most of its time in fixed
per-call NumPy overhead (~90 us per call regardless of sample count), so
batching the two links and the whole polyline cuts a motion check from ~400 us
to ~100 us on a one-obstacle layout.  ``env/check_env_api.py`` verifies the
equivalence against ``collision.path_free`` on random polylines.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import (
    collision,
    cspace as cspace_module,
    grid as grid_module,
    kinematics,
    layouts,
    reference,
)

__all__ = [
    "GRID_MARGIN",
    "GOAL_TOL",
    "MOTION_STEP_DEG",
    "Task",
    "cspace_for",
    "grid_for",
    "polygons_for",
    "polyline_free",
]

#: Obstacles are inflated by this workspace distance before the planning grid
#: is rasterised, so a free cell of the planning grid is a configuration that
#: keeps the arm at least ``GRID_MARGIN`` away from every obstacle.  That is
#: what keeps grid paths away from obstacle boundaries once they are resampled.
GRID_MARGIN = 0.05

#: End-effector tolerance of :meth:`Task.goal_test` (workspace units).
GOAL_TOL = 0.05

#: Supersampling step of the motion check, in degrees.
MOTION_STEP_DEG = 0.2

#: Number of waypoints of a reference plan.
REFERENCE_COUNT = reference.RESAMPLE_COUNT


def polyline_free(qs, polygons, step_deg: float = MOTION_STEP_DEG) -> bool:
    """True when a joint-space polyline is collision-free.

    Equivalent to ``env.collision.path_free(qs, polygons, step_deg)``: every
    segment is supersampled at ``step_deg`` and every sample is checked against
    the closed obstacle polygons, for both links.
    """
    qs = np.asarray(qs, dtype=float)
    if qs.ndim != 2 or qs.shape[1] != 2:
        raise ValueError("qs must have shape (N, 2)")
    if len(qs) == 0:
        return True
    step = np.deg2rad(float(step_deg))
    if step <= 0.0:
        raise ValueError("step_deg must be positive")

    chunks = [qs[:1]]
    for a, b in zip(qs[:-1], qs[1:]):
        dq = b - a
        n = max(1, int(np.ceil(float(np.max(np.abs(dq))) / step)))
        t = np.linspace(0.0, 1.0, n + 1)[1:, None]
        chunks.append(a[None, :] + t * dq[None, :])
    q = np.vstack(chunks)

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


@dataclass
class _LayoutContext:
    """Resources shared by every task on one layout."""

    name: str
    polygons: list
    grid: dict
    reference_paths: dict = field(default_factory=dict)
    cspace: cspace_module.Cspace | None = None


_CONTEXTS: dict[str, _LayoutContext] = {}


def _context(name: str) -> _LayoutContext:
    """Return (and lazily build) the shared resources of a layout."""
    if name not in layouts.LAYOUTS:
        raise KeyError(f"unknown layout {name!r}; choose from {sorted(layouts.LAYOUTS)}")
    ctx = _CONTEXTS.get(name)
    if ctx is None:
        ctx = _LayoutContext(
            name=name,
            polygons=layouts.get_layout(name),
            grid=grid_module.build_grid(name, margin=GRID_MARGIN),
        )
        _CONTEXTS[name] = ctx
    return ctx


def polygons_for(name: str):
    """Validated obstacle polygons of a layout (shared, do not mutate)."""
    return _context(name).polygons


def grid_for(name: str) -> dict:
    """The C-space grid dict of a layout (shared, do not mutate)."""
    return _context(name).grid


def cspace_for(name: str) -> cspace_module.Cspace:
    """The :class:`env.cspace.Cspace` of a layout (shared, do not mutate).

    Built once on first access and cached in the layout context.  It reuses the
    occupancy array of :func:`grid_for` -- the planning grid that the reference
    planner, the scorer and the A* adapter already use -- so every consumer
    sees exactly the same occupancy mask, distance field and graph.
    """
    ctx = _context(name)
    if ctx.cspace is None:
        ctx.cspace = cspace_module.Cspace.from_occupancy(
            ctx.grid["occ"], ctx.grid["delta"]
        )
    return ctx.cspace


@dataclass(frozen=True)
class Task:
    """One planning problem: a start, a goal, a goal position and a layout."""

    q_start: np.ndarray
    q_goal: np.ndarray
    p_start: np.ndarray
    p_goal: np.ndarray
    layout: str
    query_id: int

    def __post_init__(self):
        for name in ("q_start", "q_goal", "p_start", "p_goal"):
            value = np.asarray(getattr(self, name), dtype=float).reshape(2)
            object.__setattr__(self, name, value)

    # -- validity ---------------------------------------------------------
    def is_state_valid(self, q) -> bool:
        """True when the planning grid cell containing ``q`` is free.

        This is the planner's state test, so it agrees cell-for-cell with
        :attr:`Cspace.occ` (and therefore with the graph and the diffusion
        condition).  The planning grid inflates obstacles by
        :data:`GRID_MARGIN`, so the test is conservative by that workspace
        distance; it can reject a configuration that is merely close to an
        obstacle.  The exact geometric test is :meth:`is_motion_valid`, which
        is the same function the environment uses for its collision flag.
        """
        cs = cspace_for(self.layout)
        i, j = cspace_module.config_to_index(q, cs.n)
        return bool(not cs.occ[i, j])

    def is_motion_valid(self, qa, qb) -> bool:
        """True when the straight joint-space segment ``qa -> qb`` is free."""
        qa = np.asarray(qa, dtype=float).reshape(2)
        qb = np.asarray(qb, dtype=float).reshape(2)
        return polyline_free(
            np.stack([qa, qb]), _context(self.layout).polygons, MOTION_STEP_DEG
        )

    def path_free(self, qs) -> bool:
        """True when every segment of the ``(M, 2)`` polyline ``qs`` is free.

        Exactly :func:`polyline_free` at :data:`MOTION_STEP_DEG` (0.2 degrees),
        i.e. the same supersampled segment test the environment, the reference
        planner and the scorer use.
        """
        return polyline_free(qs, _context(self.layout).polygons, MOTION_STEP_DEG)

    # -- sampling and steering -------------------------------------------
    def sample_free(self, rng=None) -> np.ndarray:
        """Cell centre of a uniformly random free cell, shape ``(2,)``.

        Drawn from :attr:`Cspace.free_idx`, so the result is free on the
        planning grid by construction and the draw is a single flat index.
        """
        return self.cspace.sample_free(rng)

    def sample_batch(self, count: int, rng=None) -> np.ndarray:
        """``count`` random free configurations, shape ``(count, 2)``."""
        return grid_module.sample_free(grid_for(self.layout), count, rng)

    def steer(self, qa, qb, step: float = 0.05) -> np.ndarray:
        """Move from ``qa`` towards ``qb`` by at most ``step`` radians."""
        qa = np.asarray(qa, dtype=float).reshape(2)
        qb = np.asarray(qb, dtype=float).reshape(2)
        delta = qb - qa
        distance = float(np.linalg.norm(delta))
        if distance <= step or distance == 0.0:
            return qb.copy()
        return qa + delta * (float(step) / distance)

    def distance(self, qa, qb) -> float:
        """Euclidean distance between two configurations, in radians."""
        return float(np.linalg.norm(np.asarray(qa, float) - np.asarray(qb, float)))

    def goal_test(self, q) -> bool:
        """True when the tip is within :data:`GOAL_TOL` of ``p_goal``."""
        _, tip = kinematics.fk(np.asarray(q, dtype=float).reshape(2))
        return bool(float(np.linalg.norm(tip - self.p_goal)) <= GOAL_TOL)

    # -- reference plan ---------------------------------------------------
    def reference_path(self) -> np.ndarray:
        """The reference plan, shape ``(32, 2)``, cached per task."""
        ctx = _context(self.layout)
        key = (self.query_id, self.q_start.tobytes(), self.q_goal.tobytes())
        path = ctx.reference_paths.get(key)
        if path is None:
            path = reference.plan_reference(self, REFERENCE_COUNT)
            ctx.reference_paths[key] = path
        return path.copy()

    def reference_length(self) -> float:
        """Arc length of :meth:`reference_path`, in radians."""
        return reference.polyline_length(self.reference_path())

    # -- spaces -----------------------------------------------------------
    @property
    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """``(low, high)`` joint limits of the box ``[-pi, pi]^2``."""
        return -np.pi * np.ones(2), np.pi * np.ones(2)

    @property
    def cspace(self) -> cspace_module.Cspace:
        """The layout's :class:`env.cspace.Cspace` (shared and cached)."""
        return cspace_for(self.layout)

    @property
    def grid(self) -> dict:
        """The planner grid dict; it is itself callable, so ``task.grid()`` works.

        Keys: ``occ``, ``delta``, ``to_index``, ``to_config`` and ``graph``.
        """
        return self.cspace.grid()

    def cond_map(self) -> np.ndarray:
        """The diffusion condition, shape ``(2025,)``: ``Cspace.sdf45`` flat."""
        return self.cspace.cond_map()

    # -- convenience ------------------------------------------------------
    def with_start(self, q_start) -> "Task":
        """A copy of this task that starts at ``q_start``."""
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
