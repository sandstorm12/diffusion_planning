"""Plan scoring -- the only implementation of the planner metrics.

A :class:`Plan` carries only what a planner produced.  :func:`score_plans`
recomputes every metric from the waypoints themselves; a planner's own
``success`` and ``cost`` are recorded and never trusted.

Conventions
-----------
``validity``
    every segment of the plan's waypoints is collision-free when supersampled
    at 0.2 degrees (:func:`env.task.polyline_free`);
``endpoint_error``
    the larger of the two joint-space distances from the plan's first and last
    waypoint to the nearest inverse-kinematics solution of ``p_start`` /
    ``p_goal``, in radians.  The task's own configuration is part of the
    candidate set -- it is by construction a valid IK solution -- so a plan
    that starts exactly at ``q_start`` scores exactly zero;
``optimality_ratio``
    length of the plan after resampling to 32 waypoints, divided by
    ``task.reference_length()``;
``success``
    ``validity and endpoint_error <= 0.09 and |fk(last).tip - p_goal| <= 0.05``;
``clearance``
    smallest distance from any waypoint to the occupied part of the C-space
    grid, in radians (grid-resolution approximation, see
    :func:`env.grid.clearance_field`).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import grid as grid_module, kinematics, reference
from .task import Task, polyline_free, polygons_for

__all__ = ["Plan", "score_plans", "ENDPOINT_TOL", "GOAL_TOL", "RESAMPLE_COUNT"]

#: Joint-space tolerance on the plan end points.
ENDPOINT_TOL = 0.09

#: Workspace tolerance of the final end-effector position.
GOAL_TOL = 0.05

#: Waypoint count every plan is compared on.
RESAMPLE_COUNT = reference.RESAMPLE_COUNT


@dataclass
class Plan:
    """A candidate plan plus what its planner claims about it."""

    waypoints: np.ndarray
    success: bool | None = None
    cost: float | None = None
    runtime_ms: float | None = None
    solver: str = ""
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        waypoints = np.asarray(self.waypoints, dtype=float)
        if waypoints.ndim != 2 or waypoints.shape[1] != 2 or len(waypoints) == 0:
            raise ValueError("Plan.waypoints must have shape (M, 2) with M >= 1")
        self.waypoints = waypoints

    def __len__(self) -> int:
        return len(self.waypoints)


def _groups(plans) -> list[list[Plan]]:
    """Normalise ``Plan`` / ``[Plan]`` / ``[[Plan]]`` into a list of groups."""
    if isinstance(plans, Plan):
        return [[plans]]
    plans = list(plans)
    if not plans:
        return []
    if isinstance(plans[0], Plan):
        return [[p] for p in plans]
    return [list(group) for group in plans]


def _ik_candidates(p, exact: np.ndarray) -> list[np.ndarray]:
    """IK solutions of ``p`` plus the task configuration itself."""
    candidates = list(kinematics.ik(np.asarray(p, dtype=float)))
    candidates.append(np.asarray(exact, dtype=float).reshape(2))
    return candidates


def _endpoint_error(waypoint, p, exact) -> float:
    """Joint-space distance from ``waypoint`` to the nearest IK solution."""
    waypoint = np.asarray(waypoint, dtype=float)
    candidates = _ik_candidates(p, exact)
    if not candidates:
        return float("inf")
    return float(min(np.linalg.norm(waypoint - c) for c in candidates))


def _score_one(plan: Plan, task: Task) -> dict:
    """Recompute every metric of ``plan`` for ``task``."""
    raw = np.asarray(plan.waypoints, dtype=float)
    polygons = polygons_for(task.layout)

    validity = bool(polyline_free(raw, polygons))
    endpoint_error = max(
        _endpoint_error(raw[0], task.p_start, task.q_start),
        _endpoint_error(raw[-1], task.p_goal, task.q_goal),
    )
    resampled = reference.resample(raw, RESAMPLE_COUNT)
    ratio = reference.polyline_length(resampled) / max(task.reference_length(), 1e-12)
    clearance = grid_module.min_clearance(task.grid, raw)

    _, tip = kinematics.fk(raw[-1])
    goal_error = float(np.linalg.norm(np.asarray(tip, dtype=float) - task.p_goal))

    success = bool(
        validity and endpoint_error <= ENDPOINT_TOL and goal_error <= GOAL_TOL
    )
    return {
        "validity": validity,
        "endpoint_error": float(endpoint_error),
        "optimality_ratio": float(ratio),
        "clearance": float(clearance),
        "success": success,
        "goal_error": goal_error,
        "runtime_ms": float("nan") if plan.runtime_ms is None else float(plan.runtime_ms),
        "solver": plan.solver,
        "claimed_success": plan.success,
        "claimed_cost": float("nan") if plan.cost is None else float(plan.cost),
    }


def score_plans(plans, tasks) -> dict:
    """Score plans against tasks; returns per-plan arrays plus aggregates.

    ``plans`` may be a single :class:`Plan`, a list of plans, or a list of
    lists (one list per task).  ``tasks`` may be a single
    :class:`env.task.Task` or a list of them; with a single task every plan is
    scored against it, otherwise plan groups are paired with tasks by index.
    """
    task_list = [tasks] if isinstance(tasks, Task) else list(tasks)
    groups = _groups(plans)

    if len(task_list) == 1:
        pairs = [(plan, task_list[0]) for group in groups for plan in group]
    else:
        if len(groups) != len(task_list):
            raise ValueError(
                f"{len(groups)} plan groups but {len(task_list)} tasks; pass one "
                "group per task, or a flat list plus a single task"
            )
        pairs = [
            (plan, task) for group, task in zip(groups, task_list) for plan in group
        ]

    rows = [_score_one(plan, task) for plan, task in pairs]

    def column(key, dtype=float):
        return np.asarray([row[key] for row in rows], dtype=dtype)

    result = {
        "validity": column("validity", bool),
        "endpoint_error": column("endpoint_error"),
        "optimality_ratio": column("optimality_ratio"),
        "clearance": column("clearance"),
        "success": column("success", bool),
        "runtime_ms": column("runtime_ms"),
        "n_plans": len(rows),
        # recorded, never trusted
        "solver": [row["solver"] for row in rows],
        "claimed_success": np.asarray(
            [row["claimed_success"] for row in rows], dtype=object
        ),
        "claimed_cost": column("claimed_cost"),
        "goal_error": column("goal_error"),
    }
    result["aggregate"] = _aggregate(result)
    return result


def _aggregate(result: dict) -> dict:
    """Mean/max summary of a scored batch."""
    if result["n_plans"] == 0:
        return {
            "n_plans": 0,
            "validity": float("nan"),
            "success": float("nan"),
            "optimality_ratio": float("nan"),
            "endpoint_error": float("nan"),
            "clearance": float("nan"),
            "runtime_ms_total": 0.0,
        }
    return {
        "n_plans": int(result["n_plans"]),
        "validity": float(np.mean(result["validity"])),
        "success": float(np.mean(result["success"])),
        "optimality_ratio": float(np.mean(result["optimality_ratio"])),
        "endpoint_error": float(np.max(result["endpoint_error"])),
        "clearance": float(np.mean(result["clearance"])),
        "runtime_ms_total": float(np.nansum(result["runtime_ms"])),
    }
