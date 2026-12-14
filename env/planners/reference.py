"""Reference planner adapter -- the calibration baseline.

``ReferencePlanner(task).plan()`` returns ``task.reference_path()`` unchanged,
with ``solver="reference"``.  It exists so that the scoring pipeline can be
calibrated: on a fresh task set this planner must score ``validity == 1``,
``optimality_ratio == 1`` and ``endpoint_error == 0``.  If it does not, the
scoring code is wrong, not the planner.

``Task.reference_path`` is cached per task (``env.reset`` already needs it for
``info["reference_length"]``), so the reported ``runtime_ms`` is usually the
cost of a cache lookup, not of a grid search.
"""

from __future__ import annotations

import time

import numpy as np

from ..reference import polyline_length
from ..scoring import Plan

__all__ = ["ReferencePlanner"]


class ReferencePlanner:
    """Wraps :meth:`env.task.Task.reference_path` into a :class:`Plan`."""

    solver = "reference"

    def __init__(self, env=None):
        self.env = env

    def plan(self, task) -> Plan:
        """Return the reference plan for ``task``."""
        start = time.perf_counter()
        waypoints = task.reference_path()
        runtime_ms = 1e3 * (time.perf_counter() - start)
        return Plan(
            waypoints=np.asarray(waypoints, dtype=float),
            success=True,
            cost=polyline_length(waypoints),
            runtime_ms=runtime_ms,
            solver=self.solver,
            meta={"layout": task.layout, "query_id": task.query_id, "shortcut": False},
        )
