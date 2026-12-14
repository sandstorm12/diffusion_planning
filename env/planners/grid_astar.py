"""A* planner adapter over ``task.grid``.

The search is :func:`env.grid.astar`: 8-connectivity, the corner rule (a
diagonal step needs both orthogonal cells free) and the octile heuristic, i.e.
exactly the discretisation the reference planner uses.  The adapter returns the
raw grid path -- no shortcutting, no resampling -- so that the numbers
``score_plans`` reports are measurements of the grid search, not of some extra
post-processing.

What the other planners would need from the same contract (nothing else exists
in :class:`env.task.Task`):

* RRT*::

      q_rand = task.sample_free(rng)          # uniform free sample
      q_near = nearest(tree, q_rand)          # task.distance
      q_new  = task.steer(q_near, q_rand)     # at most `step` radians
      if task.is_motion_valid(q_near, q_new): tree.add_edge(q_near, q_new)

* PRM::

      samples = task.sample_batch(n, rng)     # (n, 2) free configurations
      edge    = task.is_motion_valid(qa, qb)  # roadmap edge test
      stop    = task.goal_test(q)             # connect to the goal region

* diffusion policy::

      states, actions = sample_batch(task.sample_batch(64))   # training data
      ok = task.is_motion_valid(qa, qb)       # rollout / rejection check
      low, high = task.bounds                 # action clipping
"""

from __future__ import annotations

import time

import numpy as np

from .. import grid as grid_module
from ..reference import polyline_length
from ..scoring import Plan

__all__ = ["AStarPlanner"]


class AStarPlanner:
    """Runs the grid search of :mod:`env.grid` on a :class:`env.task.Task`."""

    solver = "astar"

    def __init__(self, env=None):
        self.env = env

    def plan(self, task) -> Plan:
        """Return the 8-connected grid path from ``q_start`` to ``q_goal``."""
        grid = task.grid
        start = time.perf_counter()
        cells = grid_module.astar(
            grid, grid["to_index"](task.q_start), grid["to_index"](task.q_goal)
        )
        runtime_ms = 1e3 * (time.perf_counter() - start)

        if cells:
            body = grid["to_config"](np.asarray(cells, dtype=float))
            waypoints = np.vstack(
                [
                    np.asarray(task.q_start, dtype=float)[None],
                    body,
                    np.asarray(task.q_goal, dtype=float)[None],
                ]
            )
        else:
            waypoints = np.stack(
                [
                    np.asarray(task.q_start, dtype=float),
                    np.asarray(task.q_goal, dtype=float),
                ]
            )

        return Plan(
            waypoints=waypoints,
            success=bool(cells),
            cost=polyline_length(waypoints),
            runtime_ms=runtime_ms,
            solver=self.solver,
            meta={
                "layout": task.layout,
                "query_id": task.query_id,
                "cells": len(cells),
            },
        )
