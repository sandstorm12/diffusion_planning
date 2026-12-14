"""Planner adapters for the planning interface.

Both adapters are thin: they consume the :class:`env.task.Task` contract and
return an :class:`env.scoring.Plan`.  No planner algorithm is implemented here
beyond the grid search that already lives in :mod:`env.grid`.
"""

from __future__ import annotations

from .grid_astar import AStarPlanner
from .reference import ReferencePlanner

__all__ = ["AStarPlanner", "ReferencePlanner"]
