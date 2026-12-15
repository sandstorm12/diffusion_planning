import time
import numpy as np

from ..scoring import Plan
from .. import grid as grid_module
from ..reference import polyline_length


class AStarPlanner:
    solver = 'astar'

    def __init__(self, env=None):
        self.env = env

    def plan(self, task):
        grid = task.grid
        start = time.perf_counter()
        cells = grid_module.astar(
            grid, grid['to_index'](task.q_start), grid['to_index'](task.q_goal)
        )
        runtime_ms = 1e3 * (time.perf_counter() - start)

        if cells:
            body = grid['to_config'](np.asarray(cells, dtype=float))
            waypoints = np.vstack(
                [
                    np.asarray(task.q_start, dtype=float)[None],
                    body,
                    np.asarray(task.q_goal, dtype=float)[None],
                ]
            )
            waypoints = np.unwrap(waypoints, axis=0, period=2.0 * np.pi)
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
                'layout': task.layout,
                'query_id': task.query_id,
                'cells': len(cells),
            },
        )
