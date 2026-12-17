import time
import numpy as np

from ..scoring import Plan
from ..reference import polyline_length


class ReferencePlanner:
    solver = 'reference'

    def __init__(self, env=None):
        self.env = env

    def plan(self, task):
        start = time.perf_counter()
        waypoints = task.reference_path()
        runtime_ms = 1e3 * (time.perf_counter() - start)

        return Plan(
            waypoints=np.asarray(waypoints, dtype=float),
            success=True,
            cost=polyline_length(waypoints),
            runtime_ms=runtime_ms,
            solver=self.solver,
            meta={'layout': task.layout, 'query_id': task.query_id, 'shortcut': False},
        )
